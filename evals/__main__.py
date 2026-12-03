# SPDX-FileCopyrightText: Copyright (c) 2026 Stanford University and Howard Hughes Medical Institute. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""evals CLI (evals/README.md).

  python -m evals card <card.yaml> [--eval E]           validate; print the runner flags
  python -m evals plan <eval> --card C [--executor lsf|local] [--queue [PART=]Q]
                                                        dry run: the arrays and their commands; writes nothing
  python -m evals run <eval> --card C --stage submit    run.json, expected.json, the CPU preflight, then the GPU tasks
                                         --stage collect   list the structures -> <run_dir>/structures.tsv
                                         --stage score     the CPU scoring (--shard i --n-shards n: one shard)
                                         --stage rerun     the failed or incomplete GPU elements and the failed score
                                                           shards, once (--dry-run prints); a second failure voids the
                                                           run
                                         --stage aggregate per_target.tsv, integrity.json, the result files
  python -m evals compare <eval> --card C [--against MODEL]
                                                        the run against the published numbers on the same targets
  python -m evals summary [--check] [--out FILE]        recompute the published summaries from paper_results/
  python -m evals render                                rewrite the README tables and report/index.html

--executor lsf (default) submits LSF arrays; --executor local runs every task in order on this host, in the same run
layout, and exits non-zero when a task failed (the outputs stay for the rerun stage). Under LSF, run the aggregate
stage as a CPU job: it reads every structure. aggregate exits non-zero when integrity.json is not ok.
"""

import argparse
import json
import os
import shlex
import sys

import pandas as pd
import yaml

from evals.lib import integrity, local, lsf, provenance, results
from evals.lib import baseline as B
from evals.lib.card import load
from evals.lib.context import EXECUTORS, Ctx, eval_module
from evals.lib.protocol import Protocol
from evals.lib.stats import compare as compare_tables
from evals.lib.util import REPO, Unset


def parse_queues(protocol, eval_name, arg):
    """--queue Q (every GPU part) or PART=Q,PART=Q -> {part: queue}, each an allowed GPU queue."""
    if not arg:
        return {}
    parts = list(protocol.eval(eval_name).get("parts") or {})
    out = dict(x.split("=", 1) for x in arg.split(",")) if "=" in arg else {p: arg for p in parts}
    for p, q in out.items():
        if p not in parts:
            raise SystemExit(f"--queue: {eval_name} has no GPU part {p!r} ({parts})")
        protocol.check_queue(q, f"--queue {p}")
    return out


def make_ctx(a, protocol):
    """The run context of a command: card, protocol, executor and queues. A run that exists keeps the executor
    it was submitted with unless --executor is given."""
    card = load(a.card)
    executor = getattr(a, "executor", None) or "lsf"
    queues = parse_queues(protocol, a.eval, getattr(a, "queue", None))
    ctx = Ctx(a.eval, card, protocol, executor, queues)
    run = ctx.run_json()
    if run is not None and not getattr(a, "executor", None):  # later stages follow the run's executor
        ctx = Ctx(a.eval, card, protocol, run["executor"], run.get("queues") or {})
    return ctx


def preflight_group(ctx):
    """The CPU preflight task of a run (checkpoint, settings and input checks), as one LSF group."""
    pre = lsf.Task(
        "preflight",
        "preflight",
        ["python", "-m", "evals.lib.preflight", str(ctx.card.path), ctx.eval_name, str(ctx.run_dir / "preflight.json")],
        str(ctx.run_dir / "preflight"),
        gpu=False,
        env={"LAYERNORM_TYPE": "torch", "CUDA_VISIBLE_DEVICES": ""},
    )
    return lsf.groups([pre], ctx)


def gpu_groups(ctx):
    return lsf.groups(eval_module(ctx.eval_name).tasks(ctx.card, ctx.protocol, ctx), ctx)


def cmd_card(a, protocol):
    """`evals card`: validate a card and print the runner flags it resolves to."""
    card = load(a.card)
    print(
        f"card {card.id} ({card.path}): kind {card.kind}, inputs {card.inputs}, templates "
        f"{card.raw.get('templates') or '(the eval default)'}"
    )
    if card.kind == "fleet":
        for sid, m in card.fleet_members().items():
            print(
                f"  {m['model_name']} (spec id {sid}): weights {m['weights']['path']} ({m['weights']['sha256'][:12]}), "
                f"use_msa {m['use_msa']}, use_template {m['use_template']}, rnaonly {m['rnaonly']}"
            )
        print("fleet_run:", json.dumps(card.raw["fleet_run"]))
        return
    print(f"weights {card.weights}, step {card.step}, ema {card.ema}")
    print("\ninference_rna (card's flags; the protocol adds its base and the part's test set):")
    print(
        shlex.join(
            card.conditioning_args()
            + card.input_args()
            + card.arch_args()
            + ["--load_strict", card.load_strict]
        )
    )
    if a.eval:
        cfg = protocol.eval(a.eval)
        source, seed = card.template_source(cfg), cfg["checkpoint"]["seeds"][0]
        part, pc = protocol.part(a.eval)
        print(f"\n{a.eval}/{part}, seed {seed}, templates {source}:")
        print(
            shlex.join(
                card.inference_rna_args(protocol, pc, seed, f"{part}_s{seed}", f"<run_dir>/{part}/s{seed}", source)
            )
        )
    print("\nfleet spec (one member):")
    print(yaml.safe_dump(card.fleet_spec(), sort_keys=False, width=1000))


def cmd_plan(a, protocol):
    """`evals plan`: print the arrays and commands a run would submit; writes nothing."""
    ctx = make_ctx(a, protocol)
    print(
        f"{a.eval} x {ctx.card.id} (eval sha {protocol.eval_sha(a.eval)[:12]}; executor {ctx.executor}; templates "
        f"{ctx.card.template_source(ctx.cfg)}, inputs {ctx.card.inputs}); run dir {ctx.run_dir}"
    )
    pre, gs = preflight_group(ctx), gpu_groups(ctx)
    if ctx.cfg["kind"] == "structure":
        exp = eval_module(a.eval).expected(ctx.card, protocol, ctx, [t for g in gs for t in g.tasks])
        if exp["no_input"]:
            print(f"no input for {len(exp['no_input'])} targets (not predicted): {', '.join(sorted(exp['no_input']))}")
    print(f"\n{sum(len(g.tasks) for g in gs)} GPU tasks in {len(gs)} arrays, after preflight:")
    for g in pre + gs:
        print(
            f"\n[{g.name}] {len(g.tasks)} tasks"
            + (f", {g.queue}, -n {g.slots}, -W {g.walltime}" if ctx.executor == "lsf" else ", local")
        )
        if ctx.executor == "lsf":
            dep = None if g in pre else f"done({lsf.job_name(ctx, 'preflight')})"
            print("  " + shlex.join(lsf.bsub_argv(ctx, g, ctx.run_dir / "jobs" / f"{g.name}.sh", dep)))
        if g.tasks:
            print("  e.g. " + shlex.join(g.tasks[0].cmd))


def launch(ctx, gs, depend=None):
    """Write the groups' task files and job scripts, then submit them (LSF) or run them in order (local)."""
    written = lsf.write(ctx, gs)
    if ctx.executor == "local":
        return local.run(ctx, written)
    for g, _, js in written:
        print(lsf.submit(lsf.bsub_argv(ctx, g, js, depend)))
    return {}


def write_expected(ctx, mod, gs):
    """expected.json, before any GPU work: refused when no target has input (nothing is written then), written once,
    and refused when a later submit would record another set."""
    exp = mod.expected(ctx.card, ctx.protocol, ctx, [t for g in gs for t in g.tasks])
    if not any(v["targets"] for v in exp["tasks"].values()):
        raise SystemExit(f"{ctx.eval_name}: no target has input data; fetch the evaluation inputs with scripts/fetch_eval_data.sh and set NUCLEO_DATA_ROOT")
    p = ctx.run_dir / "expected.json"
    text = json.dumps(exp, indent=1, sort_keys=True) + "\n"
    if p.exists() and p.read_text() != text:
        raise SystemExit(
            f"{p} exists with another expected set (inputs changed since the first submit): use a new card "
            f"id or remove the run dir"
        )
    p.write_text(text)
    if exp["no_input"]:
        print(
            f"{len(exp['no_input'])} targets without input, not predicted (expected.json no_input): "
            f"{', '.join(sorted(exp['no_input']))}"
        )
    return exp


def submit(ctx):
    """The submit stage: register the run, write expected.json and the job scripts, then run the preflight and
    the GPU tasks (as dependent LSF arrays, or in order on this host)."""
    ctx.start()
    if ctx.cfg["kind"] == "calibration":
        print(f"{ctx.run_dir}: registered (calibration runs no GPU work; run --stage collect next)")
        return
    gs = gpu_groups(ctx)
    if not any(g.tasks for g in gs):
        raise SystemExit(
            f"{ctx.eval_name}: no GPU task to run (a fleet card needs each target's input folder, "
            f"<fleet_inputs>/<target>/input.json)"
        )
    write_expected(ctx, eval_module(ctx.eval_name), gs)
    pre = lsf.write(ctx, preflight_group(ctx))
    if ctx.executor == "local":
        if local.run(ctx, pre):
            raise SystemExit(f"preflight failed: {ctx.run_dir / 'preflight.json'}")
        failed = launch(ctx, gs)
        if failed:
            raise SystemExit(f"local: {sum(len(v) for v in failed.values())} GPU tasks failed (run --stage rerun)")
        print("local: every task ran")
        return
    ((g, _, js),) = pre
    dep = lsf.submit(lsf.bsub_argv(ctx, g, js))
    print(f"preflight: {dep}")
    launch(ctx, gs, depend=f"done({dep})")


def score_tasks(ctx, a):
    """The CPU scoring tasks of a run, one per score shard of the protocol."""
    n = ctx.cfg.get("score_shards", 1)
    return [
        lsf.Task(
            f"score_{i:03d}",
            "score",
            [
                "python",
                "-m",
                "evals",
                "run",
                a.eval,
                "--card",
                str(ctx.card.path),
                "--stage",
                "score",
                "--shard",
                str(i),
                "--n-shards",
                str(n),
            ],
            str(ctx.run_dir / "scores" / f"shard_{i:03d}"),
            gpu=False,
        )
        for i in range(n)
    ]


def rerun(ctx, mod, dry_run=False):
    """The failure policy's middle step: resubmit, once, every failed GPU element (no clean provenance.json, or fewer
    structures than expected.json asks for) and every score shard holding a failed structure, with the same job
    script. An element already resubmitted is never resubmitted again: the run is void. Under the local executor,
    raises SystemExit when an element fails again or the run is void."""
    failed = {}
    for tf in sorted((ctx.run_dir / "tasks").glob("*.jsonl")):
        if tf.stem != "preflight":
            bad = lsf.element_status(tf)
            if bad:
                failed[tf.stem] = bad
    if getattr(mod, "incomplete", None) and (ctx.run_dir / "expected.json").exists():
        for g, items in mod.incomplete(ctx.card, ctx.protocol, ctx).items():
            for i, why in items.items():
                failed.setdefault(g, {}).setdefault(i, why)
    score_tf = ctx.run_dir / "tasks" / "score.jsonl"
    if ctx.cfg["kind"] == "structure" and (ctx.run_dir / "scores").exists() and score_tf.exists():
        from evals.scoring.pipeline import score_shard_of, structures

        shard_of = score_shard_of(structures(ctx), len(lsf.read_tasks(score_tf)))
        for m in mod.failed_models(ctx.card, ctx.protocol, ctx):
            failed.setdefault("score", {}).setdefault(int(shard_of[m]) + 1, f"failed score: {m}")
    sub, void = lsf.plan_rerun(ctx, failed)
    for g, items in void.items():
        print(f"[{g}] failed again after its rerun, the run is VOID: elements {sorted(items)}")
    again = {}
    for g, idx in sub.items():
        tasks = lsf.read_tasks(ctx.run_dir / "tasks" / f"{g}.jsonl")
        (grp,) = lsf.groups(tasks, ctx)
        if dry_run:
            print(f"would rerun [{g}] elements {lsf.index_spec(idx)}: " + "; ".join(f"{i} {failed[g][i]}" for i in idx))
            continue
        if ctx.executor == "local":
            again.update(local.run(ctx, [(grp, ctx.run_dir / "tasks" / f"{g}.jsonl", None)], {g: idx}))
            lsf.record_rerun(ctx, g, idx, "local")
            continue
        for part in lsf.index_chunks(idx):
            argv = lsf.bsub_argv(ctx, grp, ctx.run_dir / "jobs" / f"{g}.sh", None, part)
            print(shlex.join(argv))
            lsf.record_rerun(ctx, g, part, lsf.submit(argv))
    if not failed:
        print("nothing failed")
    if not dry_run and ctx.executor == "local" and (void or again):
        raise SystemExit(
            f"local rerun: {sum(len(v) for v in again.values())} elements failed again, "
            f"{sum(len(v) for v in void.values())} void"
        )
    return sub, void


def run_queues_differ(ctx):
    """True when a part ran on another queue than the protocol's gpu_queue (--queue): its GPU is not gpu_name."""
    default = ctx.protocol.executor("lsf").get("gpu_queue")
    return any(q != default for q in ctx.queues.values())


def aggregate(ctx, mod):
    """per_target.tsv, the result files and integrity.json; returns 1 when integrity is not ok."""
    cfg, protocol = ctx.cfg, ctx.protocol
    exp_path = ctx.run_dir / "expected.json"
    if cfg["kind"] == "structure" and not exp_path.exists():
        raise SystemExit(f"{exp_path} is missing (submit writes it before any GPU work): this run cannot be checked")
    per = mod.aggregate(ctx.card, protocol, ctx)
    (ctx.run_dir / "per_target.tsv").write_text(results.tsv_text(per, float_format="%.4f"))
    exp = mod.exports(ctx.card, protocol, ctx, per) if hasattr(mod, "exports") else {}
    results.write_exports(ctx.run_dir, exp)
    res = {"problems": []}
    if cfg["kind"] == "structure":
        from evals.scoring.pipeline import expected_keys, structures

        st = structures(ctx)
        e = json.loads(exp_path.read_text())
        _, pc = protocol.part(ctx.eval_name)
        present = sorted(set(st.target))
        task_files = sorted(f for f in (ctx.run_dir / "tasks").glob("*.jsonl") if f.stem not in ("preflight", "score"))
        tasks = [
            json.loads(x) for f in sorted((ctx.run_dir / "tasks").glob("*.jsonl")) for x in f.read_text().splitlines()
        ]
        gpu = {t["id"]: t["group"] for t in tasks if t["gpu"]}
        name = protocol.gpu_name() if ctx.executor == "lsf" and not run_queues_differ(ctx) else None
        expected_gpu = {p: name for p in set(gpu.values())} if name else None
        res = integrity.run(st, expected_keys(e), ctx.log_dir, gpu, expected_gpu, task_files)
        scored = set(per.target)
        predicted = sorted({t for v in e["tasks"].values() for t in v["targets"]})
        res["not_predicted"] = e["no_input"]
        res["not_scored"] = sorted(set(present) - scored)
        res["n_targets"] = {
            "cell": pc["n_targets"],
            "expected": len(predicted),
            "predicted": len(present),
            "scored": len(scored),
        }
        recs = {t["id"]: f"{t['out_dir']}/provenance.json" for t in tasks}
        provenance.archive({k: p for k, p in recs.items() if os.path.exists(p)}, ctx.run_dir / "provenance.tar.gz")
    run = ctx.run_json() or {}
    now = provenance.git_state(REPO)
    before = run.get("code") or {}
    res["code"] = {
        "submit": before,
        "aggregate": now,
        "changed": None
        if provenance.UNKNOWN in (before.get("head"), now["head"])
        else (before.get("head"), before.get("diff_sha256")) != (now["head"], now["diff_sha256"]),
    }
    res["eval_sha"] = protocol.eval_sha(ctx.eval_name)
    res["reruns"] = lsf.reruns(ctx)
    res["ok"] = not res["problems"]
    (ctx.run_dir / "integrity.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    (ctx.run_dir / "RESULTS_README.md").write_text(results.readme(ctx.run_dir, ctx.eval_name, ctx.card.id, cfg))
    print(json.dumps({k: res.get(k) for k in ("ok", "n_structures", "census", "n_targets", "not_scored")}, indent=1))
    print("\n".join(res["problems"][:50]))
    return 0 if res["ok"] else 1


def cmd_run(a, protocol):
    """`evals run`: dispatch one stage (submit, collect, score, rerun, aggregate)."""
    ctx = make_ctx(a, protocol)
    mod = eval_module(a.eval)
    if a.stage == "submit":
        return submit(ctx)
    if ctx.run_json() is None:
        raise SystemExit(f"{ctx.run_dir}/run.json is missing: run `--stage submit` first")
    if a.stage == "collect":
        df = mod.collect(ctx.card, protocol, ctx)
        df.to_csv(ctx.run_dir / "structures.tsv", sep="\t", index=False)
        print(f"{len(df)} structures -> {ctx.run_dir / 'structures.tsv'}")
    elif a.stage == "score" and a.shard is not None:
        mod.score(ctx.card, protocol, ctx, a.shard, a.n_shards)
    elif a.stage == "score" and ctx.cfg["kind"] == "calibration":
        mod.score(ctx.card, protocol, ctx, 0, 1)
    elif a.stage == "score":
        failed = launch(ctx, lsf.groups(score_tasks(ctx, a), ctx))
        if failed:
            raise SystemExit(f"local: {sum(len(v) for v in failed.values())} score shards failed (run --stage rerun)")
    elif a.stage == "rerun":
        rerun(ctx, mod, a.dry_run)
    elif a.stage == "aggregate":
        return aggregate(ctx, mod)


def against_model(card, against):
    if against:
        return against
    if card.id in B.MODELS:
        return card.id
    return "nucleo_casp_fleet" if card.kind == "fleet" else "nucleo_post_casp"


def cmd_compare(a, protocol):
    """`evals compare`: compare a checked run with the published numbers on the same targets."""
    ctx = make_ctx(a, protocol)
    integ = ctx.run_dir / "integrity.json"
    run = ctx.run_json()
    if run is None or not integ.exists() or not json.loads(integ.read_text()).get("ok"):
        raise SystemExit(f"{ctx.run_dir}: not a checked run (aggregate it first; integrity must be ok)")
    if run["eval_sha"] != protocol.eval_sha(a.eval):
        raise SystemExit(f"{ctx.run_dir}: made under another protocol eval sha")
    model = against_model(ctx.card, a.against)
    mod = eval_module(a.eval)
    if ctx.cfg["kind"] == "calibration":
        out = mod.compare(ctx.card, protocol, ctx, None if model == ctx.card.id else model)
        cols = [
            "arm",
            "quantity",
            "statistic",
            "value",
            "lo",
            "hi",
            "value_published",
            "lo_published",
            "hi_published",
            "delta",
            "n_targets",
            "label",
            "rescored",
        ]
    else:
        cand = pd.read_csv(ctx.run_dir / "per_target.tsv", sep="\t", dtype={"target": str})
        ref = mod.comparison(model, set(cand.target))
        comps = compare_tables(cand, ref, ctx.cfg["metrics"], protocol["bootstrap"])
        n_all = len(B.targets(B.CELL[a.eval]))
        resc = ",".join(t for t in B.rescored() if t in set(ref.target))
        out = pd.DataFrame(
            [
                {**c.row(), "against": model, "label": f"n = {c.n} of the cell's {n_all} targets", "rescored": resc}
                for c in comps
            ]
        )
        cols = list(out.columns)
    out[cols].to_csv(ctx.run_dir / "compare.tsv", sep="\t", index=False, float_format="%.4f", lineterminator="\n")
    print(out[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    resc = out["rescored"].iloc[0] if len(out) else ""
    print(
        f"\n-> {ctx.run_dir / 'compare.tsv'} (published: evals/paper_results/, model {model}"
        + (f"; {resc} from evals/compare_baseline/, rescored against the shipped references" if resc else "")
        + ")"
    )


def cmd_summary(a, protocol):
    from evals.lib.summary import main as summary_main

    return summary_main((["--check"] if a.check else []) + (["--out", a.out] if a.out else []))


def cmd_render(a, protocol):
    from evals.lib.render import render_all

    render_all()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m evals", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("card")
    p.add_argument("card")
    p.add_argument("--eval")
    for name in ("plan", "run", "compare"):
        p = sub.add_parser(name)
        p.add_argument("eval")
        p.add_argument("--card", required=True)
        if name != "compare":
            p.add_argument("--executor", choices=EXECUTORS, help="lsf (default) or local; later stages follow run.json")
            p.add_argument("--queue", help="an allowed GPU queue for every GPU part, or PART=QUEUE[,PART=QUEUE]")
        else:
            p.add_argument(
                "--against",
                choices=B.MODELS,
                help="the published model (default: the card's own, else "
                "nucleo_post_casp / nucleo_casp_fleet by card kind)",
            )
        if name == "run":
            p.add_argument("--stage", required=True, choices=["submit", "collect", "score", "rerun", "aggregate"])
            p.add_argument("--shard", type=int)
            p.add_argument("--n-shards", type=int)
            p.add_argument("--dry-run", action="store_true", help="rerun: print the resubmissions, submit nothing")
    p = sub.add_parser("summary")
    p.add_argument("--check", action="store_true")
    p.add_argument("--out")
    sub.add_parser("render")
    a = ap.parse_args(argv)
    protocol = Protocol()
    cmds = {
        "card": cmd_card,
        "plan": cmd_plan,
        "run": cmd_run,
        "compare": cmd_compare,
        "summary": cmd_summary,
        "render": cmd_render,
    }
    try:
        return cmds[a.cmd](a, protocol)
    except Unset as e:  # an unset environment variable: the message, not a traceback
        raise SystemExit(f"python -m evals {a.cmd}: {e}")


if __name__ == "__main__":
    sys.exit(main())
