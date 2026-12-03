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

"""The run.py interface shared by the structure evals (structure_internal, structure_external); evals/README.md,
"Contract". A checkpoint card runs through runner/inference_rna.py (this module), a fleet card through
fleet_predict.py (evals/scoring/fleet.py); both share expected, score, aggregate and the result files.

  tasks      one runner/inference_rna.py job per seed of the eval's part (evals/lib/card.py builds the flags: the card's
             input type and template source, the protocol's base flags, the part's test set)
  expected   the structures the run must produce, written to expected.json at submit before any GPU work: per GPU task
             its targets, members and seeds (n_sample each), and the targets declared unavailable before submission
             (`no_input`: the route has no input for them; `no_reference`: predicted, never scored). A checkpoint task
             covers the targets the loader reads: the test set's indices CSV rows of its id list within the token cap
  collect    every *_sample_<k>.cif of each task's used attempt (of a seed's timestamped run dirs, or a fleet target's
             attempt_<n> dirs, the one with the most structures, the latest on a tie), its confidence JSON, the sha256
             of both, its reference (evals/lib/targets.py: blank when not available) and `shipped`: the route's ship rule
             on the RAW pLDDT, ties by (seed, sample)
  score      every structure of a target whose reference resolves, refused when a file differs from the sha256 collect
             recorded: benchmark/scoring score_pair on the raw structure, the protocol's relax (runner/postprocess.py, no
             Phenix), score_pair on the relaxed file. An OpenMM failure keeps the raw structure as the relaxed file
             (relax_status openmm_failed): an outcome, never a failure. No relaxed file at all is a failure. Each row
             carries the model's and the reference's sha256 and the scoring key (relax recipe, metrics, OpenStructure
             version); a row counts only for the structure, reference and key it names. A row whose required scores
             failed is scored again by the next run of its shard (the rerun stage)
  aggregate  per_target(): best5_tm, best5_lddt, best5_gdtts, best5_rmsd (lowest RMSD of the shipped five), top1_tm and
             best5_tm_raw, all but the last on relaxed structures, from each structure's latest matching score row. It
             refuses a run with any failed required score (refuse, rerun the failed shards once with `run --stage
             rerun`, refuse again: the run is void). Targets without a reference are listed in integrity.json
             (`not_scored`) and left out of every table.
"""

import csv
import glob
import importlib.util
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from evals.lib import lsf
from evals.lib import targets as T
from evals.lib.integrity import confidence_json
from evals.lib.util import REPO, sha256_file, sha256_json

CONF = ("plddt", "gpde", "ptm", "ptm_rna", "ranking_score")
SAMPLE = re.compile(r"_sample_(\d+)\.cif$")
# the score columns per_target reads (and calibration needs all four relaxed metrics); a failure is refused
REQUIRED = ("tm", "relaxed_tm", "relaxed_lddt_ost", "relaxed_gdtts_ost", "relaxed_rmsd_allatom_kabsch")
RELAX_OUTCOMES = ("ok", "openmm_failed")  # openmm_failed = the raw structure shipped: an outcome
STRUCTURE_COLS = [
    "part",
    "target",
    "member",
    "seed",
    "sample",
    "model",
    "reference",
    *CONF,
    "model_sha256",
    "json_sha256",
]
# what a score row is bound to besides its structure: the model file, the reference file and the scoring key
BINDING = ("model_sha256", "reference_sha256", "score_key")


def refs(ctx):
    """{target: (reference path or None, why)} of the eval, every resolved reference hash-checked."""
    return T.references(ctx.eval_name, ctx.cfg["targets_sha256"])


def target_ids(ctx):
    return list(T.read(ctx.eval_name, ctx.cfg["targets_sha256"]).target)


def reference_sha256(ctx):
    """{target: the reference's sha256 in targets.tsv} (every resolved reference is checked against it)."""
    tt = T.read(ctx.eval_name, ctx.cfg["targets_sha256"])
    return dict(zip(tt.target, tt.reference_sha256))


def token_cap(protocol):
    """--test_max_n_token of the protocol's inference_rna base flags, else the configs default."""
    import shlex

    a = shlex.split(protocol["inference_rna"]["base_args"])
    if "--test_max_n_token" in a:
        return int(a[a.index("--test_max_n_token") + 1])
    from configs.configs_base import configs as base

    return int(base["test_max_n_token"])


def loader_targets(protocol, pc):
    """The targets runner/inference_rna.py reads for the part's test set: the rows of its indices CSV whose pdb_id is in
    the cell's id list, within the token cap. An absent indices CSV (no input data) reads none."""
    from configs.configs_data import data_configs
    from nucleo.utils.file_io import read_indices_csv

    b = data_configs[pc["test_set"]]["base_info"]
    if not os.path.isfile(b["indices_fpath"]):
        return set()
    ids = {x.strip().lower() for x in Path(b["pdb_list"]).read_text().splitlines() if x.strip()}
    df = read_indices_csv(b["indices_fpath"])
    pdb = df["pdb_id"].astype(str).str.lower()
    cap = token_cap(protocol)
    keep = pdb.isin(ids) & ((df["num_tokens"].astype(int) <= cap) if cap > 0 else True)
    return set(pdb[keep])


def expected(card, protocol, ctx, gpu_tasks):
    """The expected.json record of a run (module docstring, `expected`), from its GPU tasks."""
    route, (part, pc) = ctx.route(), protocol.part(ctx.eval_name)
    every = target_ids(ctx)
    if card.kind == "fleet":
        members = sorted(m["model_name"] for m in card.fleet_members().values())
        per = {t.id: {"targets": [t.id[len(part) + 1 :]], "seeds": list(route["seeds"])} for t in gpu_tasks}
        why = "no fleet input folder (<fleet_inputs>/<target>/input.json)"
    else:
        members = [""]
        have = sorted(loader_targets(protocol, pc) & set(every))
        per = {t.id: {"targets": have, "seeds": [seed]} for t, seed in zip(gpu_tasks, route["seeds"])}
        why = f"not in {pc['test_set']}'s indices CSV within the token cap (no input data)"
    for t in gpu_tasks:
        per[t.id].update(group=t.group, members=members)
    predicted = sorted({x for v in per.values() for x in v["targets"]})
    ref = refs(ctx)
    return {
        "part": part,
        "n_sample": route["n_sample"],
        "tasks": per,
        "no_input": {t: why for t in every if t not in set(predicted)},
        "no_reference": [t for t in predicted if ref[t][0] is None],
    }


def expected_keys(exp):
    """{(part, target, member, seed): n_sample} of an expected.json record."""
    return {
        (exp["part"], t, m, int(s)): exp["n_sample"]
        for v in exp["tasks"].values()
        for t in v["targets"]
        for m in v["members"]
        for s in v["seeds"]
    }


def tasks(card, protocol, ctx):
    """The GPU tasks of a run: one inference_rna.py run per seed (a fleet card: one per target)."""
    if card.kind == "fleet":
        from evals.scoring.fleet import tasks as fleet_tasks

        return fleet_tasks(card, protocol, ctx)
    refs(ctx)  # integrity before any GPU work
    source, route = card.template_source(ctx.cfg), ctx.route()
    part, pc = protocol.part(ctx.eval_name)
    out = []
    for seed in route["seeds"]:
        name, base = f"{part}_s{seed}", ctx.run_dir / part / f"s{seed}"
        argv = ["python", "runner/inference_rna.py", *card.inference_rna_args(protocol, pc, seed, name, base, source)]
        out.append(lsf.Task(name, part, argv, str(base), env=dict(protocol["inference_rna"].get("env") or {})))
    return out


def ship_rows(g, top_n, max_per_member=None):
    """The shipped rows of one target, in rank order: the top_n by raw pLDDT, ties by (seed, sample); with
    max_per_member (the fleet: fleet_predict --max_per_ckpt), each member's best first, then the top_n of those."""
    g = g.sort_values(["plddt", "seed", "sample"], ascending=[False, True, True])
    if max_per_member:
        g = g.groupby("member", sort=False).head(max_per_member)
    return g.head(top_n)


def ship_flags(df, ship):
    """(shipped, ship_rank) per row of a per-structure table, by the ship rule per (part, target)."""
    if ship["rank_by"] != "plddt":
        raise ValueError(f"ship.rank_by {ship['rank_by']!r}: only plddt is implemented")
    shipped, rank = pd.Series(False, index=df.index), pd.Series(np.nan, index=df.index)
    for _, g in df.groupby(["part", "target"], sort=False):
        s = ship_rows(g, ship["top_n"], ship.get("max_per_member"))
        shipped[s.index] = True
        rank[s.index] = np.arange(1, len(s) + 1)
    return shipped, rank.astype("Int64")


META = "checkpoint_meta.json"


def check_meta(card, run):
    """A run dir's checkpoint_meta.json must name the card's weights (sha256, step, ema)."""
    p = Path(run) / META
    if not p.exists():
        raise SystemExit(f"{run}: no {META} (a run of a direct load writes one)")
    m = json.loads(p.read_text())
    want = {"sha256": card.sha256, "step": card.step, "ema": card.raw["ema"]}
    got = {k: m.get(k) for k in want}
    if got != want:
        raise SystemExit(f"{p}: {got} != the card's {want}")


def used_attempt(card, runs):
    """The sample files of the attempt whose predictions are used: of a seed's run dirs, the one with the most samples
    (an earlier attempt that failed before predicting has none and is not read). Only that dir's checkpoint_meta.json
    is checked, and it must name the card's weights."""
    found = [
        (
            r,
            [
                c
                for c in sorted(glob.glob(f"{r}/predictions/*/*/seed_*/predictions/*_sample_*.cif"))
                if SAMPLE.search(c)
            ],
        )
        for r in runs
    ]
    run, cifs = max(found, key=lambda x: len(x[1]), default=(None, []))
    if cifs:
        check_meta(card, run)
    return cifs


def structure_row(part, target, member, seed, cif, ref):
    """One row of structures.tsv: a predicted structure, its confidence values and its reference."""
    js = confidence_json(cif)
    conf = json.loads(Path(js).read_text())
    return dict(
        part=part,
        target=target,
        member=member,
        seed=seed,
        sample=int(SAMPLE.search(cif).group(1)),
        model=cif,
        reference=str(ref) if ref else "",
        **{k: conf.get(k) for k in CONF},
        model_sha256=sha256_file(cif),
        json_sha256=sha256_file(js),
    )


def task_outputs(card, protocol, ctx):
    """{GPU task id: [(target, member, seed, cif)]}: the structure files of each task's used attempt."""
    if card.kind == "fleet":
        from evals.scoring.fleet import task_outputs as fleet_outputs

        return fleet_outputs(card, protocol, ctx)
    route = ctx.route()
    part, pc = protocol.part(ctx.eval_name)
    head = re.compile(rf"^step_\d+_{pc['test_set']}_(?:ema[0-9.]+_)?")
    out = {}
    for seed in route["seeds"]:
        runs = sorted(glob.glob(str(ctx.run_dir / part / f"s{seed}" / f"{part}_s{seed}_*")), reverse=True)
        out[f"{part}_s{seed}"] = [(head.sub("", Path(c).parts[-4]), "", seed, c) for c in used_attempt(card, runs)]
    return out


def collect(card, protocol, ctx):
    """The collect stage: every predicted structure of the run as structures.tsv, with the shipped flags."""
    ref, route = refs(ctx), ctx.route()
    part, _ = protocol.part(ctx.eval_name)
    rows = []
    for found in task_outputs(card, protocol, ctx).values():
        for target, member, seed, cif in found:
            if target not in ref:
                raise SystemExit(f"{cif}: {target} is not in {ctx.eval_name}/targets.tsv")
            rows.append(structure_row(part, target, member, seed, cif, ref[target][0]))
    df = pd.DataFrame(rows, columns=STRUCTURE_COLS)
    df["shipped"] = ship_flags(df, route["ship"])[0]
    return df


def incomplete(card, protocol, ctx):
    """{group: {1-based index: why}} of the GPU tasks whose used attempt holds fewer structures than expected.json
    asks for (fleet_predict.py exits 0 with a smaller pool when a member fails)."""
    exp = json.loads((ctx.run_dir / "expected.json").read_text())
    outs = task_outputs(card, protocol, ctx)
    bad = {}
    for group in sorted({v["group"] for v in exp["tasks"].values()}):
        tf = ctx.run_dir / "tasks" / f"{group}.jsonl"
        for i, t in enumerate(lsf.read_tasks(tf), 1):
            v = exp["tasks"].get(t.id)
            if v is None:
                continue
            got = {}
            for target, member, seed, _ in outs.get(t.id, []):
                got[(target, member, int(seed))] = got.get((target, member, int(seed)), 0) + 1
            want = [(x, m, int(s)) for x in v["targets"] for m in v["members"] for s in v["seeds"]]
            short = [k for k in want if got.get(k, 0) < exp["n_sample"]]
            if short:
                x, m, s_ = short[0]
                bad.setdefault(group, {})[i] = (
                    f"incomplete outputs: {len(short)} of {len(want)} (target, member, seed) "
                    f"short of {exp['n_sample']} structures, e.g. {x}{' ' + m if m else ''} "
                    f"seed {s_}"
                )
    return bad


def load_postprocess(root=REPO):
    """runner/postprocess.py (stdlib-only imports; its OpenMM worker sits beside it)."""
    path = Path(root) / "runner/postprocess.py"
    spec = importlib.util.spec_from_file_location("evals_postprocess", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def short_chain_copy(model, out_dir):
    """The model itself, or (if a chain id is longer than 2 characters) a copy under out_dir/_short_ids/ with the same
    file name and those ids replaced by free one-character ids. The relax writes PDB on the way, which holds 2, and the
    eval data names a symmetric copy's chains A.1, D.1. Scoring matches chains to the reference by sequence, so the
    ids carry no information."""
    import string

    import gemmi

    st = gemmi.read_structure(str(model))
    names = [ch.name for ch in st[0]]
    if all(len(n) <= 2 for n in names):
        return model
    free = iter(
        c
        for c in string.ascii_uppercase + string.ascii_lowercase + string.digits
        if c not in {n for n in names if len(n) <= 2}
    )
    new = {n: next(free) for n in dict.fromkeys(names) if len(n) > 2}
    for m in st:
        for ch in m:
            ch.name = new.get(ch.name, ch.name)
    st.setup_entities()
    dst = Path(out_dir) / "_short_ids" / Path(model).name
    dst.parent.mkdir(parents=True, exist_ok=True)
    st.make_mmcif_document().write_file(str(dst))
    return dst


def relax_source(model, recipe):
    """What a finished relax is valid for (stats JSON key `source`): the raw model's sha256 and the recipe."""
    return {
        "raw_sha256": sha256_file(model),
        "recipe": {k: recipe[k] for k in ("recipe", "model_family", "openmm_iter")},
    }


def relax_reusable(out, stats, model, recipe):
    """A finished relax counts only for the raw model and recipe it was made from: a retry whose new prediction has the
    same file name must not inherit the earlier structure's relaxed coordinates."""
    if not (out.exists() and stats.exists()):
        return False
    return json.loads(stats.read_text()).get("source") == relax_source(model, recipe)


def relax(pp, model, out_dir, recipe):
    """(relax status, relaxed file) with the protocol's recipe; a finished relax is reused from its stats JSON when
    relax_reusable says it belongs to this raw model and recipe. A postprocess exception is a status (`error: ...`),
    never an exception: the row then carries MISSING_MODEL."""
    stem = Path(model).stem
    out, stats = Path(out_dir) / f"{stem}.refined.cif", Path(out_dir) / f"{stem}.refinement_stats.json"
    if not relax_reusable(out, stats, model, recipe):
        out.unlink(missing_ok=True)  # a failed redo must not leave the previous relax to be read back
        stats.unlink(missing_ok=True)
        try:
            pp.postprocess(
                short_chain_copy(model, out_dir),
                out_dir=out_dir,
                recipe=recipe["recipe"],
                model_family=recipe["model_family"],
                openmm_iter=recipe["openmm_iter"],
                use_phenix_for_clash=False,
            )
        except Exception as e:  # noqa: BLE001 - recorded in relax_status, refused at aggregate
            return f"error: {type(e).__name__}: {str(e)[:200]}", out
        if stats.exists():
            rec = {**json.loads(stats.read_text()), "source": relax_source(model, recipe)}
            tmp = stats.with_name(stats.name + ".tmp")
            tmp.write_text(json.dumps(rec, indent=2) + "\n")
            tmp.replace(stats)
    status = json.loads(stats.read_text())["status"] if stats.exists() else "no_stats"
    return status, out


def score_columns(metrics):
    cols = ["model", "n_ref_res"]
    for pre in ("", "relaxed_"):
        cols += [c for m in metrics for c in (f"{pre}{m}", f"{pre}{m}__status")]
    return cols + ["relax_status", "relaxed_model", *BINDING, "scored_at"]


def score_key(protocol):
    """What a score depends on besides the two files: the relax recipe, the metrics and the scorer's version."""
    from evals.scoring import METRICS, OST_VERSION

    return sha256_json({"relax": protocol["relax"], "metrics": list(METRICS), "ost": OST_VERSION})[:16]


def row_ok(r):
    """A score row whose required scores are OK and whose relax produced a file (openmm_failed included)."""
    return all(str(r.get(f"{k}__status")) == "OK" for k in REQUIRED) and str(r.get("relax_status")) in RELAX_OUTCOMES


def structures(ctx):
    """structures.tsv of the run, with the reference column as a string ("" when not available)."""
    return pd.read_csv(
        ctx.run_dir / "structures.tsv",
        sep="\t",
        keep_default_na=False,
        na_values=[""],
        dtype={"target": str, "member": str, "reference": str, "model_sha256": str, "json_sha256": str},
    ).fillna({"member": "", "reference": ""})


def relax_dir(ctx, r):
    member = f"/{r.member}" if r.member else ""
    return ctx.run_dir / "relaxed" / r.part / f"{r.target}{member}" / f"s{r.seed}"


def binding(ctx, st):
    """st with the reference_sha256 and score_key columns a valid score row of each structure must carry."""
    rs = reference_sha256(ctx)
    return st.assign(reference_sha256=[rs[t] for t in st.target], score_key=score_key(ctx.protocol))


def changed_files(st):
    """The structures whose model file differs from the sha256 collect recorded (or is gone)."""
    return [m for m, sha in zip(st.model, st.model_sha256) if not Path(m).is_file() or sha256_file(m) != sha]


def score(card, protocol, ctx, shard, n_shards):
    """The score stage for one shard: relax and score the shard's structures, appending to
    scores/shard_<i>.tsv; rows already scored are skipped."""
    from datetime import datetime

    from evals.scoring import METRICS, score_pair, values

    ref = refs(ctx)
    st = structures(ctx)
    mine = binding(ctx, st[st.reference != ""].reset_index(drop=True).iloc[shard::n_shards])
    for t in sorted(set(mine.target)):
        if ref[t][0] is None or str(ref[t][0]) != str(mine.reference[mine.target == t].iloc[0]):
            raise SystemExit(f"{t}: structures.tsv names another reference than targets.tsv resolves now")
    gone = changed_files(mine)
    if gone:
        raise SystemExit(
            f"{len(gone)} structures differ from the sha256 collect recorded (a later attempt wrote them): "
            f"run --stage collect again, e.g. {gone[0]}"
        )
    tmp = ctx.run_dir / "tmp" / f"shard_{shard:03d}"
    tmp.mkdir(parents=True, exist_ok=True)
    os.environ.update(TMPDIR=str(tmp), OPENMM_CPU_THREADS="1", OMP_NUM_THREADS="1")
    tempfile.tempdir = str(tmp)
    out = ctx.run_dir / "scores" / f"shard_{shard:03d}.tsv"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists() and out.stat().st_size:
        old = pd.read_csv(out, sep="\t", dtype={"relax_status": str, **{k: str for k in BINDING}})
        done = {tuple(r[k] for k in ("model", *BINDING)) for r in old.to_dict("records") if row_ok(r)}
    pp = load_postprocess()
    cols = score_columns(METRICS)
    with open(out, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", lineterminator="\n")
        if not out.stat().st_size:
            w.writeheader()
        for r in mine.itertuples():
            if (r.model, *(getattr(r, k) for k in BINDING)) in done:  # a failed row, or another file's, is scored again
                continue
            rec = score_pair(r.model, r.reference)
            row = {"model": r.model, "n_ref_res": rec.n_ref_res, **values(rec, METRICS)}
            st_, rel = relax(pp, r.model, relax_dir(ctx, r), protocol["relax"])
            row.update(relax_status=st_, relaxed_model=str(rel))
            if rel.exists() and st_ in RELAX_OUTCOMES:
                row.update({f"relaxed_{k}": v for k, v in values(score_pair(rel, r.reference), METRICS).items()})
            else:
                row.update(
                    {f"relaxed_{m}{s}": v for m in METRICS for s, v in (("", None), ("__status", "MISSING_MODEL"))}
                )
            row.update(
                {k: getattr(r, k) for k in BINDING},
                scored_at=datetime.now().astimezone().isoformat(timespec="microseconds"),
            )
            w.writerow(row)
            fh.flush()
    print(f"shard {shard}/{n_shards}: {len(mine)} structures -> {out}")


def scores(ctx):
    """(structures with a reference, each one's latest score row bound to its model file, reference and scoring key;
    rows of an earlier attempt's file or another key are never read)."""
    st = binding(ctx, structures(ctx))
    st = st[st.reference != ""].reset_index(drop=True)
    shards = sorted((ctx.run_dir / "scores").glob("shard_*.tsv"))
    if not shards:
        raise SystemExit(f"no score shards in {ctx.run_dir / 'scores'} (run --stage score)")
    sc = pd.concat(
        [pd.read_csv(f, sep="\t", dtype={"relax_status": str, **{k: str for k in BINDING}}) for f in shards],
        ignore_index=True,
    )
    sc = sc.merge(st[["model", *BINDING]], on=["model", *BINDING], how="inner")
    sc = sc.sort_values("scored_at", kind="stable").drop_duplicates("model", keep="last").drop(columns=list(BINDING))
    return st.drop(columns=list(BINDING[1:])), sc.reset_index(drop=True)


def failed_models(card, protocol, ctx):
    """Structures without a score row or with a failed required score (the rerun stage rescores their shards)."""
    st, sc = scores(ctx)
    ok = {r["model"] for r in sc.to_dict("records") if row_ok(r)}
    return sorted(set(st.model) - ok)


def score_shard_of(st, n):
    """{model: shard} of the scored structures (score() takes every n-th of the structures with a reference)."""
    s = st[st.reference != ""].reset_index(drop=True)
    return pd.Series([i % n for i in range(len(s))], index=s.model)


def _withheld(g, col):
    """The column's values, NaN where its status is not OK."""
    return g[col].where(g[f"{col}__status"] == "OK").astype(float)


def _best(v, low=False):
    """max (min for a lower-is-better metric) of the shipped values; NaN unless every one is OK."""
    return (v.min() if low else v.max()) if v.notna().all() and len(v) else np.nan


def per_target(df, top_n, max_per_member=None):
    """df: one row per structure (part, target, seed, sample, plddt, member, relaxed_<m>(+__status) for tm / lddt_ost /
    gdtts_ost / rmsd_allatom_kabsch, relax_status; optional tm(+__status) raw). One row per target: n_structures,
    best5_tm, best5_lddt, best5_gdtts, best5_rmsd (the min) over the shipped five, top1_tm (relaxed), best5_tm_raw,
    mean_plddt and n_relax_fallback (OpenMM failed: the raw structure was scored as relaxed). A shipped value that is
    missing makes that best-of-5 NaN."""
    rows = []
    for (part, target), g in df.groupby(["part", "target"], sort=True):
        ship = ship_rows(g, top_n, max_per_member)
        ship_tm, lddt = _withheld(ship, "relaxed_tm"), _withheld(ship, "relaxed_lddt_ost")
        gdt, rmsd = (
            _withheld(ship, c) if c in ship.columns else pd.Series([np.nan])
            for c in ("relaxed_gdtts_ost", "relaxed_rmsd_allatom_kabsch")
        )
        raw = _withheld(ship, "tm") if "tm" in ship.columns else pd.Series([np.nan])
        rows.append(
            dict(
                target=target,
                part=part,
                n_structures=len(g),
                best5_tm=_best(ship_tm),
                best5_lddt=_best(lddt),
                best5_gdtts=_best(gdt),
                best5_rmsd=_best(rmsd, low=True),
                top1_tm=ship_tm.iloc[0],
                best5_tm_raw=_best(raw),
                mean_plddt=g.plddt.mean(),
                n_relax_fallback=int((g.relax_status == "openmm_failed").sum()),
            )
        )
    return pd.DataFrame(rows)


def joined(ctx):
    """Every scored structure joined to its latest valid score row (refused while one lacks a row)."""
    st, sc = scores(ctx)
    missing = sorted(set(st.model) - set(sc.model))
    if missing:
        raise SystemExit(f"{len(missing)} structures have no score row (run --stage rerun), e.g. {missing[0]}")
    return st.merge(sc, on="model", validate="one_to_one")


def aggregate(card, protocol, ctx):
    """The aggregate stage: the per-target table of the shipped structures. Raises while a structure has a
    failed score or relax."""
    route = ctx.route()
    df = joined(ctx)
    bad = df[[not row_ok(r) for r in df.to_dict("records")]]
    if len(bad):
        tried = bool(lsf.reruns(ctx))
        status_cols = [f"{k}__status" for k in REQUIRED]
        raise SystemExit(
            f"{len(bad)} structures have a failed score or relax "
            f"({'after a rerun: the run is void' if tried else 'run --stage rerun once'}), e.g.\n"
            f"{bad[['target', 'model', 'relax_status', *status_cols]].head(10).to_string(index=False)}"
        )
    return per_target(df, route["ship"]["top_n"], route["ship"].get("max_per_member"))


def exports(card, protocol, ctx, per):
    """scored_structures.tsv: every scored structure with its latest valid score row and the ship flags."""
    df = joined(ctx)
    df["shipped"], df["ship_rank"] = ship_flags(df, ctx.route()["ship"])
    df = df.sort_values(["part", "target", "member", "seed", "sample"]).reset_index(drop=True)
    return {"scored_structures.tsv": df}
