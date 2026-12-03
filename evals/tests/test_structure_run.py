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

"""A structure-eval run through the CLI on a fabricated run dir (no GPU, no scorer): aggregate writes per_target.tsv,
scored_structures.tsv and integrity.json (counts against expected.json, structure files, task status, GPU census, code
record), compare sets the run beside the published rows on the same targets, and rerun lists a failed or incomplete
element once, then voids it. A target expected but never predicted fails integrity; a score row of an overwritten
structure is never reused."""

import json

import gemmi
import pandas as pd
import pytest

from evals import __main__ as M
from evals.lib import lsf
from evals.lib.card import load
from evals.lib.context import Ctx
from evals.lib.protocol import Protocol
from evals.lib.util import EVALS
from evals.lib.util import sha256_file
from evals.scoring import pipeline as PL
from evals.scoring.pipeline import score_columns
from evals import scoring

CARD = EVALS / "cards/nucleo_post_casp.yaml"
TARGETS = ("9cfn", "9e74")


def tiny_cif(path, b):
    st = gemmi.Structure()
    m, ch, r = gemmi.Model("1"), gemmi.Chain("A"), gemmi.Residue()
    r.name, r.seqid = "G", gemmi.SeqId(1, " ")
    for i, n in enumerate(("P", "C1'", "N9")):
        a = gemmi.Atom()
        a.name, a.element, a.pos, a.b_iso, a.occ = n, gemmi.Element(n[0]), gemmi.Position(i, 0, 0), b, 1.0
        r.add_atom(a)
    ch.add_residue(r)
    m.add_chain(ch)
    st.add_model(m)
    st.setup_entities()
    st.make_mmcif_document().write_file(str(path))


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setenv("NUCLEO_EVALS_ROOT", str(tmp_path))
    monkeypatch.delenv("NUCLEO_INTERNAL_EVAL_DIR", raising=False)
    monkeypatch.setattr(PL, "loader_targets", lambda protocol, pc: set(TARGETS))
    p = Protocol()
    ctx = Ctx("structure_external", load(CARD), p, "local")
    ctx.start()
    route = ctx.route()
    tasks, rows, scores = [], [], []
    ref = {t: str(EVALS.parent / f"benchmark/data/gt/external/{t.upper()}.pdb") for t in TARGETS}
    ref_sha, key = PL.reference_sha256(ctx), PL.score_key(p)
    for seed in route["seeds"]:
        base = ctx.run_dir / "external" / f"s{seed}"
        attempt = base / f"external_s{seed}_20260101_000000"
        attempt.mkdir(parents=True)
        (attempt / PL.META).write_text(
            json.dumps({"sha256": ctx.card.sha256, "step": ctx.card.step, "ema": ctx.card.raw["ema"]})
        )
        tasks.append(lsf.Task(f"external_s{seed}", "external", ["true"], str(base)))
        (base / "provenance.json").write_text(json.dumps({"exit_code": 0}))
        for t in TARGETS:
            d = attempt / "predictions/eval_external" / f"step_0_eval_external_{t}" / f"seed_{seed}" / "predictions"
            d.mkdir(parents=True)
            for s in range(route["n_sample"]):
                plddt = 50 + seed - 100 + s
                cif = d / f"{t}_seed_{seed}_sample_{s}.cif"
                tiny_cif(cif, plddt)
                js = d / f"{t}_seed_{seed}_summary_confidence_sample_{s}.json"
                js.write_text(json.dumps({"plddt": plddt}))
                rows.append(
                    dict(
                        part="external",
                        target=t,
                        member="",
                        seed=seed,
                        sample=s,
                        model=str(cif),
                        reference=ref[t],
                        plddt=plddt,
                        gpde=1.0,
                        ptm=0.5,
                        ptm_rna=0.5,
                        ranking_score=0.5,
                        model_sha256=sha256_file(cif),
                        json_sha256=sha256_file(js),
                    )
                )
                v = 0.4 + (seed - 100) / 100 + s / 1000
                sc = {
                    "model": str(cif),
                    "n_ref_res": 30,
                    "relax_status": "ok",
                    "relaxed_model": str(cif),
                    "model_sha256": sha256_file(cif),
                    "reference_sha256": ref_sha[t],
                    "score_key": key,
                    "scored_at": "2026-01-01T00:00:00",
                }
                for pre in ("", "relaxed_"):
                    for m_ in scoring.METRICS:
                        sc[f"{pre}{m_}"], sc[f"{pre}{m_}__status"] = (v * 10 if "rmsd" in m_ else v), "OK"
                scores.append(sc)
    gs = lsf.groups(tasks, ctx)
    lsf.write(ctx, gs)
    M.write_expected(ctx, PL, gs)
    ctx.log_dir.mkdir(parents=True, exist_ok=True)
    (ctx.log_dir / "census.out").write_text("".join(f"[evals] task={t.id} gpu=GPU X queue= host=h\n" for t in tasks))
    st = pd.DataFrame(rows)
    from evals.scoring.pipeline import ship_flags

    st["shipped"] = ship_flags(st, route["ship"])[0]
    st.to_csv(ctx.run_dir / "structures.tsv", sep="\t", index=False)
    got = PL.collect(ctx.card, p, ctx)  # collect reads the same files the fixture lists
    assert len(got) == len(st) and set(got.model) == set(st.model) and set(got.model_sha256) == set(st.model_sha256)
    (ctx.run_dir / "scores").mkdir()
    pd.DataFrame(scores, columns=score_columns(scoring.METRICS)).to_csv(
        ctx.run_dir / "scores/shard_000.tsv", sep="\t", index=False
    )
    return ctx


def test_aggregate_and_compare(run, capsys):
    M.main(["run", "structure_external", "--card", str(CARD), "--stage", "aggregate"])
    integ = json.loads((run.run_dir / "integrity.json").read_text())
    assert integ["ok"], integ["problems"]
    assert integ["n_targets"] == {"cell": 27, "expected": 2, "predicted": 2, "scored": 2}
    assert len(integ["not_predicted"]) == 25 and "9cfn" not in integ["not_predicted"]
    assert "changed" in integ["code"]
    per = pd.read_csv(run.run_dir / "per_target.tsv", sep="\t")
    assert list(per.target) == list(TARGETS) and (per.best5_tm.round(4) == 0.554).all()
    assert (per.n_structures == 75).all()
    assert (run.run_dir / "RESULTS_README.md").exists() and (run.run_dir / "scored_structures.tsv").exists()
    M.main(["compare", "structure_external", "--card", str(CARD)])
    cmp = pd.read_csv(run.run_dir / "compare.tsv", sep="\t").set_index("metric")
    assert cmp.at["best5_tm", "n"] == 2 and cmp.at["best5_tm", "against"] == "nucleo_post_casp"
    assert "n = 2 of the cell's 27 targets" == cmp.at["best5_tm", "label"]


def test_rerun_once_then_void(run, capsys):
    bad = run.run_dir / "external" / "s103" / "provenance.json"
    bad.write_text(json.dumps({"exit_code": 1}))
    sub, void = M.rerun(run, None, dry_run=True)
    assert sub == {"external": [3]} and not void
    lsf.record_rerun(run, "external", [3], "local")
    sub, void = M.rerun(run, None, dry_run=True)
    assert not sub and list(void["external"]) == [3]


def test_compare_refuses_unchecked_run(run):
    with pytest.raises(SystemExit, match="not a checked run"):
        M.main(["compare", "structure_external", "--card", str(CARD)])


def test_expected_target_without_structures_fails(run):
    st = pd.read_csv(run.run_dir / "structures.tsv", sep="\t", dtype={"target": str})
    st[st.target != "9e74"].to_csv(run.run_dir / "structures.tsv", sep="\t", index=False)
    assert M.main(["run", "structure_external", "--card", str(CARD), "--stage", "aggregate"]) == 1
    integ = json.loads((run.run_dir / "integrity.json").read_text())
    assert not integ["ok"] and any("9e74/seed 101: 0 structures (want 5)" in p for p in integ["problems"])
    with pytest.raises(SystemExit, match="not a checked run"):
        M.main(["compare", "structure_external", "--card", str(CARD)])


def test_failed_task_fails_integrity(run):
    (run.run_dir / "external" / "s105" / "provenance.json").write_text(json.dumps({"exit_code": 2}))
    assert M.main(["run", "structure_external", "--card", str(CARD), "--stage", "aggregate"]) == 1
    integ = json.loads((run.run_dir / "integrity.json").read_text())
    assert integ["problems"] == ["external[5]: exit 2"]


def test_overwritten_structure_is_not_reused(run):
    st = PL.structures(run)
    cif = st.model[0]
    tiny_cif(cif, float(st.plddt[0]) + 0.01)  # a later attempt writes the same path
    assert M.main(["run", "structure_external", "--card", str(CARD), "--stage", "aggregate"]) == 1
    integ = json.loads((run.run_dir / "integrity.json").read_text())
    assert any("differs from the sha256 collect recorded" in p for p in integ["problems"])
    st.loc[0, "model_sha256"] = sha256_file(cif)  # collected again: the old score row no longer counts
    st.to_csv(run.run_dir / "structures.tsv", sep="\t", index=False)
    assert cif in PL.failed_models(run.card, run.protocol, run)
    with pytest.raises(SystemExit, match="no score row"):
        PL.joined(run)


def test_incomplete_element_is_rerun(run):
    for f in (run.run_dir / "external" / "s102").glob("*/predictions/*/*9cfn/seed_102/predictions/*_sample_*.cif"):
        f.unlink()
    inc = PL.incomplete(run.card, run.protocol, run)
    assert list(inc) == ["external"] and list(inc["external"]) == [2] and "incomplete outputs" in inc["external"][2]


def test_local_failures_exit_non_zero(run, monkeypatch):
    monkeypatch.setattr(M, "launch", lambda ctx, gs, depend=None: {"score": {1: 1}})
    with pytest.raises(SystemExit, match="1 score shards failed"):
        M.main(["run", "structure_external", "--card", str(CARD), "--stage", "score"])


def test_loader_targets(tmp_path, monkeypatch):
    from configs.configs_data import data_configs

    b = data_configs["eval_external"]["base_info"]
    idx, ids = tmp_path / "test_processed_indices.csv", tmp_path / "ids.txt"
    pd.DataFrame({"pdb_id": ["aa1", "aa1", "bb2", "cc3"], "num_tokens": [100, 100, 2000, 50]}).to_csv(idx, index=False)
    ids.write_text("AA1\nbb2\n")
    monkeypatch.setitem(b, "indices_fpath", str(idx))
    monkeypatch.setitem(b, "pdb_list", str(ids))
    p = Protocol()
    assert PL.token_cap(p) == 1024
    assert PL.loader_targets(p, {"test_set": "eval_external"}) == {"aa1"}  # bb2 above the cap, cc3 not a member
    monkeypatch.setitem(b, "indices_fpath", str(tmp_path / "absent.csv"))
    assert PL.loader_targets(p, {"test_set": "eval_external"}) == set()


def test_expected_refused_without_inputs_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("NUCLEO_EVALS_ROOT", str(tmp_path))
    monkeypatch.setattr(PL, "loader_targets", lambda protocol, pc: set())
    ctx = Ctx("structure_external", load(CARD), Protocol(), "local")
    ctx.start()
    gs = lsf.groups([lsf.Task("external_s101", "external", ["true"], str(tmp_path / "t"))], ctx)
    with pytest.raises(SystemExit, match="no target has input data"):
        M.write_expected(ctx, PL, gs)
    assert not (ctx.run_dir / "expected.json").exists()
    monkeypatch.setattr(PL, "loader_targets", lambda protocol, pc: set(TARGETS))  # the data root set: submit again
    exp = M.write_expected(ctx, PL, gs)
    assert exp["tasks"]["external_s101"]["targets"] == sorted(TARGETS) and len(exp["no_input"]) == 25


def test_score_cache_is_bound_to_the_file(run, monkeypatch):
    """score() itself (scorer and relax stubbed): a second pass rescores nothing, a structure rewritten after collect
    is refused, and after a new collect only that structure is scored again and joined() reads its new row."""
    from types import SimpleNamespace

    calls = []

    def score_pair(model, reference, **kw):
        calls.append(str(model))
        return SimpleNamespace(n_ref_res=30)

    def values(rec, metrics):
        return {k: v for m in metrics for k, v in ((m, 0.5), (f"{m}__status", "OK"))}

    monkeypatch.setattr(scoring, "score_pair", score_pair)
    monkeypatch.setattr(scoring, "values", values)
    monkeypatch.setattr(PL, "load_postprocess", lambda: None)
    monkeypatch.setattr(PL, "relax", lambda pp, model, out_dir, recipe: ("ok", __import__("pathlib").Path(model)))
    (run.run_dir / "scores/shard_000.tsv").unlink()
    n = len(PL.structures(run))
    PL.score(run.card, run.protocol, run, 0, 1)
    assert len(calls) == 2 * n  # raw and relaxed per structure
    calls.clear()
    PL.score(run.card, run.protocol, run, 0, 1)
    assert calls == []
    st = PL.structures(run)
    cif = st.model[0]
    tiny_cif(cif, float(st.plddt[0]) + 0.01)
    with pytest.raises(SystemExit, match="differ from the sha256 collect recorded"):
        PL.score(run.card, run.protocol, run, 0, 1)
    PL.collect(run.card, run.protocol, run).to_csv(run.run_dir / "structures.tsv", sep="\t", index=False)
    PL.score(run.card, run.protocol, run, 0, 1)
    assert calls == [cif, cif]
    j = PL.joined(run).set_index("model")
    assert j.at[cif, "model_sha256"] == sha256_file(cif) and len(j) == n
