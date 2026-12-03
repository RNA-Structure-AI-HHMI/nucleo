#!/usr/bin/env python3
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

"""Unit tests for the deployable selectors and the pool tools of scripts/rna_predict_select (run:
python3 tests/test_selection.py [FLEET_OUTPUT_DIR]).
Mostly synthetic pools (confidence read from the row columns via _conf's fallback). The score_pool and build_pool
tests read tutorial outputs: tutorial/outputs/01_monomer_9OBM (tutorial 01) and a fleet_predict.py OUTPUT_DIR
(default tutorial/outputs/fleet_smoke_9OBM, tutorial 05); each is skipped when its output is absent."""

import csv, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HERE = REPO / "scripts" / "rna_predict_select"
sys.path.insert(0, str(HERE))
import selection as S  # noqa: E402

TUT_9OBM = REPO / "tutorial/outputs/01_monomer_9OBM/msa_on_tpl_off/9OBM/seed_101/predictions"
FLEET_DIR = REPO / "tutorial/outputs/fleet_smoke_9OBM"


def _row(cell, i, **conf):
    # pdb_path encodes the cell so _cell_of works; conf fields live on the row (_conf falls back to the row).
    r = {"pdb_path": f"/none/{cell}_msaoff/x_sample_{i}.pdb", "member": f"{cell}_msaoff"}
    r.update(conf)
    return r


def test_backfill_suspect_to_5():
    # A selection of one pick: backfill must reach 5.
    rows = []
    for cell in ("PDB-1", "PDB-2", "Distilled-1"):
        for i in range(4):
            rows.append(_row(cell, i, plddt=90 - i, ptm=0.9 - 0.05 * i, ranking_score=0.9 - 0.05 * i))
    picks = rows[:1]
    padded, _ = S.backfill_to_n(picks, rows, 5)
    assert len(padded) == 5, f"backfill should reach 5, got {len(padded)}"
    assert len({p["pdb_path"] for p in padded}) == 5, "padded picks must be distinct"
    assert all(p in padded for p in picks), "backfill must keep the original picks"
    print("PASS test_backfill_suspect_to_5")


def test_denovo_reserve_gpde_and_drop_corrupt():
    rows = [_row("PDB-1", i, plddt=90 - i) for i in range(5)]
    rows += [_row("ITT_contact", i, plddt=40, gpde=g) for i, g in enumerate([5.0, 2.0, -1])]  # 2.0 best; -1 corrupt
    picks, meta = S.denovo_reserve_top5(rows, reserve=1)
    cond = [p for p in picks if S._cell_of(p) == "ITT_contact"]
    assert len(picks) == 5 and len(cond) == 1, f"expected 5 picks w/ 1 conditioned, got {len(picks)}/{len(cond)}"
    assert cond[0]["gpde"] == 2.0, f"must reserve the gpde-BEST (2.0), not the corrupt -1; got {cond[0]['gpde']}"
    print("PASS test_denovo_reserve_gpde_and_drop_corrupt")


def test_latest_contact_reserve():
    # Single-checkpoint workflow: Nucleo post-CASP base rows + its contact arm (spec id latest_contact).
    rows = [{"pdb_path": f"/none/b/x_sample_{i}.pdb", "member": "nucleo_post_casp", "plddt": 90 - i} for i in range(6)]
    rows += [
        {"pdb_path": f"/none/c/y_sample_{i}.pdb", "member": "latest_contact", "plddt": 95, "gpde": g}
        for i, g in enumerate([3.0, 1.5, 2.0])
    ]
    assert S.canonical_member("latest_contact") == "latest_contact" and "latest_contact" in S.CONDITIONED_CELLS
    picks, meta = S.denovo_reserve_top5(rows, reserve=1)
    cond = [p for p in picks if S._cell_of(p) == "latest_contact"]
    base = [p["plddt"] for p in picks if S._cell_of(p) == "nucleo_post_casp"]
    assert len(cond) == 1 and cond[0]["gpde"] == 1.5 and base == [90, 89, 88, 87], (cond, base)
    print("PASS test_latest_contact_reserve")


def test_open_top5_any_member_conf_plus_obedience():
    # Nucleo CASP fleet shape: 1 template-free member, 4 template members. The 3 confidence slots come from ANY
    # member; the 2 obedience slots may both come from one member and never repeat a confidence pick.
    rows = [_row("PDB-1", i, plddt=70 - i) for i in range(3)]
    for m, p in [("Distilled-3", 90), ("PDB-2", 85), ("Distilled-2", 60), ("Distilled-1", 50)]:
        rows += [_row(m, i, plddt=p - i) for i in range(3)]
    ob = {r["pdb_path"]: 0.1 for r in rows}
    ob["/none/Distilled-3_msaoff/x_sample_0.pdb"] = 0.99  # already a confidence pick: must be skipped
    ob["/none/Distilled-2_msaoff/x_sample_1.pdb"] = 0.9
    ob["/none/Distilled-2_msaoff/x_sample_2.pdb"] = 0.8
    picks, meta = S.open_top5(rows, chain_templates={"A": "unused.csv"}, obedience=ob)
    cells = [S._cell_of(p) for p in picks]
    assert cells[:3] == ["Distilled-3", "PDB-2", "PDB-1"], cells
    assert [p["pdb_path"].split("/")[-1] for p in picks[3:]] == ["x_sample_1.pdb", "x_sample_2.pdb"], picks[3:]
    assert len({p["pdb_path"] for p in picks}) == 5
    nt, _ = S.open_top5(rows)  # no TRUST chain -> one-per-member pLDDT top-5
    assert [S._cell_of(p) for p in nt] == ["Distilled-3", "PDB-2", "PDB-1", "Distilled-2", "Distilled-1"]
    print("PASS test_open_top5_any_member_conf_plus_obedience")


def _write_pdb(path, sep):
    """Two 3-residue chains, the second shifted `sep` A along x. Only the atoms the gate reads."""
    with open(path, "w") as fh:
        n = 0
        for ch, dx in (("A", 0.0), ("B", sep)):
            for i in range(3):
                for nm, off in (("P", 0.0), ("C1'", 1.5), ("N1", 3.0)):
                    n += 1
                    # PDB columns: 13-16 atom name, 18-20 resName, 22 chain, 23-26 resSeq, 31-54 xyz, 77-78 element
                    fh.write(
                        f"ATOM  {n:5d} {' ' + nm:<4s} {'G':>3s} {ch}{i + 1:4d}    "
                        f"{dx + off:8.3f}{i * 5.5:8.3f}{0.0:8.3f}  1.00 50.00          {nm[0]:>2s}\n"
                    )
            fh.write("TER\n")
        fh.write("END\n")


def test_assembly_gate_drops_separated_chains():
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        near, far = f"{d}/near.pdb", f"{d}/far.pdb"
        _write_pdb(near, 4.0)  # chains 4 A apart: in contact
        _write_pdb(far, 40.0)  # 40 A apart: not an assembly
        assert S.chains_in_contact(near), "chains 4 A apart must pass the gate"
        assert not S.chains_in_contact(far), "chains 40 A apart must fail the gate"
        rows = [
            {"pdb_path": far, "member": "Distilled-3", "plddt": 99},
            {"pdb_path": near, "member": "Distilled-2", "plddt": 50},
        ]
        kept, dropped, unreadable = S.assembly_gate(rows)
        assert (
            [r["pdb_path"] for r in kept] == [near] and dropped == 1 and unreadable == 0
        ), f"gate should drop the separated structure, got {kept} {dropped} {unreadable}"
        picks, meta = S.open_top5(rows)
        assert [p["pdb_path"] for p in picks] == [
            near
        ], f"the separated structure outranks on pLDDT but must not be submitted: {picks}"
        assert meta["assembly_gate"] == {"dropped": 1, "unreadable": 0}, meta["assembly_gate"]
        # A pool of only separated structures must still submit something.
        kept, dropped, _ = S.assembly_gate([rows[0]])
        assert kept == [rows[0]] and dropped == 0, "an all-separated pool falls back to itself"
        # Unreadable files are kept and counted, which is what keeps the synthetic pools above working.
        kept, dropped, unreadable = S.assembly_gate([{"pdb_path": f"{d}/missing.pdb", "member": "x"}])
        assert len(kept) == 1 and unreadable == 1, (kept, unreadable)
    print("PASS test_assembly_gate_drops_separated_chains")


def test_backfill_ranks_gpde_lower_first():
    # ITT_contact ranks by ascending gpde; the missing-value sentinel -1 sorts last.
    rows = [_row("ITT_contact", i, plddt=50, gpde=g) for i, g in enumerate([5.0, 1.0, 9.0, -1])]
    out, _ = S.backfill_to_n([], rows, 1)
    assert out[0]["gpde"] == 1.0, f"backfill must take gPDE 1 first, got {out[0]['gpde']}"
    out, _ = S.backfill_to_n([], rows, 4)
    assert [r["gpde"] for r in out] == [1.0, 5.0, 9.0, -1], [r["gpde"] for r in out]
    out, _ = S.backfill_to_n([], rows, 2, rank_by="plddt")  # pLDDT ties: order is still valid, length right
    assert len(out) == 2
    print("PASS test_backfill_ranks_gpde_lower_first")


def test_backfill_runs_assembly_gate():
    # a split assembly must not enter the bundle by backfill, even with the higher pLDDT.
    with tempfile.TemporaryDirectory() as d:
        near, far = f"{d}/near.pdb", f"{d}/far.pdb"
        _write_pdb(near, 4.0)
        _write_pdb(far, 40.0)
        rows = [
            {"pdb_path": far, "member": "Distilled-3", "plddt": 99},
            {"pdb_path": near, "member": "Distilled-3", "plddt": 50},
        ]
        out, n_gated = S.backfill_to_n([], rows, 2, rank_by="plddt")
        assert [r["pdb_path"] for r in out] == [near] and n_gated == 1, (out, n_gated)
    print("PASS test_backfill_runs_assembly_gate")


def _scored_tsv(path, rows):
    cols = ["pred_id", "member", "msa", "plddt", "gpde", "valid", "gate_pass", "composite", "pdb_path"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def test_select_picks_logs_itt_contact_drop():
    # without --reserve-conditioned, select_picks drops the ITT_contact rows and prints their count.
    with tempfile.TemporaryDirectory() as d:
        rows = []
        for i, (m, p) in enumerate(
            [("PDB-1", 90), ("PDB-2", 80), ("ITT_contact", 95), ("ITT_contact", 94), ("Distilled-2", 70)]
        ):
            pdb = f"{d}/m{i}.pdb"
            _write_pdb(pdb, 4.0)
            rows.append(
                {
                    "pred_id": f"p{i}",
                    "member": m,
                    "msa": "on",
                    "plddt": p,
                    "gpde": 1.0 + i,
                    "valid": 1,
                    "gate_pass": 1,
                    "composite": 0,
                    "pdb_path": pdb,
                }
            )
        _scored_tsv(f"{d}/scored.tsv", rows)
        r = subprocess.run(
            [sys.executable, str(HERE / "select_picks.py"), "--scored", f"{d}/scored.tsv", "--out", f"{d}/picks"],
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0, r.stderr
        assert "dropped 2 ITT_contact rows" in r.stdout, r.stdout
        assert "dropped 2 ITT_contact rows" in open(f"{d}/picks/expert/rationale.md").read()
        man = list(csv.DictReader(open(f"{d}/picks/expert/manifest.tsv"), delimiter="\t"))
        assert len(man) == 3 and "ITT_contact" not in {m["member"] for m in man}, man
        r = subprocess.run(
            [
                sys.executable,
                str(HERE / "select_picks.py"),
                "--scored",
                f"{d}/scored.tsv",
                "--out",
                f"{d}/picks_res",
                "--reserve-conditioned",
                "1",
            ],
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0, r.stderr
        man = list(csv.DictReader(open(f"{d}/picks_res/expert/manifest.tsv"), delimiter="\t"))
        assert sum(m["member"] == "ITT_contact" for m in man) == 1, man
        # A reserve with no usable gpde fails instead of shipping a bundle without the reserved slot.
        for x in rows:
            if x["member"] == "ITT_contact":
                x["gpde"] = ""
        _scored_tsv(f"{d}/scored_nogpde.tsv", rows)
        r = subprocess.run(
            [
                sys.executable,
                str(HERE / "select_picks.py"),
                "--scored",
                f"{d}/scored_nogpde.tsv",
                "--out",
                f"{d}/picks_bad",
                "--reserve-conditioned",
                "1",
            ],
            capture_output=True,
            text=True,
        )
        assert r.returncode != 0 and "gpde" in r.stderr, (r.returncode, r.stderr)
    print("PASS test_select_picks_logs_itt_contact_drop")


def test_itt_contact_spec_id_reaches_selector():
    # the contact arm's spec id is itt_contact; build_pool writes the selector's ITT_contact, and select_picks reads
    # a pool with the lowercase itt_contact as ITT_contact with a warning. The test runs the default policy and the
    # reserved-slot policy.
    with tempfile.TemporaryDirectory() as d:
        fleet = Path(d) / "fleet"
        for m, plddt, gpde in (("PDB-1", 90, 9.0), ("itt_contact", 95, 1.0)):
            pdir = fleet / m / "T" / "seed_101" / "predictions"
            pdir.mkdir(parents=True)
            for n in range(3):
                _write_pdb(pdir / f"T_seed_101_sample_{n}.pdb", 4.0)
                json.dump(
                    {"plddt": plddt - n, "gpde": gpde + n, "ptm": 0.5},
                    open(pdir / f"T_seed_101_summary_confidence_sample_{n}.json", "w"),
                )
        man = fleet / "T" / "fleet_top_5_by_plddt" / "manifest.tsv"
        man.parent.mkdir(parents=True)
        man.write_text(
            "ckpt_id\tpdb\nitt_contact\t" f"{fleet}/itt_contact/T/seed_101/predictions/T_seed_101_sample_0.pdb\n"
        )
        (Path(d) / "spec.yaml").write_text(
            "checkpoints:\n"
            "  - {id: PDB-1, use_msa: true, use_template: false}\n"
            "  - {id: itt_contact, use_msa: false, use_template: false}\n"
        )
        r = subprocess.run(
            [
                sys.executable,
                str(HERE / "build_pool.py"),
                "--run",
                f"{d}/spec.yaml",
                str(fleet),
                "--out",
                f"{d}/pool.tsv",
            ],
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0, r.stdout + r.stderr
        assert "all 1 picks in the pool" in r.stdout, r.stdout
        pool = list(csv.DictReader(open(f"{d}/pool.tsv"), delimiter="\t"))
        assert sorted({x["member"] for x in pool}) == ["ITT_contact", "PDB-1"], pool
        assert all(x["pred_id"].startswith(x["member"] + "|") for x in pool), pool
        with open(f"{d}/pool_old.tsv", "w") as f:  # a pool with the spec's lowercase spelling
            f.write(open(f"{d}/pool.tsv").read().replace("ITT_contact", "itt_contact"))
        for name, warn in (("pool.tsv", False), ("pool_old.tsv", True)):
            sp = [sys.executable, str(HERE / "select_picks.py"), "--scored", f"{d}/{name}"]
            r = subprocess.run(sp + ["--out", f"{d}/{name}_def"], capture_output=True, text=True)
            assert r.returncode == 0, r.stderr
            assert ("WARNING member ids itt_contact read as ITT_contact" in r.stderr) == warn, r.stderr
            assert "dropped 3 ITT_contact rows" in r.stdout, r.stdout
            mf = list(csv.DictReader(open(f"{d}/{name}_def/expert/manifest.tsv"), delimiter="\t"))
            assert {m["member"] for m in mf} == {"PDB-1"}, mf
            r = subprocess.run(
                sp + ["--out", f"{d}/{name}_res", "--reserve-conditioned", "1"], capture_output=True, text=True
            )
            assert r.returncode == 0, r.stderr
            mf = list(csv.DictReader(open(f"{d}/{name}_res/expert/manifest.tsv"), delimiter="\t"))
            itt = [m for m in mf if m["member"] == "ITT_contact"]
            assert len(mf) == 4 and len(itt) == 1 and itt[0]["src_pdb_path"].endswith("sample_0.pdb"), mf
    print("PASS test_itt_contact_spec_id_reaches_selector")


def _cpg(v):
    # chain_pair_gpde for protein chain A, RNA chain B (symmetric, as the model writes it)
    return json.dumps([[0.0, v], [v, 0.0]])


def test_interface_pde_ranker():
    # within a member, lower interface PDE first (2, 5, 8), whatever the pLDDT.
    rows = [
        _row("PDB-1", i, plddt=p, chain_pair_gpde=_cpg(v)) for i, (v, p) in enumerate([(2.0, 70), (8.0, 90), (5.0, 80)])
    ]
    picks, meta = S.interface_top5(rows, ["A"], ["B"])
    assert [S.interface_pde(p, ["A"], ["B"]) for p in picks] == [2.0, 5.0, 8.0], meta
    # Members in open-policy order (best pLDDT first); each member's first pick is its lowest interface PDE.
    rows += [
        _row("Distilled-3", i, plddt=p, chain_pair_gpde=_cpg(v)) for i, (v, p) in enumerate([(3.0, 95), (1.0, 60)])
    ]
    picks, meta = S.interface_top5(rows, ["A"], ["B"], top_n=3)
    got = [(S._cell_of(p), S.interface_pde(p, ["A"], ["B"])) for p in picks]
    assert got == [("Distilled-3", 1.0), ("PDB-1", 2.0), ("Distilled-3", 3.0)], got
    assert S.chain_index("chain_27") == 27 and S.chain_index("C") == 2
    assert S.interface_pde(_row("x", 0, chain_pair_gpde="[[0.0]]"), ["A"], ["B"]) is None
    # Through select_picks: the bundle order and a missing chain argument.
    with tempfile.TemporaryDirectory() as d:
        rows = []
        for i, v in enumerate([2.0, 8.0, 5.0]):
            pdb = f"{d}/m{i}.pdb"
            _write_pdb(pdb, 4.0)
            rows.append(
                {"pred_id": f"p{i}", "member": "PDB-1", "plddt": 90 - i, "chain_pair_gpde": _cpg(v), "pdb_path": pdb}
            )
        with open(f"{d}/scored.tsv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
            w.writeheader()
            w.writerows(rows)
        sp = [
            sys.executable,
            str(HERE / "select_picks.py"),
            "--scored",
            f"{d}/scored.tsv",
            "--out",
            f"{d}/picks",
            "--expert",
            "interface-pde",
            "--top-n",
            "3",
        ]
        r = subprocess.run(sp + ["--protein-chains", "A", "--rna-chains", "B"], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        man = list(csv.DictReader(open(f"{d}/picks/expert/manifest.tsv"), delimiter="\t"))
        assert [m["src_pdb_path"][-6:] for m in man] == ["m0.pdb", "m2.pdb", "m1.pdb"], man
        r = subprocess.run(sp, capture_output=True, text=True)
        assert r.returncode != 0 and "--protein-chains" in r.stderr, r.stderr
    print("PASS test_interface_pde_ranker")


def test_score_pool_carries_pool_columns():
    # gpde from pool.tsv survives scoring when the summary JSON is not beside pdb_path; a pool row without a
    # plddt value stops the run.
    if not TUT_9OBM.is_dir():
        print(f"SKIP test_score_pool_carries_pool_columns ({TUT_9OBM} absent: run tutorial 01 first)")
        return
    with tempfile.TemporaryDirectory() as d:
        rows = []
        for i in range(2):
            src = TUT_9OBM / f"9OBM_seed_101_sample_{i}.pdb"
            conf = json.load(open(TUT_9OBM / f"9OBM_seed_101_summary_confidence_sample_{i}.json"))
            dst = f"{d}/9OBM_seed_101_sample_{i}.pdb"  # no summary JSON copied beside it
            shutil.copyfile(src, dst)
            rows.append(
                {
                    "pred_id": f"p{i}",
                    "target": "9OBM",
                    "msa": "on",
                    "member": "PDB-1",
                    "seed": 101,
                    "sample": i,
                    "plddt": conf["plddt"],
                    "gpde": conf["gpde"],
                    "chain_pair_gpde": json.dumps(conf["chain_pair_gpde"]),
                    "pdb_path": dst,
                }
            )
        cols = list(rows[0])
        for name, rs in (("pool.tsv", rows), ("pool_noplddt.tsv", [dict(rows[0], plddt=""), rows[1]])):
            with open(f"{d}/{name}", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols, delimiter="\t")
                w.writeheader()
                w.writerows(rs)
        spec = {"target": "9OBM", "clauses": [{"name": "p", "type": "pairs", "kind": "flag", "positions": [[1, 2]]}]}
        json.dump(spec, open(f"{d}/spec.json", "w"))
        cmd = [sys.executable, str(HERE / "score_pool.py"), "--spec", f"{d}/spec.json", "--no-dssr", "--workers", "1"]
        r = subprocess.run(
            cmd + ["--pool", f"{d}/pool.tsv", "--out", f"{d}/scored.tsv"], capture_output=True, text=True
        )
        assert r.returncode == 0, r.stderr
        out = {x["pred_id"]: x for x in csv.DictReader(open(f"{d}/scored.tsv"), delimiter="\t")}
        assert len(out) == 2, out
        for x in rows:
            assert float(out[x["pred_id"]]["gpde"]) == x["gpde"], (out[x["pred_id"]], x["gpde"])
            assert out[x["pred_id"]]["chain_pair_gpde"] == x["chain_pair_gpde"]
            assert S._f(S._conf(x["pdb_path"], "gpde", out[x["pred_id"]])) == x["gpde"]
        r = subprocess.run(
            cmd + ["--pool", f"{d}/pool_noplddt.tsv", "--out", f"{d}/bad.tsv"], capture_output=True, text=True
        )
        assert r.returncode != 0 and "plddt" in r.stderr, (r.returncode, r.stderr)
    print("PASS test_score_pool_carries_pool_columns")


def test_build_pool_on_fleet_output(fleet_dir=FLEET_DIR, spec=REPO / "fleet_specs/smoke.yaml"):
    # build_pool: one row per PDB on disk, every pdb_path exists with its summary JSON, gpde read, manifest covered.
    fleet_dir = Path(fleet_dir)
    if not fleet_dir.is_dir():
        print(f"SKIP test_build_pool_on_fleet_output ({fleet_dir} absent: run tutorial 05's smoke first)")
        return
    with tempfile.TemporaryDirectory() as d:
        r = subprocess.run(
            [sys.executable, str(HERE / "build_pool.py"), "--run", str(spec), str(fleet_dir), "--out", f"{d}/pool.tsv"],
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0, r.stdout + r.stderr
        rows = list(csv.DictReader(open(f"{d}/pool.tsv"), delimiter="\t"))
        on_disk = [p for p in fleet_dir.glob("*/*/seed_*/predictions/*_sample_*.pdb")]
        assert len(rows) == len(on_disk) > 0, (len(rows), len(on_disk))
        for x in rows:
            assert os.path.exists(x["pdb_path"]) and os.path.exists(x["summary_path"]), x
            assert float(x["gpde"]) >= 0 and float(x["plddt"]) > 0, x
            assert x["msa"] == "on" and x["tpl"] == "off" and x["member"] == "PDB-1", x
            assert len(json.loads(x["chain_pair_gpde"])) >= 1
        # A missing summary JSON stops it.
        bad = Path(d) / "fleet"
        shutil.copytree(fleet_dir, bad, symlinks=True)
        next(bad.glob("*/*/seed_*/predictions/*_summary_confidence_sample_*.json")).unlink()
        r = subprocess.run(
            [sys.executable, str(HERE / "build_pool.py"), "--run", str(spec), str(bad), "--out", f"{d}/bad.tsv"],
            capture_output=True,
            text=True,
        )
        assert r.returncode != 0 and "no summary JSON" in r.stderr, r.stderr
    print("PASS test_build_pool_on_fleet_output")


def test_obedience_reads_gzipped_templates():
    """Open-policy obedience on a gzipped template CSV (mmseqs_one / mmseqs_templates write *.templates.csv.gz) equals
    the plain-CSV result; the template's own C1' trace scored as the prediction gives about 1."""
    import csv, gzip, math, os, tempfile

    if not (os.environ.get("NUCLEO_USALIGN") or shutil.which("USalign")):
        if "pytest" in sys.modules:
            sys.modules["pytest"].skip("USalign not found (NUCLEO_USALIGN or PATH)")
        print("SKIP test_obedience_reads_gzipped_templates (USalign not found: NUCLEO_USALIGN or PATH)")
        return
    d = tempfile.mkdtemp()
    rows = [
        {
            "ID": f"A_{i}",
            "resname": "G",
            "resid": i,
            "x_1": round(9 * math.cos(i * 0.6), 3),
            "y_1": round(9 * math.sin(i * 0.6), 3),
            "z_1": round(2.8 * i, 3),
        }
        for i in range(1, 25)
    ]
    paths = {}
    for name, op in (("plain", open), ("gz", gzip.open)):
        paths[name] = os.path.join(d, "A.templates.csv" + (".gz" if name == "gz" else ""))
        with op(paths[name], "wt") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    pred, n = S._template_c1_pdb(paths["gz"])
    assert n == len(rows)
    tm_plain = S.structure_obedience_tm(pred, {"A": paths["plain"]})
    tm_gz = S.structure_obedience_tm(pred, {"A": paths["gz"]})
    assert tm_plain is not None and tm_gz == tm_plain and tm_gz > 0.99, (tm_plain, tm_gz)
    print(f"PASS test_obedience_reads_gzipped_templates (TM {tm_gz:.3f})")


if __name__ == "__main__":
    test_open_top5_any_member_conf_plus_obedience()
    test_assembly_gate_drops_separated_chains()
    test_backfill_suspect_to_5()
    test_denovo_reserve_gpde_and_drop_corrupt()
    test_latest_contact_reserve()
    test_backfill_ranks_gpde_lower_first()
    test_backfill_runs_assembly_gate()
    test_select_picks_logs_itt_contact_drop()
    test_itt_contact_spec_id_reaches_selector()
    test_interface_pde_ranker()
    test_score_pool_carries_pool_columns()
    test_obedience_reads_gzipped_templates()
    test_build_pool_on_fleet_output(*sys.argv[1:2])
    print("\nALL SELECTION UNIT TESTS PASSED")
