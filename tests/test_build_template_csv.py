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

"""Tests of scripts/templates/build_template_csv.py on tutorial targets.

Structure slots (9G4Q chain B from its ground truth, slot order kept), CSV slots (a tutorial JohnTBM slot copied
exactly, sentinels written empty), the refusals (a CSV of another length or sequence, a concat CSV, a protein chain,
more than 4 slots), the blank (header-only) file, the files read back through the template loader on both dimer
chains, and preflight_input.py on an input that names them.

Run in nucleo from the repo root (or under pytest):
  python tests/test_build_template_csv.py
"""

import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "templates"))
import build_multi_template as bmt  # noqa: E402

EX = REPO / "tutorial" / "examples"
BUILD = REPO / "scripts" / "templates" / "build_template_csv.py"
G4Q = EX / "04_dimer_9G4Q"
GT = G4Q / "groundtruth.cif"
INP = G4Q / "input_msa_off_tpl_off.json"
SEQ = "CCUUGCAUCCACAUGAUUUGAGAUGGUCACACGUUUUGAGGGCGUGGUAAGG"


def _build(chain, out, *slots, inp=INP, check=True):
    return subprocess.run(
        [
            sys.executable,
            str(BUILD),
            "--input_json",
            str(inp),
            "--chain",
            chain,
            "--out_dir",
            str(out),
            *map(str, slots),
        ],
        capture_output=True,
        text=True,
        check=check,
    )


def _read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _xyz(rows, k):
    return np.array([[float(r[f"{a}_{k}"]) if r[f"{a}_{k}"] else np.nan for a in "xyz"] for r in rows])


def _c1(chain):
    return np.array(
        [[a.pos.x, a.pos.y, a.pos.z] for a in (r.find_atom("C1'", "*") for r in bmt.chain_residues(str(GT), chain))]
    )


def _refused(tmp_path, tag, *slots, chain="A", inp=INP, expect=""):
    r = _build(chain, tmp_path / tag, *slots, inp=inp, check=False)
    assert r.returncode != 0 and expect in r.stderr, (tag, r.stderr[-400:])
    assert not (tmp_path / tag / f"{chain}.templates.csv").exists(), tag


def test_structure_and_csv_slots(tmp_path):
    out = tmp_path / "mixed"
    _build("B", out, f"{GT}:B", f"{G4Q / 'template_B.templates.csv'}:3")
    rows = _read(out / "B.templates.csv")
    assert [r["ID"] for r in rows] == [f"B_{i}" for i in range(1, 53)]
    assert [r["resid"] for r in rows] == [str(i) for i in range(1, 53)]
    assert "".join(r["resname"] for r in rows) == SEQ
    assert list(rows[0])[3:] == [
        f"{c}_{k}" for k in (1, 2) for c in ("x", "y", "z", "template_id", "similarity", "noise_scale", "source")
    ]
    assert np.abs(_xyz(rows, 1) - _c1("B")).max() < 1e-3  # slot 1: the structure, first as given
    assert rows[0]["template_id_1"] == "groundtruth:B" and rows[0]["source_1"] == "structure"
    src = _read(G4Q / "template_B.templates.csv")
    assert all((r["x_2"], r["y_2"], r["z_2"]) == (s["x_3"], s["y_3"], s["z_3"]) for r, s in zip(rows, src))
    assert rows[0]["template_id_2"] == "" and rows[0]["source_2"] == ""  # the tutorial CSV has no metadata columns


def test_sentinel_written_empty(tmp_path):
    src = _read(G4Q / "template_A.templates.csv")
    src[4].update(x_1="-100000000.0", y_1="nan", z_1="")
    p = tmp_path / "sentinel.templates.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(src[0]))
        w.writeheader()
        w.writerows(src)
    _build("A", tmp_path / "sent", f"{p}:1")
    rows = _read(tmp_path / "sent" / "A.templates.csv")
    assert (rows[4]["x_1"], rows[4]["y_1"], rows[4]["z_1"]) == ("", "", "") and rows[3]["x_1"] == src[3]["x_1"]


def test_refusals(tmp_path):
    _refused(tmp_path, "len", f"{EX / '01_monomer_9OBM' / 'template_A.templates.csv'}:1", expect="chain has 52 nt")
    src = _read(G4Q / "template_A.templates.csv")
    for tag, rows in (
        ("seq", [dict(r, resname="A") if r["resid"] == "8" else r for r in src]),
        ("concat", [dict(r, ID=f"9G4Q_concat_{i}") for i, r in enumerate(src + src, 1)]),
    ):
        p = tmp_path / f"{tag}.csv"
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(src[0]))
            w.writeheader()
            w.writerows(rows)
        _refused(tmp_path, f"r_{tag}", f"{p}:1", expect="resname A != U at residue 8" if tag == "seq" else "104 rows")
    _refused(tmp_path, "noslot", f"{G4Q / 'template_A.templates.csv'}:9", expect="no slot 9")
    _refused(tmp_path, "nok", f"{G4Q / 'template_A.templates.csv'}", expect="CSV:K")
    _refused(tmp_path, "nochain", str(GT), expect="name one explicitly")
    _refused(tmp_path, "five", *[f"{GT}:A"] * 5, expect="at most 4")
    rvp = EX / "02_protein_complex_9RVP" / "input_msa_off_tpl_off.json"
    _refused(tmp_path, "protein", chain="A", inp=rvp, expect="chain A is protein")
    _refused(tmp_path, "nochainletter", chain="C", expect="no chain C")


def test_blank(tmp_path):
    from fleet_predict import template_has_coords

    _build("B", tmp_path / "blank")
    p = tmp_path / "blank" / "B.templates.csv"
    assert p.read_text() == "ID,resname,resid\n" and not template_has_coords(p)


def test_loader_and_preflight(tmp_path):
    from nucleo.data.per_chain_template_featurizer import PerChainTemplateFeaturizer

    out = tmp_path / "dimer"
    _build("A", out, f"{GT}:A", f"{GT}:B")
    _build("B", out, f"{GT}:B")
    feat = PerChainTemplateFeaturizer(templates_dir="/", max_templates=4, mol_types={"rna"}, inference_mode=True)
    n = len(SEQ)
    f = feat.featurize_from_paths(
        {"A": str(out / "A.templates.csv"), "B": str(out / "B.templates.csv")},
        ["A"] * n + ["B"] * n,
        list(range(1, n + 1)) * 2,
        ["rna"] * 2 * n,
        2 * n,
    )
    assert int(f["n_templates"]) == 3
    tc, tm = np.asarray(f["template_coords"]), np.asarray(f["template_coords_mask"]).astype(bool)
    # interleaved A_t0, B_t0, A_t1; each slot covers only its own chain, residue i on token i
    for s, (chain, ref) in enumerate((("A", _c1("A")), ("B", _c1("B")), ("A", _c1("B")))):
        own = slice(0, n) if chain == "A" else slice(n, 2 * n)
        assert tm[s, own].all() and tm[s].sum() == n, s
        assert np.abs(tc[s, own] - ref).max() < 1e-3, s
    blocks = json.loads(INP.read_text())
    blocks[0]["conditioning"] = {
        "template_csv_files": {c: str(out / f"{c}.templates.csv") for c in "AB"},
        "template_max_slots": 4,
    }
    inp = tmp_path / "input_tpl.json"
    inp.write_text(json.dumps(blocks))
    subprocess.run(
        [sys.executable, str(REPO / "scripts" / "rna_predict_select" / "preflight_input.py"), str(inp)], check=True
    )


def main():
    tmp = Path(tempfile.mkdtemp(prefix="test_build_template_csv_"))
    test_structure_and_csv_slots(tmp)
    test_sentinel_written_empty(tmp)
    test_refusals(tmp)
    test_blank(tmp)
    test_loader_and_preflight(tmp)
    print(f"test_build_template_csv: OK (outputs in {tmp})")


if __name__ == "__main__":
    main()
