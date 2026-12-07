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

"""Tests of scripts/templates/build_multi_template.py on the tutorial ground truths.

9G4Q chain A against its own sequence (a modified residue at position 2 kept as 'N', every row mapped), 9RVP chain B
(4 unresolved residues left empty), a multi-chain file without a chain and a missing chain refused, the 4-slot cap
keeping the most identical templates, a query that is part of a longer template chain landing on the right residues
(by label_seq, across unresolved residues), and the CSV read back through the template loader.

Run in nucleo from the repo root (or under pytest):
  python tests/test_build_multi_template.py
"""

import csv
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
G4Q = EX / "04_dimer_9G4Q" / "groundtruth.cif"
RVP = EX / "02_protein_complex_9RVP" / "groundtruth.cif"
HRO = EX / "03_ligand_9HRO" / "groundtruth.cif"
SEQ_G4Q = "CCUUGCAUCCACAUGAUUUGAGAUGGUCACACGUUUUGAGGGCGUGGUAAGG"
SEQ_RVP = "CAAGGUGCGGUGCUAACUAAAUCCCUAGCACCCC"


def _c1(path, chain):
    return np.array(
        [[a.pos.x, a.pos.y, a.pos.z] for a in (r.find_atom("C1'", "*") for r in bmt.chain_residues(str(path), chain))]
    )


def _read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _xyz(rows, k):
    return np.array([[float(r[f"{a}_{k}"]) if r[f"{a}_{k}"] else np.nan for a in "xyz"] for r in rows])


def test_self_template(tmp_path):
    q2t, n_ident = bmt.slot(SEQ_G4Q, str(G4Q), "A")
    assert len(q2t) == 52 and n_ident == 51  # residue 2 is modified: written N, a mismatch with coordinates kept
    out = tmp_path / "g4q.csv"
    assert bmt.build(SEQ_G4Q, str(out), [f"{G4Q}:A"]) == 1
    rows = _read(out)
    assert [r["ID"] for r in rows] == [f"q_{i}" for i in range(1, 53)]
    assert "".join(r["resname"] for r in rows) == SEQ_G4Q and list(rows[0]) == [
        "ID",
        "resname",
        "resid",
        "x_1",
        "y_1",
        "z_1",
    ]
    assert np.abs(_xyz(rows, 1) - _c1(G4Q, "A")).max() < 1e-3


def test_unresolved_rows_empty(tmp_path):
    out = tmp_path / "rvp.csv"
    bmt.build(SEQ_RVP, str(out), [f"{RVP}:B"])
    x = _xyz(_read(out), 1)
    filled = ~np.isnan(x[:, 0])
    assert filled.sum() == 30 and len(x) == 34
    assert np.abs(x[filled] - _c1(RVP, "B")).max() < 1e-3  # the 30 resolved C1' in chain order


def test_subdomain_query_maps_by_residue():
    """A query cut from a longer template chain: every mapped row holds the C1' of the residue the cut came from.
    Before 2026-12-03 the alignment joined the modelled residues and charged the template overhang, so 9RVP B
    residues 11-34 mapped 10 of 20 rows to the right residue."""
    import gemmi

    for path, chain, start, end in ((RVP, "B", 10, 34), (RVP, "B", 0, 24), (G4Q, "A", 0, 42), (G4Q, "A", 8, 44)):
        st = gemmi.read_structure(str(path))
        st.setup_entities()
        by_label = {r.label_seq: r.find_atom("C1'", "*") for r in st[0][chain].get_polymer() if r.find_atom("C1'", "*")}
        tseq, _ = bmt.template_sequence(str(path), chain)
        q2t, _ = bmt.slot(tseq[start:end], str(path), chain)
        expected = {i for i in range(end - start) if start + i + 1 in by_label}
        assert set(q2t) == expected, (path.parent.name, start, end, sorted(set(q2t) ^ expected))
        assert all(by_label[start + i + 1].pos.dist(p) < 1e-3 for i, p in q2t.items()), (path.parent.name, start, end)


def test_chain_required(tmp_path):
    for spec in (str(G4Q), f"{G4Q}:Z"):
        try:
            bmt.build(SEQ_G4Q, str(tmp_path / "x.csv"), [spec])
            raise AssertionError(f"{spec} accepted")
        except SystemExit as e:
            assert "chain" in str(e), e
    assert bmt.parse_spec(f"{G4Q}:B") == (str(G4Q), "B") and bmt.parse_spec(str(HRO)) == (str(HRO), None)


def test_cap_keeps_most_identical(tmp_path):
    out = tmp_path / "cap.csv"
    r = subprocess.run(
        [
            sys.executable,
            str(Path(bmt.__file__)),
            SEQ_G4Q,
            str(out),
            str(HRO),
            f"{G4Q}:A",
            f"{G4Q}:B",
            f"{G4Q}:A",
            f"{G4Q}:B",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "kept 4/5" in r.stdout and "dropped (lower id/cov): groundtruth.cif" in r.stdout, r.stdout
    rows = _read(out)
    assert "x_4" in rows[0] and "x_5" not in rows[0]
    ref = {"A": _c1(G4Q, "A"), "B": _c1(G4Q, "B")}
    for k in range(1, 5):  # the unrelated 9HRO hairpin is the one dropped
        x = _xyz(rows, k)
        assert any(np.abs(x - c).max() < 1e-3 for c in ref.values()), k


def test_through_loader(tmp_path):
    from nucleo.data.per_chain_template_featurizer import PerChainTemplateFeaturizer

    out = tmp_path / "loader.csv"
    bmt.build(SEQ_RVP, str(out), [f"{RVP}:B"])
    feat = PerChainTemplateFeaturizer(templates_dir="/", max_templates=4, mol_types={"rna"}, inference_mode=True)
    n = len(SEQ_RVP)
    f = feat.featurize_from_paths({"B": str(out)}, ["B"] * n, list(range(1, n + 1)), ["rna"] * n, n)
    assert int(f["n_templates"]) == 1
    m = np.asarray(f["template_coords_mask"][0]).astype(bool)
    x = _xyz(_read(out), 1)
    assert (m == ~np.isnan(x[:, 0])).all()
    assert np.abs(np.asarray(f["template_coords"][0])[m] - x[m]).max() < 1e-3


def main():
    tmp = Path(tempfile.mkdtemp(prefix="test_build_multi_template_"))
    test_self_template(tmp)
    test_unresolved_rows_empty(tmp)
    test_chain_required(tmp)
    test_cap_keeps_most_identical(tmp)
    test_through_loader(tmp)
    print(f"test_build_multi_template: OK (outputs in {tmp})")


if __name__ == "__main__":
    main()
