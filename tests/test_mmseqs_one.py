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

"""Tests of scripts/templates/mmseqs_one.py.

Without --db: synthetic checks (chain letters, slot dealing, gate parity with configs_data, dedup, register check,
blank and dealt CSVs through the loader). With --db (a build-db WORK holding the tutorial targets): 9OBM searched
with a cutoff after its release finds 9OBM or a close homolog, with the cutoff on its release day returns no 9OBM hit;
9G4Q (dimer) and 9RVP (protein first) keep at most 4 slots in total and pass preflight_input.py.

Run from the repo root:
  python tests/test_mmseqs_one.py [--db WORK] [--work DIR]
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "templates"))
import mmseqs_one as mo  # noqa: E402

try:  # under pytest: the script's arguments as fixtures (the search tests need a build-db WORK, else they skip)
    import pytest

    @pytest.fixture
    def tmp(tmp_path):
        return str(tmp_path)

    @pytest.fixture
    def db():
        d = os.environ.get("MMSEQS_ONE_TEST_DB", "")
        if not d:
            pytest.skip("set MMSEQS_ONE_TEST_DB to a build-db WORK holding the tutorial targets (or run with --db)")
        return d
except ImportError:
    pass

EX = REPO / "tutorial" / "examples"
OBM_RELEASE = "2025-07-16"


def test_read_chains():
    name, chains, _ = mo.read_chains(EX / "01_monomer_9OBM" / "sequence.fasta")
    assert name == "9OBM" and [c for c, _ in chains] == ["A"] and len(chains[0][1]) == 73
    _, chains, _ = mo.read_chains(EX / "02_protein_complex_9RVP" / "input_msa_off_tpl_off.json")
    assert [c for c, _ in chains] == ["B"], chains  # protein first: the RNA is B
    _, chains, _ = mo.read_chains(EX / "04_dimer_9G4Q" / "input_msa_off_tpl_off.json")
    assert [c for c, _ in chains] == ["A", "B"] and chains[0][1] == chains[1][1]


def test_deal():
    assert mo.deal({"A": 3, "B": 1}, 4) == {"A": 3, "B": 1}
    assert mo.deal({"A": 9, "B": 9}, 4) == {"A": 2, "B": 2}
    assert mo.deal({c: 2 for c in "ABCDE"}, 4) == {"A": 1, "B": 1, "C": 1, "D": 1, "E": 0}
    assert mo.deal({"A": 0, "B": 5}, 4) == {"A": 0, "B": 4}
    assert mo.deal({"A": 1}, 4) == {"A": 1}


def test_gate_matches_loader():
    from configs.configs_data import EVAL_TEMPLATE_GATE as bi

    assert bi["template_gate_feature"] == "local_identity"
    assert (mo.GATE["gate_local_identity"], mo.GATE["gate_min_aligned"], mo.GATE["gate_min_aligned_frac"]) == (
        bi["template_min_similarity"],
        bi["template_min_aligned"],
        bi["template_min_aligned_frac"],
    )


def _cand(tid, X, local, n_aligned):
    return (X, 0.0, 0.0, local, n_aligned, {"template_id": tid})


def test_usable_dedup():
    L = 30
    X = np.random.default_rng(0).normal(size=(L, 3)) * 10
    cands = [
        _cand("1ABC_A", X, 1.0, L),
        _cand("1ABC_B", X + 0.001, 1.0, L),
        _cand("2XYZ_A", X, 1.0, L),
        _cand("3LOW_A", X * 2, 0.8, L),
        _cand("4FEW_A", X * 3, 1.0, 20),
    ]
    keep, dup = mo.usable(cands, L)
    assert keep == [0, 2] and dup == {1: 0}, (keep, dup)  # same entry deduped, other entry kept, gate fails dropped
    keep, dup = mo.usable(cands, L, frozenset({"2XYZ"}))
    assert keep == [0] and dup == {1: 0}, (keep, dup)  # a whole entry excluded
    keep, dup = mo.usable(cands, L, frozenset({"1ABC_A"}))
    assert keep == [1, 2] and dup == {}, (keep, dup)  # one chain excluded: the other chain of the entry moves up


def test_exclude_case():
    ex = mo.exclude_set(" 11bq_A, 2xyz ")
    assert ex == {"11BQ_A", "2XYZ"}, ex
    assert mo.excluded("11BQ_A", ex) and mo.excluded("11bq_A", ex)  # the PDB id matches in any case
    assert not mo.excluded("11BQ_a", ex)  # the chain id is case-sensitive: 11BQ_a is another chain
    assert mo.excluded("2XYZ_a", ex) and mo.excluded("2xyz_B", ex)  # a whole entry, every chain
    assert mo.excluded("11BQ_a", mo.exclude_set("11BQ_a")) and not mo.excluded("11BQ_A", mo.exclude_set("11BQ_a"))


def _write(out, letter, seq, n_slots):
    L = len(seq)
    X = np.random.default_rng(1).normal(size=(L, 3)) * 10
    X[0] = np.nan
    mo.mt.write_chain(out, letter, seq, [(X + k, 1.0, (L - 1) / L, 1.0, L - 1) for k in range(n_slots)])
    return os.path.join(out, f"{letter}{mo.SUFFIX}")


def test_csv_through_loader(tmp):
    from fleet_predict import template_has_coords
    from nucleo.data.per_chain_template_featurizer import PerChainTemplateFeaturizer

    out = os.path.join(tmp, "unit")
    os.makedirs(out)
    seq_a, seq_b = "GGGAAACCCUUCGGGUUUCCCAAAGGGAAACCC", "GCGCAAAAGCGCUUCGGCGCAAAAGCGCAAAA"
    pa, pb = _write(out, "A", seq_a, 3), _write(out, "B", seq_b, 1)
    pc = mo.write_blank(out, "C")
    mo.check_csv(pa, seq_a, [len(seq_a) - 1] * 3)
    mo.check_csv(pc, "ACGU", [])
    for bad in (seq_a[1:], seq_a[:-1] + "A"):  # trimmed and wrong sequence fail the register check
        try:
            mo.check_csv(pa, bad, [len(seq_a) - 1] * 3)
            raise AssertionError("register check passed a wrong sequence")
        except SystemExit:
            pass
    assert template_has_coords(Path(pa)) and not template_has_coords(Path(pc))
    feat = PerChainTemplateFeaturizer(
        templates_dir="/",
        max_templates=4,
        mol_types={"rna"},
        inference_mode=True,
        min_similarity=0.9,
        template_gate_feature="local_identity",
        template_min_aligned=25,
        template_min_aligned_frac=0.8,
    )
    assert feat._load_templates_from_path(Path(pc)) == []
    toks = ["A"] * len(seq_a) + ["B"] * len(seq_b) + ["C"] * 4
    res = list(range(1, len(seq_a) + 1)) + list(range(1, len(seq_b) + 1)) + [1, 2, 3, 4]
    f = feat.featurize_from_paths({"A": pa, "B": pb, "C": pc}, toks, res, ["rna"] * len(toks), len(toks))
    assert int(f["n_templates"]) == 4
    m = f["template_coords_mask"]
    # interleave A_t0, B_t0, A_t1, A_t2; residue 1 of each chain is NaN in every slot
    owners = ["".join(sorted({toks[i] for i in np.where(m[s])[0]})) for s in range(4)]
    assert owners == ["A", "B", "A", "A"], owners
    assert m[:, 0].sum() == 0 and m[:, len(seq_a)].sum() == 0 and m[:, -4:].sum() == 0


def _run(tmp, tag, inp, cutoff, db, cache, extra=()):
    out = os.path.join(tmp, tag)
    subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "templates" / "mmseqs_one.py"),
            "--input",
            str(inp),
            "--cutoff",
            cutoff,
            "--db",
            db,
            "--out",
            out,
            "--cif_cache",
            cache,
            *extra,
        ],
        check=True,
    )
    return out


def _hits(out, letter):
    return pd.read_csv(
        os.path.join(out, f"{letter}.hits.tsv"), sep="\t", dtype={"template_id": str, "release_date": str}
    )


def test_search(tmp, db):
    cache = os.path.join(tmp, "cif_cache")
    after = _run(tmp, "obm_after", EX / "01_monomer_9OBM" / "sequence.fasta", "2025-07-17", db, cache)
    s = pd.read_csv(os.path.join(after, "summary.tsv"), sep="\t", dtype=str)
    print(s.to_string(index=False))
    h = _hits(after, "A")
    slots = h[h.slot > 0].sort_values("slot")
    assert len(slots) >= 1 and len(slots) <= 4
    top = slots.iloc[0]
    assert top.template_id.startswith("9OBM_") or top.local_identity >= 0.95, top.to_dict()
    assert (h.release_date < "2025-07-17").all()

    before = _run(tmp, "obm_before", EX / "01_monomer_9OBM" / "sequence.fasta", OBM_RELEASE, db, cache)
    h = _hits(before, "A")
    assert not h.template_id.str.startswith("9OBM_").any(), "9OBM returned with a cutoff on its release day"
    assert (h.release_date < OBM_RELEASE).all()
    print("9OBM before release: slots", h[h.slot > 0].template_id.tolist())

    for tag, ex, letters in (("g4q", "04_dimer_9G4Q", ["A", "B"]), ("rvp", "02_protein_complex_9RVP", ["B"])):
        inp = EX / ex / "input_msa_off_tpl_off.json"
        out = _run(tmp, tag, inp, "2026-10-01", db, cache)
        cond = json.load(open(os.path.join(out, "conditioning.json")))
        assert sorted(cond["template_csv_files"]) == letters and cond["template_max_slots"] == 4
        n = sum((_hits(out, c).slot > 0).sum() for c in letters)
        assert 1 <= n <= 4, (tag, n)
        subprocess.run(
            [
                sys.executable,
                str(REPO / "scripts" / "rna_predict_select" / "preflight_input.py"),
                os.path.join(out, "input_templates.json"),
            ],
            check=True,
        )
        print(tag, "slots", {c: _hits(out, c)[lambda d: d.slot > 0].template_id.tolist() for c in letters})

    blank = _run(
        tmp,
        "g4q_blank",
        EX / "04_dimer_9G4Q" / "input_msa_off_tpl_off.json",
        "2026-10-01",
        db,
        cache,
        ("--blank_chains", "B"),
    )
    s = pd.read_csv(os.path.join(blank, "summary.tsv"), sep="\t").set_index("chain")
    assert s.loc["B", "status"] == "blank_requested" and s.loc["B", "n_slots"] == 0
    assert pd.read_csv(os.path.join(blank, f"B{mo.SUFFIX}")).shape[0] == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="", help="build-db WORK dir; runs the search tests")
    ap.add_argument("--work", default="", help="dir for test outputs (default: a new temp dir)")
    a = ap.parse_args()
    tmp = a.work or tempfile.mkdtemp(prefix="test_mmseqs_one_")
    os.makedirs(tmp, exist_ok=True)
    test_read_chains()
    test_deal()
    test_gate_matches_loader()
    test_usable_dedup()
    test_exclude_case()
    test_csv_through_loader(tmp)
    print("unit tests: OK")
    if a.db:
        test_search(tmp, a.db)
        print("search tests: OK")
    print(f"outputs in {tmp}")


if __name__ == "__main__":
    main()
