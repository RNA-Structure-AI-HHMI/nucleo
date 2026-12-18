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

"""CPU-only tests for facility_location / facility_location_ptm ranking in runner/rank_predictions.py."""

import csv
import json
from pathlib import Path

import gemmi
import numpy as np

from runner.rank_predictions import (
    fleet_rank_and_symlink,
    pairwise_c1_tm_matrix,
    rank_and_symlink,
    select_facility_location,
)


def _write_rna_cif(path: Path, coords: np.ndarray, chain_name: str = "A") -> None:
    st = gemmi.Structure()
    st.name = "test"
    model = gemmi.Model("1")
    chain = gemmi.Chain(chain_name)
    for i, xyz in enumerate(coords, start=1):
        res = gemmi.Residue()
        res.name = "A"
        res.seqid = gemmi.SeqId(i, " ")
        atom = gemmi.Atom()
        atom.name = "C1'"
        atom.element = gemmi.Element("C")
        atom.pos = gemmi.Position(float(xyz[0]), float(xyz[1]), float(xyz[2]))
        res.add_atom(atom)
        chain.add_residue(res)
    model.add_chain(chain)
    st.add_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    st.make_mmcif_document().write_file(str(path))


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q


def test_pairwise_tm_se3_invariance_and_reflection_exclusion():
    rng = np.random.default_rng(7)
    base = rng.normal(scale=12.0, size=(36, 3))
    rot = _random_rotation(rng)
    shift = np.array([42.0, -17.5, 9.3])
    moved = base @ rot.T + shift
    mirror = base.copy()
    mirror[:, 0] *= -1.0

    sim = pairwise_c1_tm_matrix([base, moved, mirror])
    assert sim.shape == (3, 3)
    assert np.allclose(np.diag(sim), 1.0, atol=1e-12)
    assert np.isclose(sim[0, 1], 1.0, atol=1e-10)
    assert np.isclose(sim[0, 1], sim[1, 0], atol=1e-12)
    assert sim[0, 2] < 0.7, f"mirror reflection should not score as identical: {sim[0, 2]}"


def test_facility_location_covers_distinct_modes_instead_of_clones():
    # 6 clones of mode A, 2 of mode B, 2 of mode C (mutually far apart)
    sim = np.zeros((10, 10), dtype=np.float64)
    modes = [list(range(0, 6)), [6, 7], [8, 9]]
    for grp in modes:
        for i in grp:
            for j in grp:
                sim[i, j] = 1.0

    picks = select_facility_location(sim, top_n=3)
    chosen = [idx for idx, _ in picks]
    gains = [g for _, g in picks]
    assert chosen == [0, 6, 8], f"expected one representative per mode in descending mass order, got {chosen}"
    assert np.allclose(gains, [0.6, 0.2, 0.2], atol=1e-12)


def test_facility_location_weights_reorder_modes():
    sim = np.eye(2, dtype=np.float64)
    picks = select_facility_location(sim, top_n=2, weights=np.array([0.2, 0.8]))
    assert [i for i, _ in picks] == [1, 0]
    assert np.allclose([g for _, g in picks], [0.8, 0.2], atol=1e-12)


def test_rank_and_symlink_end_to_end_cif(tmp_path):
    rng = np.random.default_rng(123)
    mode_a = rng.normal(scale=10.0, size=(32, 3))
    mode_b = rng.normal(scale=10.0, size=(32, 3))
    # 4 rotated clones of mode A with high pLDDT, 1 sample of mode B with lower pLDDT
    samples = [
        (101, 0, mode_a, 90.0, 0.80),
        (101, 1, mode_a @ _random_rotation(rng).T + 5.0, 89.0, 0.80),
        (102, 0, mode_a @ _random_rotation(rng).T - 3.0, 88.0, 0.80),
        (102, 1, mode_a @ _random_rotation(rng).T + 8.0, 87.0, 0.80),
        (103, 0, mode_b, 70.0, 0.75),
    ]
    for seed, sidx, xyz, plddt, ptm_rna in samples:
        pdir = tmp_path / "T1" / f"seed_{seed}" / "predictions"
        _write_rna_cif(pdir / f"T1_seed_{seed}_sample_{sidx}.cif", xyz)
        (pdir / f"T1_seed_{seed}_summary_confidence_sample_{sidx}.json").write_text(
            json.dumps({"plddt": plddt, "ptm": ptm_rna, "ptm_rna": ptm_rna})
        )

    for key in ("facility_location", "facility_location_ptm"):
        manifest = rank_and_symlink(dump_dir=tmp_path, sample_name="T1", top_n=2, rank_by=key)
        assert manifest is not None
        rows = list(csv.DictReader(open(manifest), delimiter="\t"))
        assert len(rows) == 2
        # Rank 1 is the mode-A medoid; rank 2 is mode B (seed 103) rather than a second clone of mode A
        assert (int(rows[0]["seed"]), int(rows[0]["sample_idx"])) in {(101, 0), (101, 1), (102, 0), (102, 1)}
        assert (int(rows[1]["seed"]), int(rows[1]["sample_idx"])) == (103, 0)
        assert float(rows[0][key]) > float(rows[1][key]) > 0.0


def test_fleet_facility_location_respects_max_per_ckpt(tmp_path):
    rng = np.random.default_rng(9)
    mode_a = rng.normal(scale=10.0, size=(24, 3))
    mode_b = rng.normal(scale=10.0, size=(24, 3))
    mode_c = rng.normal(scale=10.0, size=(24, 3))

    # ckpt m0 has two distinct modes; m1 has mode_c. With max_per_ckpt=1, top_n=2 must pick one from each.
    for cid, items in [("m0", [(0, mode_a), (1, mode_b)]), ("m1", [(0, mode_c)])]:
        pdir = tmp_path / cid / "T1" / "seed_101" / "predictions"
        for sidx, xyz in items:
            _write_rna_cif(pdir / f"T1_seed_101_sample_{sidx}.cif", xyz)
            (pdir / f"T1_seed_101_summary_confidence_sample_{sidx}.json").write_text(
                json.dumps({"plddt": 80.0, "ptm": 0.6})
            )

    manifest = fleet_rank_and_symlink(
        output_dir=tmp_path,
        sample_name="T1",
        ckpt_ids=["m0", "m1"],
        top_n=2,
        rank_by="facility_location_ptm",
        max_per_ckpt=1,
    )
    assert manifest is not None
    rows = list(csv.DictReader(open(manifest), delimiter="\t"))
    assert {r["ckpt_id"] for r in rows} == {"m0", "m1"}
