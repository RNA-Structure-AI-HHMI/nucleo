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

"""featurize_from_paths compacts its filled slots to 0..n_templates-1.

The embedders read slots 0..n_templates-1 (rna_template.py `for idx in range(n_templates)`), so a masked or empty slot
ahead of a filled one would hide that template (conditioning.template_slot_mask [0,1,0,0] must give n_templates=1 with
the template in slot 0). Toy CSVs, template k carries x = k (traceable).
Run: PYTHONPATH=. python tests/test_featurize_from_paths_slot_mask.py
"""

import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

from nucleo.data.per_chain_template_featurizer import PerChainTemplateFeaturizer

L = 10


def _write(d, name, n_tpl=4):
    """Per-chain template CSV of L residues; template k has x = k, y = resid at every residue."""
    cols = ["ID", "resname", "resid"] + [f"{a}_{k}" for k in range(1, n_tpl + 1) for a in "xyz"]
    rows = [
        ",".join([f"{name}_{r}", "G", str(r)] + [str(v) for k in range(1, n_tpl + 1) for v in (k, r, 0)])
        for r in range(1, L + 1)
    ]
    p = Path(d) / f"{name}.templates.csv"
    p.write_text("\n".join([",".join(cols)] + rows) + "\n")
    return str(p)


def _feat(chain_to_csv, chains="A", slot_mask=None):
    tok_chains = [c for c in chains for _ in range(L)]
    n = len(tok_chains)
    f = PerChainTemplateFeaturizer(templates_dir="/", max_templates=4, mol_types={"rna"}, inference_mode=True)
    return f.featurize_from_paths(
        chain_to_csv, tok_chains, list(range(1, L + 1)) * len(chains), ["rna"] * n, n, slot_mask=slot_mask
    )


def _slots(out, chains="A"):
    """(chain, template k) of each slot the embedder reads; every slot from n_templates on must be empty."""
    n, m, c = int(out["n_templates"]), out["template_coords_mask"], out["template_coords"]
    assert not m[n:].any(), f"a filled slot lies at or beyond n_templates={n}"
    res = []
    for j in range(n):
        assert m[j].any(), f"slot {j} < n_templates={n} is empty"
        tok = np.flatnonzero(m[j])
        res.append((chains[tok[0] // L], int(c[j, tok[0], 0])))
    return res


def test_mask_compacts_kept_slots():
    with tempfile.TemporaryDirectory() as d:
        a = {"A": _write(d, "1AAA_A")}
        assert _slots(_feat(a, slot_mask=[0, 1, 0, 0])) == [("A", 2)]
        assert _slots(_feat(a, slot_mask=[1, 0, 1, 1])) == [("A", 1), ("A", 3), ("A", 4)]
        assert _slots(_feat(a, slot_mask=[0, 0, 0, 1])) == [("A", 4)]
        assert _feat(a, slot_mask=[0, 0, 0, 0]) == {}


def test_no_mask_and_all_ones_unchanged():
    with tempfile.TemporaryDirectory() as d:
        a = {"A": _write(d, "1AAA_A")}
        ref = _feat(a)
        exp = np.zeros((4, L, 3), dtype=np.float32)
        exp[:, :, 0] = np.arange(1, 5)[:, None]
        exp[:, :, 1] = np.arange(1, L + 1)[None, :]
        assert int(ref["n_templates"]) == 4 and np.array_equal(ref["template_coords"], exp)
        assert np.array_equal(ref["template_coords_mask"], np.ones((4, L), dtype=np.int32))
        for sm in ([1, 1, 1, 1], [1, 1]):  # a short mask is padded with 1
            out = _feat(a, slot_mask=sm)
            assert set(out) == set(ref) and int(out["n_templates"]) == 4
            assert all(np.array_equal(out[k], ref[k]) for k in ("template_coords", "template_coords_mask"))
        out = _feat(a, slot_mask=[1, 1, 0, 0])  # a prefix mask keeps the first two slots in place
        assert int(out["n_templates"]) == 2 and np.array_equal(out["template_coords"][:2], exp[:2])
        assert not out["template_coords_mask"][2:].any() and not out["template_coords"][2:].any()


def test_two_chains_mask_indexes_interleaved_slots():
    with tempfile.TemporaryDirectory() as d:
        ab = {"A": _write(d, "1AAA_A", 2), "B": _write(d, "1AAA_B", 2)}
        assert _slots(_feat(ab, "AB"), "AB") == [("A", 1), ("B", 1), ("A", 2), ("B", 2)]
        assert _slots(_feat(ab, "AB", slot_mask=[0, 1, 1, 0]), "AB") == [("B", 1), ("A", 2)]


def test_chain_without_tokens_leaves_no_gap():
    """A template_csv_files letter naming no query chain (C on an A-only query) fills no token and leaves no empty
    slot between A's in the interleave (A1, C1, A2, C2 with n_templates 2 would make the embedder read A1 and an empty
    slot)."""
    with tempfile.TemporaryDirectory() as d:
        p = _write(d, "1AAA_A", 2)
        assert _slots(_feat({"A": p, "C": p})) == [("A", 1), ("A", 2)]


if __name__ == "__main__":
    tests = [
        test_mask_compacts_kept_slots,
        test_no_mask_and_all_ones_unchanged,
        test_two_chains_mask_indexes_interleaved_slots,
        test_chain_without_tokens_leaves_no_gap,
    ]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL {t.__name__}")
            traceback.print_exc()
    print("OK" if not failed else f"{failed} FAILED")
    sys.exit(1 if failed else 0)
