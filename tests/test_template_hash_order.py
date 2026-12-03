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

"""Template features are a function of the seeded RNG only, not of PYTHONHASHSEED.

PerChainTemplateFeaturizer.__call__ draws each templated chain's training subset (random.randint + random.shuffle
in _select_templates) chain by chain in sorted label order. Iterating a set of chain-id strings would follow the
per-process string hash, so two processes with the same seeds can give different template_coords /
template_coords_mask when two or more chains draw. Toy assembly: label chains A, A.1 (copy, auth A), B, C, D, E
with 6 distinct templates per auth file (template k of chain index c has x = 100 c + k), so every slot names its chain
and rank. Each check runs the featurizer in child processes under PYTHONHASHSEED 0..5 and compares.
Run: PYTHONPATH=. python tests/test_template_hash_order.py
"""

import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile

import numpy as np

CHAINS = [("A", "A"), ("A.1", "A"), ("B", "B"), ("C", "C"), ("D", "D"), ("E", "E")]  # (label, auth)
AUTHS = ["A", "B", "C", "D", "E"]
L = 12
N_TPL = 6
SEEDS = range(30)
HASH_SEEDS = ["0", "1", "2", "3", "4", "5"]


def _write_templates(d):
    for ci, a in enumerate(AUTHS):
        cols = ",".join(f"x_{k},y_{k},z_{k}" for k in range(1, N_TPL + 1))
        rows = [f"ID,resname,resid,{cols}"]
        for r in range(1, L + 1):
            rows.append(f"TOY1_{a}_{r},G,{r}," + ",".join(f"{100 * (ci + 1) + k},{r},0" for k in range(1, N_TPL + 1)))
        with open(os.path.join(d, f"TOY1_{a}.templates.csv"), "w") as fh:
            fh.write("\n".join(rows) + "\n")


def _toy_assembly():
    from biotite.structure import AtomArray

    from nucleo.data.tokenizer import Token, TokenArray

    n = L * len(CHAINS)
    aa = AtomArray(n)
    aa.chain_id = np.repeat([c for c, _ in CHAINS], L)
    aa.res_id = np.tile(np.arange(1, L + 1), len(CHAINS))
    aa.res_name = np.full(n, "G")
    aa.atom_name = np.full(n, "C1'")
    aa.element = np.full(n, "C")
    aa.coord = np.random.default_rng(0).normal(size=(n, 3)).astype(np.float32)
    aa.add_annotation("auth_asym_id", dtype="U4")
    aa.auth_asym_id = np.repeat([a for _, a in CHAINS], L)
    aa.add_annotation("mol_type", dtype="U8")
    aa.mol_type = np.full(n, "rna")
    aa.add_annotation("is_resolved", dtype=bool)
    aa.is_resolved = np.ones(n, dtype=bool)
    tokens = []
    for i in range(n):
        t = Token(1)
        t.atom_indices = [i]
        t.centre_atom_index = i
        tokens.append(t)
    return {"pdb_id": "toy1", "atom_array": aa, "token_array": TokenArray(tokens)}


def _child(tdir):
    """Print one JSON line: per-seed training feature hashes + _select_templates call order, inference hash."""
    from nucleo.data.per_chain_template_featurizer import PerChainTemplateFeaturizer

    d = _toy_assembly()
    out = {"train": [], "order": [], "infer": None}
    feat = PerChainTemplateFeaturizer(templates_dir=tdir, max_templates=4)
    calls = []
    orig = feat._select_templates

    def spy(templates):
        calls.append(AUTHS[int(templates[0]["coords"][0, 0]) // 100 - 1] if templates else None)
        return orig(templates)

    feat._select_templates = spy
    for s in SEEDS:
        random.seed(s)
        np.random.seed(s)
        calls.clear()
        r = feat(d, None, {})
        h = hashlib.sha256(r["template_coords"].tobytes() + r["template_coords_mask"].tobytes()).hexdigest()
        out["train"].append(h)
        out["order"].append(list(calls))
    r = PerChainTemplateFeaturizer(templates_dir=tdir, max_templates=4, inference_mode=True)(d, None, {})
    out["infer"] = hashlib.sha256(r["template_coords"].tobytes() + r["template_coords_mask"].tobytes()).hexdigest()
    print(json.dumps(out))


def _run_children(tdir):
    import nucleo

    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.dirname(os.path.dirname(os.path.abspath(nucleo.__file__)))
    res = {}
    for hs in HASH_SEEDS:
        env["PYTHONHASHSEED"] = hs
        p = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--child", tdir],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        res[hs] = json.loads(p.stdout.strip().splitlines()[-1])
    return res


def test_template_features_independent_of_hash_seed():
    with tempfile.TemporaryDirectory() as tdir:
        _write_templates(tdir)
        res = _run_children(tdir)
    ref = res[HASH_SEEDS[0]]
    # the toy is not trivial: draws vary with the seed, and several chains consume the RNG in each draw
    assert len(set(ref["train"])) > len(SEEDS) // 2, len(set(ref["train"]))
    assert all(len(o) == len(CHAINS) for o in ref["order"]), ref["order"]
    labels_sorted = [AUTHS[0], AUTHS[0]] + AUTHS[1:]  # A, A.1 (both read auth A), B, C, D, E
    for hs, r in res.items():
        # training: the RNG is consumed chain by chain in sorted label order, in every process
        assert all(o == labels_sorted for o in r["order"]), (hs, r["order"][:3])
        diff = [s for s, (a, b) in enumerate(zip(ref["train"], r["train"])) if a != b]
        assert not diff, f"PYTHONHASHSEED={hs}: training template features differ from PYTHONHASHSEED=0 at seeds {diff}"
        assert r["infer"] == ref["infer"], f"PYTHONHASHSEED={hs}: inference template features differ"


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--child":
        _child(sys.argv[2])
    else:
        test_template_features_independent_of_hash_seed()
        print("OK")
