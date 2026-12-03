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

"""DNA/RNA hybrid entities in MSAFeaturizer. Without the hybrid branch, entity_poly_type
"polydeoxyribonucleotide/polyribonucleotide hybrid" falls to the ligand placeholder, a protein-alphabet query row
(G -> GLY, U / C -> CYS, A -> ALA) and profile. With it: a per-residue nucleic-acid query row (O2' -> RNA alphabet,
else DNA alphabet: equal to the tokens' restype), the RNA MSA store only for an entity whose residues are at least
half ribonucleotides, query-only otherwise; every non-hybrid column, the depth and the protein-cap decision stay as without the branch. With an RNA
store that holds the hybrid's sequence, a DNA-majority hybrid entity (5KIF, dna_v340 train; the core pool holds none:
its below-share hybrid chains such as 6VPC D sit in non-hybrid entities) stays query-only and an RNA-majority one
(246D) reads it.
Run: PYTHONPATH=. PYTHONHASHSEED=0 python tests/test_hybrid_msa.py
"""

import gzip
import json
import os
import sys
import tempfile
import traceback
import unittest

import numpy as np

import nucleo.data.msa.msa_featurizer as mf
from nucleo.data.constants import DNA_CHAIN, RNA_CHAIN, STD_RESIDUES_WITH_GAP
from nucleo.utils.file_io import load_pickle

from configs.configs_data import DATA_ROOT_DIR as D

_NEEDS_DATA = unittest.skipUnless(os.path.isdir(f"{D}/rna_pdb_core") and os.path.isdir(f"{D}/dna_v340"), f"rna_pdb_core, dna_v340 not found under the data root {D!r}")
CORE = f"{D}/rna_pdb_core/train_processed_r3"
DNA340 = f"{D}/dna_v340/train_processed"
# core pkls with a hybrid entity, plus one without
HYBRID_PKLS = [f"{CORE}/{p}.pkl.gz" for p in ("246d", "1n7a", "2z74", "4e7a", "5dh6", "7kjx", "8ydc")]
PLAIN_PKLS = [f"{CORE}/1ehz.pkl.gz"]


def _load(p):
    with gzip.open(p, "rb") as fh:
        return load_pickle(fh)


def _features(d, cap=None, rna_store=None):
    """MSA features, stores off; rna_store = (seq -> dir json, msa root) switches the RNA store on."""
    kw = (
        {}
        if rna_store is None
        else {
            "rna_seq_or_filename_to_msadir_jsons": [rna_store[0]],
            "rna_msadir_raw_paths": [rna_store[1]],
            "rna_indexing_methods": ["sequence"],
        }
    )
    f = mf.MSAFeaturizer(
        dataset_name="t",
        enable_prot_msa=False,
        enable_rna_msa=rna_store is not None,
        inference_mode=True,
        prot_depth_cap_with_rna=cap,
        **kw,
    )
    aa = d["atom_array"]
    e2a = {}
    for e, a in zip(aa.label_entity_id, aa.asym_id_int):
        e2a.setdefault(str(e), set()).add(int(a))
    return f.make_msa_features(d, None, {k: sorted(v) for k, v in e2a.items()})


def _pre_fix(d, cap=None):
    """The same featurizer with the hybrid branch switched off."""
    keep = mf.HYBRID_POLY_TYPE
    mf.HYBRID_POLY_TYPE = "__off__"
    try:
        return _features(d, cap)
    finally:
        mf.HYBRID_POLY_TYPE = keep


def _hybrid_token_mask(d):
    aa, ta = d["atom_array"], d["token_array"]
    ca = aa[ta.get_annotation("centre_atom_index")]
    pt = d["entity_poly_type"]
    return ca, np.array([pt.get(str(e)) == mf.HYBRID_POLY_TYPE for e in ca.label_entity_id])


@_NEEDS_DATA
def test_246d_values():
    d = _load(f"{CORE}/246d.pkl.gz")
    out = _features(d)
    ca, hyb = _hybrid_token_mask(d)
    assert hyb[:8].all() and len(set(ca.label_entity_id[hyb])) == 1, "246D: tokens 1-8 are its hybrid entity"
    assert out["msa"][0, :8].tolist() == [22, 24, 21, 24, 21, 24, 21, 28], out["msa"][0, :8]
    assert out["profile"].argmax(-1)[:8].tolist() == [22, 24, 21, 24, 21, 24, 21, 28]
    assert _pre_fix(d)["msa"][0, :8].tolist() == [7, 4, 0, 4, 0, 4, 0, 4]  # GLY / CYS / ALA without the branch
    aid = int(ca.asym_id_int[0])
    eid = str(ca.label_entity_id[0])
    ctype, q = mf.hybrid_chain_query(d["atom_array"], aid, d["sequences"][eid])
    assert ctype == RNA_CHAIN, ctype  # 7 of 8 residues carry O2'


@_NEEDS_DATA
def test_query_row_equals_restype_and_rest_unchanged():
    n_hyb = n_other = 0
    for p in HYBRID_PKLS:
        d = _load(p)
        new, old = _features(d), _pre_fix(d)
        ca, hyb = _hybrid_token_mask(d)
        assert hyb.any(), p
        names = ca.res_name.astype(str)
        std = np.array([n in STD_RESIDUES_WITH_GAP for n in names])
        exp = np.array([STD_RESIDUES_WITH_GAP.get(n, -1) for n in names])
        bad = np.where(hyb & std & (new["msa"][0] != exp))[0]
        assert not len(bad), (p, [(names[i], int(new["msa"][0, i]), int(exp[i])) for i in bad[:5]])
        assert (new["profile"][hyb & std].argmax(-1) == exp[hyb & std]).all(), p
        # every non-hybrid column, the depth and the counters equal the branch-off features
        assert set(new) == set(old) and new["msa"].shape == old["msa"].shape, p
        for k in new:
            a, b = np.asarray(new[k]), np.asarray(old[k])
            if a.ndim >= 1 and a.shape[-1] == len(hyb) and k != "profile":
                assert np.array_equal(a[..., ~hyb], b[..., ~hyb]), (p, k)
            elif k == "profile" or k == "deletion_mean":
                assert np.array_equal(a[~hyb], b[~hyb]), (p, k)
            else:
                assert np.array_equal(a, b), (p, k)
        n_hyb += int((hyb & std).sum())
        n_other += int((~hyb).sum())
    print(f"  {len(HYBRID_PKLS)} pkls: {n_hyb} standard hybrid tokens == restype; {n_other} other tokens unchanged")


@_NEEDS_DATA
def test_chain_type_by_ribonucleotide_share():
    for p in HYBRID_PKLS:
        d = _load(p)
        aa = d["atom_array"]
        for eid, pt in d["entity_poly_type"].items():
            if pt != mf.HYBRID_POLY_TYPE:
                continue
            for aid in np.unique(aa.asym_id_int[aa.label_entity_id == eid]):
                seq = d["sequences"][eid]
                m = aa.asym_id_int == aid
                ribo = len(np.unique(aa.res_id[m & (aa.atom_name == "O2'")]))
                ctype, q = mf.hybrid_chain_query(aa, int(aid), seq)
                assert ctype == (RNA_CHAIN if 2 * ribo >= len(seq) else DNA_CHAIN), (p, eid, ribo, len(seq))
                assert len(q) == len(seq)


@_NEEDS_DATA
def test_plain_pkls_identical():
    for p in PLAIN_PKLS:
        d = _load(p)
        assert mf.HYBRID_POLY_TYPE not in d["entity_poly_type"].values(), p
        new, old = _features(d, 512), _pre_fix(d, 512)
        assert set(new) == set(old) and all(np.array_equal(np.asarray(new[k]), np.asarray(old[k])) for k in new), p


@_NEEDS_DATA
def test_protein_cap_decision_unchanged():
    """The cap keys on RNA entities; an RNA-majority hybrid typed RNA_CHAIN does not switch it on."""
    seen = []
    real = mf.FeatureAssemblyLine.__init__

    def spy(self, *a, prot_depth_cap=None, **k):
        seen.append(prot_depth_cap)
        real(self, *a, prot_depth_cap=prot_depth_cap, **k)

    mf.FeatureAssemblyLine.__init__ = spy
    try:
        for p in HYBRID_PKLS:
            d = _load(p)
            seen.clear()
            _features(d, 512)
            _pre_fix(d, 512)
            assert len(seen) == 2 and seen[0] == seen[1], (p, seen)
    finally:
        mf.FeatureAssemblyLine.__init__ = real


@_NEEDS_DATA
def test_store_read_only_for_rna_majority_hybrids():
    """MSA store on, holding each hybrid's sequence (a temp store: the query + 2 point variants): the DNA-majority hybrid
    5KIF (ATCCGGTAG, a minority of residues with O2') is DNA_CHAIN, query only, so every feature equals the store-off
    features;
    the RNA-majority hybrid 246D (7 of 8) is RNA_CHAIN and reads the store (rows beyond the query)."""
    cases = {f"{DNA340}/5kif.pkl.gz": DNA_CHAIN, f"{CORE}/246d.pkl.gz": RNA_CHAIN}
    with tempfile.TemporaryDirectory() as root:
        mapping, kinds = {}, {}
        for p, want in cases.items():
            d = _load(p)
            aa = d["atom_array"]
            hyb = [e for e, t in d["entity_poly_type"].items() if t == mf.HYBRID_POLY_TYPE]
            assert len(hyb) == 1, (p, hyb)
            seq = d["sequences"][hyb[0]]
            aid = int(aa.asym_id_int[aa.label_entity_id == hyb[0]][0])
            kinds[p] = mf.hybrid_chain_query(aa, aid, seq)[0]
            assert kinds[p] == want, (p, kinds[p])
            name = f"hyb{len(mapping)}"
            os.makedirs(os.path.join(root, name))
            flip = {"A": "G", "G": "A", "C": "U", "U": "C", "T": "C"}
            rows = [seq, flip.get(seq[0], "A") + seq[1:], seq[:-1] + flip.get(seq[-1], "A")]
            with open(os.path.join(root, name, f"{name}_all.a3m"), "w") as fh:
                fh.write("".join(f">s{i}\n{r}\n" for i, r in enumerate(rows)))
            mapping[seq] = [name]
        js = os.path.join(root, "seq_to_dir.json")
        json.dump(mapping, open(js, "w"))
        for p, want in cases.items():
            d = _load(p)
            on, off = _features(d, rna_store=(js, root)), _features(d)
            if want == DNA_CHAIN:
                assert set(on) == set(off) and all(np.array_equal(np.asarray(on[k]), np.asarray(off[k])) for k in on), p
            else:
                assert on["msa"].shape[0] > off["msa"].shape[0], (p, on["msa"].shape, off["msa"].shape)
            print(
                f"  {os.path.basename(p)[:4].upper()}: {kinds[p]}, MSA rows store on {on['msa'].shape[0]}, "
                f"off {off['msa'].shape[0]}"
            )


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]

if __name__ == "__main__":
    failed = []
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception:  # noqa: BLE001 - report every failing test
            failed.append(t.__name__)
            print(f"FAIL {t.__name__}\n{traceback.format_exc()}")
    print(f"{len(TESTS) - len(failed)}/{len(TESTS)} passed" + (f"; failed: {failed}" if failed else ""))
    sys.exit(1 if failed else 0)
