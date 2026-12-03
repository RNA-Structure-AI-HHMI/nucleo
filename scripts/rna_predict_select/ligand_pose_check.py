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

"""ligand_pose_check: ligand pose against a reference after superposing the pocket.

A contact, H-bond or stack count can fire in the wrong pocket. When a reference pose exists (a homolog
structure, a template), superpose the conserved pocket by C1' and measure, without a further fit, the RMSD of
the ligand atoms to the reference ligand, overall and per moiety. That says which part of the ligand tracks
the reference and which diverges.

Correspondence: each model chain is aligned to its reference chain by sequence (global alignment, chain map
--chain-map, default identical chain ids or the single nucleotide chain of each), so the reference may be a
homolog with other numbering. The pocket is --pocket (model numbering) or, by default, every reference
nucleotide with a heavy atom within --pocket-radius (8 A) of the reference ligand, mapped to the model.
pocket_identity is the fraction of mapped pocket positions with the same base (check it, SCO-10). Ligand atoms
are matched by name; --moieties is a JSON object {"name": [atom names]}.

Per model: n_pocket, pocket_identity, pocket_rmsd (C1' fit residual, A), n_lig_atoms, lig_rmsd, rmsd_<moiety>.

Usage:
  python ligand_pose_check.py model.pdb --reference ref.cif --ligand NAD [--moieties moieties.json]
  python ligand_pose_check.py --pool pool.tsv --reference ref.cif --ligand B:1 --ref-ligand C:101 \
      --pocket A:5-7,A:20-22 --out pose.tsv
"""

from __future__ import annotations
import argparse, json, os, sys

import numpy as np
from Bio.Align import PairwiseAligner

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "gates"))
import _structure as S


def _aligner():
    a = PairwiseAligner()
    a.mode = "global"
    a.match_score, a.mismatch_score = 2, -1.5
    a.open_gap_score, a.extend_gap_score = -8, -0.4
    return a


def residue_map(model, ref, chain_map):
    """{model residue: reference residue} over aligned nucleotide positions of every mapped chain pair."""
    out = {}
    for mc, rc in chain_map:
        M, R = S.chain_residues(model, mc), S.chain_residues(ref, rc)
        if not M or not R:
            raise ValueError(f"chain map {mc}={rc}: no nucleotides on one side")
        sm, sr = "".join(S.one_letter(r) for r in M), "".join(S.one_letter(r) for r in R)
        aln = _aligner().align(sm, sr)[0]
        for (m0, m1), (r0, r1) in zip(*aln.aligned):
            for k in range(m1 - m0):
                out[M[m0 + k]] = R[r0 + k]
    return out


def _chain_map(model, ref, spec):
    if spec:
        return [tuple(p.split("=")) for p in spec.split(",")]
    mc, rc = S.chain_ids(model, ("nuc",)), S.chain_ids(ref, ("nuc",))
    common = [c for c in mc if c in rc]
    if common:
        return [(c, c) for c in common]
    if len(mc) == 1 and len(rc) == 1:
        return [(mc[0], rc[0])]
    raise ValueError(f"cannot map model chains {mc} to reference chains {rc}: give --chain-map")


def measure(path, reference="", ligand="", ref_ligand="", pocket=None, radius=8.0, chain_map=None, moieties=None):
    """Ligand and pocket RMSD in A against `reference` after superposition on the pocket C1' atoms (given, or
    the reference residues within `radius` A of the ligand), and per named moiety when given.
    """
    model, ref = S.read(path), S.read(reference)
    ml, rl = S.pick_one(model, ligand), S.pick_one(ref, ref_ligand or ligand)
    fwd = residue_map(model, ref, _chain_map(model, ref, chain_map))
    if pocket:
        pk = [(m, fwd.get(m)) for m in S.select(model, pocket, ("nuc",))]
        if any(r is None for _, r in pk):
            raise ValueError(f"pocket residues without a reference match: {[m.label() for m, r in pk if r is None]}")
    else:
        L = S.coords([rl])
        inv = {r: m for m, r in fwd.items()}
        near = [r for r in ref if r.kind == "nuc" and S.min_dist(S.coords([r]), L)[0] <= radius]
        pk = [(inv[r], r) for r in near if r in inv]
    pk = [(m, r) for m, r in pk if "C1'" in m.atoms and "C1'" in r.atoms]
    if len(pk) < 3:
        raise ValueError(f"only {len(pk)} pocket residues with C1' on both sides")
    P = np.array([m.atoms["C1'"] for m, _ in pk])
    Q = np.array([r.atoms["C1'"] for _, r in pk])
    R, t, prms = S.kabsch(P, Q)
    common = [a for a in ml.atoms if a in rl.atoms]
    if not common:
        raise ValueError(f"no ligand atom names shared by {ml.label()} and {rl.label()}")

    def rmsd(names):
        d = [np.linalg.norm(ml.atoms[a] @ R.T + t - rl.atoms[a]) for a in names if a in ml.atoms and a in rl.atoms]
        return float(np.sqrt(np.mean(np.square(d)))) if d else None

    out = {
        "n_pocket": len(pk),
        "pocket_identity": float(np.mean([S.one_letter(m) == S.one_letter(r) for m, r in pk])),
        "pocket_rmsd": prms,
        "n_lig_atoms": len(common),
        "lig_rmsd": rmsd(common),
    }
    for name, atoms in (moieties or {}).items():
        out[f"rmsd_{name}"] = rmsd(atoms)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    S.add_io_args(ap)
    ap.add_argument("--reference", required=True, help="reference structure with the ligand pose")
    ap.add_argument("--ligand", required=True, help="model ligand: CHAIN:NUM or a residue name that occurs once")
    ap.add_argument("--ref-ligand", help="reference ligand, same forms (default: --ligand)")
    ap.add_argument("--pocket", help="pocket selection in model numbering (default: from the reference)")
    ap.add_argument("--pocket-radius", type=float, default=8.0)
    ap.add_argument("--chain-map", help="MODEL=REF chain pairs, comma-separated")
    ap.add_argument("--moieties", help="JSON file {name: [ligand atom names]}")
    a = ap.parse_args()
    moieties = json.load(open(a.moieties)) if a.moieties else None
    rows = S.run_all(
        measure,
        S.inputs(a),
        a.workers,
        reference=a.reference,
        ligand=a.ligand,
        ref_ligand=a.ref_ligand,
        pocket=a.pocket,
        radius=a.pocket_radius,
        chain_map=a.chain_map,
        moieties=moieties,
    )
    S.write_tsv(rows, a.out)


if __name__ == "__main__":
    main()
