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

"""ligand_site_clash: count ligand-polymer heavy-atom overlaps at the binding site (PLAYBOOK QC-03).

Two standard checks miss a ligand jammed into its pocket: OST GetClashes skips a ligand that is not in its
compound library, and the global Phenix clashscore averages a few pocket clashes over the whole model. This
counts them directly. A clash is a (ligand atom, polymer atom) heavy-atom pair with

    overlap = r_i + r_j - d > --min-overlap (default 0.4 A),  r: C 1.70, N 1.55, O 1.52, P 1.80, S 1.80, other 1.70

except a polar pair (both atoms N or O), a possible hydrogen bond, which counts only when d < --polar-min-dist
(default 2.2 A): an N/O...N/O pair at 2.2-3.0 A is a hydrogen bond (short ones included; deposited 9HRD has 2.2-2.4 A
O2'...OP1 contacts), yet overlaps by > 0.4 A on these radii, so
without the exception legal holo structures read as clashing (e.g. the deposited GTP control 9HRD, the ANP site of
9Y4J). Pairs between a ligand residue and a polymer residue it is covalently linked to (a
struct_conn covale record, e.g. a 5'-terminal GTP whose O3' bonds residue 2's P) are not counted either: they are bonds.

Ligand = every non-polymer residue with more than one heavy atom (waters and single-atom ions excluded), or the
residue names given with --ligand. Polymer = RNA, DNA and protein residues. Validate on the deposited holo
structure first: it should read ~0.

Usage:
  python scripts/relax_qc/ligand_site_clash.py MODEL [MODEL ...] [--ligand TOY] [--out ligand_clash.tsv]

Prints one row per model: n_ligand_atoms, n_clashes, worst overlap and the worst pairs (chain:resnum:resname:atom).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "P": 1.80, "S": 1.80}
WATER = {"HOH", "WAT", "DOD", "H2O"}


def _label(chain, res, atom):
    return f"{chain.name}:{res.seqid.num}{res.seqid.icode.strip()}:{res.name}:{atom.name}"


def load_atoms(path, ligand_names=None):
    """-> (ligand, polymer, linked): lists of (label, element, xyz, residue key) over heavy atoms of the first model, and
    the (ligand residue, polymer residue) pairs joined by a covalent link record."""
    import gemmi

    st = gemmi.read_structure(str(path))
    st.setup_entities()
    names = {n.upper() for n in ligand_names} if ligand_names else None
    lig, poly = [], []
    linked = set()  # (ligand residue key, polymer residue key) joined by a covalent link record
    for con in st.connections:
        if con.type == gemmi.ConnectionType.Covale:
            a, b = con.partner1, con.partner2
            ka, kb = (a.chain_name, str(a.res_id.seqid)), (b.chain_name, str(b.res_id.seqid))
            linked |= {(ka, kb), (kb, ka)}
    for chain in st[0]:
        for res in chain:
            heavy = [a for a in res if a.element.name not in ("H", "D")]
            if res.name in WATER or not heavy:
                continue
            if names is not None:
                is_lig = res.name.upper() in names
            else:
                is_lig = res.entity_type != gemmi.EntityType.Polymer and len(heavy) > 1
            is_poly = res.entity_type == gemmi.EntityType.Polymer and not is_lig
            dest = lig if is_lig else poly if is_poly else None
            if dest is None:
                continue
            for a in heavy:
                dest.append(
                    (
                        _label(chain, res, a),
                        a.element.name.upper(),
                        (a.pos.x, a.pos.y, a.pos.z),
                        (chain.name, str(res.seqid)),
                    )
                )
    return lig, poly, linked


POLAR = {"N", "O"}


def ligand_clashes(lig, poly, min_overlap=0.4, polar_min_dist=2.2, linked=frozenset()):
    """-> list of (overlap, distance, ligand_label, polymer_label), worst first. A polar N/O pair (a possible
    hydrogen bond) counts only when closer than polar_min_dist."""
    if not lig or not poly:
        return []
    pxyz = np.array([p[2] for p in poly], float)
    prad = np.array([VDW.get(p[1], 1.70) for p in poly])
    ppolar = np.array([p[1] in POLAR for p in poly])
    pres = [p[3] for p in poly]
    out = []
    for lab, el, xyz, rk in lig:
        d = np.linalg.norm(pxyz - np.array(xyz), axis=1)
        ov = VDW.get(el, 1.70) + prad - d
        hit = ov > min_overlap
        if el in POLAR:
            hit &= ~(ppolar & (d >= polar_min_dist))
        if linked:
            hit &= np.array([(rk, q) not in linked for q in pres])
        for j in np.nonzero(hit)[0]:
            out.append((float(ov[j]), float(d[j]), lab, poly[j][0]))
    return sorted(out, reverse=True)


def check(path, ligand_names=None, min_overlap=0.4, polar_min_dist=2.2):
    """-> dict with n_ligand_atoms, n_clashes, worst_overlap, clashes (full list)."""
    lig, poly, linked = load_atoms(path, ligand_names)
    cl = ligand_clashes(lig, poly, min_overlap, polar_min_dist, linked)
    return {"n_ligand_atoms": len(lig), "n_clashes": len(cl), "worst_overlap": cl[0][0] if cl else 0.0, "clashes": cl}


def fmt_pairs(clashes, n=5):
    return "; ".join(f"{a}-{b} {ov:.2f}" for ov, _, a, b in clashes[:n]) or "-"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", help="PDB or mmCIF files (first model of each is read)")
    ap.add_argument("--ligand", nargs="*", default=None, help="ligand residue names (default: all non-polymer)")
    ap.add_argument("--min-overlap", type=float, default=0.4)
    ap.add_argument("--polar-min-dist", type=float, default=2.2, help="a polar N/O pair counts only below this (A)")
    ap.add_argument("--out", help="TSV path (default: stdout only)")
    a = ap.parse_args()

    rows = [("model", "n_ligand_atoms", "n_clashes", "worst_overlap", "worst_pairs")]
    for m in a.models:
        r = check(m, a.ligand, a.min_overlap, a.polar_min_dist)
        if r["n_ligand_atoms"] == 0:
            sys.exit(f"{m}: no ligand atoms found (pass --ligand RESNAME)")
        rows.append(
            (
                str(m),
                str(r["n_ligand_atoms"]),
                str(r["n_clashes"]),
                f"{r['worst_overlap']:.2f}",
                fmt_pairs(r["clashes"]),
            )
        )
    text = "\n".join("\t".join(r) for r in rows) + "\n"
    print(text, end="")
    if a.out:
        Path(a.out).write_text(text)


if __name__ == "__main__":
    main()
