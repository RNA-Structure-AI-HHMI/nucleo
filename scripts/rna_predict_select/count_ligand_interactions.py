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

"""count_ligand_interactions: stacking and pairing counts of a bound ligand ring over experimental analogs.

Thresholds for a count clause ("how many bases stack on the ligand") come from the same metric measured on
RNA-bound analogs, not from a guess. For every copy of the --ligand residue names in each structure, the
ligand ring (--ring-atoms; centroid c, normal n from an SVD plane fit) is compared with every RNA base ring:

  stack  ring normals within 35 deg, |offset along n| 2.8-5.0 A, lateral offset < 5.0 A
  pair   base centroid within 2.5 A of the ligand plane, and a ligand edge atom (--edge-atoms) within 3.4 A
         of a base-edge N/O

RNA bases are the A/C/G/U nucleotides and their modified forms (DNA residue names excluded); a ring plane
needs at least 5 of its ring atoms. The default ligand edge set is every ligand N and O, which for a
nucleotide includes the ribose and phosphate oxygens: give the base edge (purine: N1,N2,N3,N6,N7,O6) to
count base pairs only.

Rows: one per ligand copy, with status ok (>= 1 stack or pair: RNA-recognised), not_recognised, or
skipped_protein_dna (--rna-only and the structure has an amino-acid or DNA residue). A summary of median and IQR
per ligand over the ok rows goes to stderr.

Structures are files, or PDB ids (--ids 1ABC,2XYZ or --ids-file) read from $NUCLEO_PDB_MMCIF_DIR/<ID>.cif.

Usage:
  python count_ligand_interactions.py --ids 1ABC,2XYZ --ligand GTP,GDP \
      --ring-atoms N9,C8,N7,C5,C6,N1,C2,N3,C4,C7 --edge-atoms N1,N2,N3,N6,N7,O6 --rna-only --out analogs.tsv
  python count_ligand_interactions.py groundtruth.cif --ligand TOY --ring-atoms C11,C21,C31,C41,C51,O51
"""

from __future__ import annotations
import argparse, os, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "gates"))
import _structure as S

RNA_EDGE = {
    "A": {"N1", "N3", "N6", "N7"},
    "G": {"N1", "N2", "N3", "O6", "N7"},
    "C": {"N3", "N4", "O2"},
    "U": {"N3", "O2", "O4"},
}
HB = 3.4
MIN_RING = 5
AA3 = {
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
    "MSE",
    "SEC",
    "PYL",
}
DNA_RES = {"DA", "DC", "DG", "DT", "DU", "DI"}


def count(path, ligands=(), ring_atoms=(), edge_atoms=None, rna_only=False):
    """One row per ligand copy with its stacking and pairing contact counts to RNA bases; a single status row when
    the structure holds no ligand or is skipped for protein / DNA.
    """
    res = S.read(path)
    if rna_only and any(r.kind == "protein" or r.name in AA3 or r.name in DNA_RES for r in res):
        return [{"ligand": "-", "copy": "-", "status": "skipped_protein_dna"}]
    rna = []
    for r in res:
        parent = S.one_letter(r)
        if r.kind == "nuc" and r.name not in DNA_RES and parent in RNA_EDGE:
            ring = S.base_ring(r)
            if sum(a in r.atoms for a in ring) < MIN_RING:
                continue
            c, n = S.ring_plane(r.atoms, ring)
            if c is not None:
                edge = [x for a, x in r.atoms.items() if a in RNA_EDGE[parent]]
                rna.append((c, n, np.array(edge).reshape(-1, 3)))
    need = max(MIN_RING, (len(ring_atoms) + 1) // 2)
    rows = []
    for lig in res:
        if lig.name not in ligands or lig.kind != "ligand":
            continue
        if sum(a in lig.atoms for a in ring_atoms) < need:
            rows.append({"ligand": lig.name, "copy": lig.label(), "status": "ring_incomplete"})
            continue
        lc, ln = S.ring_plane(lig.atoms, ring_atoms)
        le = np.array(
            [x for a, x in lig.atoms.items() if (a in edge_atoms if edge_atoms else lig.elems[a] in ("N", "O"))]
        ).reshape(-1, 3)
        n_stack = n_pair = 0
        for rc, rn, redge in rna:
            v = rc - lc
            z = float(np.dot(v, ln))
            lat = float(np.linalg.norm(v - z * ln))
            ang = float(np.degrees(np.arccos(min(1.0, abs(float(np.dot(ln, rn)))))))
            if 2.8 <= abs(z) <= 5.0 and lat < 5.0 and ang < 35:
                n_stack += 1
            elif abs(z) < 2.5 and len(le) and len(redge) and S.min_dist(le, redge)[0] < HB:
                n_pair += 1
        rows.append(
            {
                "ligand": lig.name,
                "copy": lig.label(),
                "status": "ok" if n_stack + n_pair else "not_recognised",
                "n_stack": n_stack,
                "n_pair": n_pair,
                "n_total": n_stack + n_pair,
            }
        )
    return rows or [{"ligand": "-", "copy": "-", "status": "no_ligand"}]


def resolve_ids(ids):
    """(PDB id, mmCIF path) for each id, from $NUCLEO_PDB_MMCIF_DIR."""
    root = os.environ.get("NUCLEO_PDB_MMCIF_DIR")
    if not root:
        sys.exit("ERROR: NUCLEO_PDB_MMCIF_DIR is not set (site config); give structure files instead")
    out = []
    for i in ids:
        p = Path(root) / f"{i.upper()}.cif"
        if not p.exists():
            sys.exit(f"ERROR: {p} not found")
        out.append((i.upper(), str(p)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("structures", nargs="*", help="PDB or mmCIF files")
    ap.add_argument("--ids", default="", help="comma-separated PDB ids")
    ap.add_argument("--ids-file", help="file with one PDB id per line")
    ap.add_argument("--ligand", required=True, help="comma-separated ligand residue names")
    ap.add_argument(
        "--ring-atoms", required=True, help="comma-separated ligand ring atoms (purine: N9,C8,N7,C5,C6,N1,C2,N3,C4,C7)"
    )
    ap.add_argument(
        "--edge-atoms",
        help="comma-separated ligand H-bond atoms (default: every ligand N and O; purine base edge: N1,N2,N3,N6,N7,O6)",
    )
    ap.add_argument("--rna-only", action="store_true", help="skip structures with an amino-acid or DNA residue")
    ap.add_argument("--out", default="-")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    ids = [x.strip() for x in a.ids.split(",") if x.strip()]
    if a.ids_file:
        ids += [ln.strip() for ln in open(a.ids_file) if ln.strip()]
    items = (resolve_ids(ids) if ids else []) + [(Path(p).stem, p) for p in a.structures]
    if not items:
        sys.exit("ERROR: no structures (give files, --ids or --ids-file)")
    rows = S.run_all(
        count,
        items,
        a.workers,
        ligands=set(a.ligand.split(",")),
        ring_atoms=tuple(a.ring_atoms.split(",")),
        edge_atoms=set(a.edge_atoms.split(",")) if a.edge_atoms else None,
        rna_only=a.rna_only,
    )
    S.write_tsv(rows, a.out)
    status = {}
    for r in rows:
        status[r["status"]] = status.get(r["status"], 0) + 1
    print(f"{len(items)} structures, ligand copies by status: {status}", file=sys.stderr)
    for lig in sorted({r["ligand"] for r in rows if r["status"] == "ok"}):
        ok = [r for r in rows if r["status"] == "ok" and r["ligand"] == lig]
        for col in ("n_stack", "n_pair", "n_total"):
            v = np.array([r[col] for r in ok])
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            print(f"  {lig} {col}: median {med:g}  IQR {q1:g}-{q3:g}  (n={len(v)})", file=sys.stderr)


if __name__ == "__main__":
    main()
