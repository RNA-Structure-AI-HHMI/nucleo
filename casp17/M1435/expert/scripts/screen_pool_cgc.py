#!/usr/bin/env python3
"""Screen the M1435 prediction pool for the two criteria of the feedback.

[Record copy: the verbatim 2026-07-29 expert quote is removed here. In summary: binding
depends on the C+.G-C triple; look for protein contacts to its base atoms.]

Ground truth for the triple (DSSR on 4PLX, verified 2026-07-29):
    C12(B)+ . G37(C) - C8(C)
    canonical Hoogsteen H-bonds  C:N3(H+)...G:N7  = 2.74 A
                                 C:N4-H ...G:O6   = 2.92 A
The feedback named residues G7 and C38 (chain C) with C12 (chain B) -- that is the register
our *delivered models* drifted to, not 4PLX's. Both registers are measured here.

Per prediction we emit:
  cgc_N3_N7, cgc_N4_O6      the two canonical H-bonds (true register)
  cgc_formed                both <= 3.30 A
  sh_N3_N7, sh_N4_O6        same for the shifted (G7-C38) register
  pmin_<res>                min protein-heavy-atom -> nucleobase-atom distance
  ncontact40/45_<res>       # protein residues within 4.0 / 4.5 A of that base
  cgc_touch40 / cgc_touch45 protein touches ANY base atom of the true triple
"""
from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gemmi
import numpy as np

BASE_ATOMS = {
    "A": "N9 C8 N7 C5 C6 N6 N1 C2 N3 C4".split(),
    "G": "N9 C8 N7 C5 C6 O6 N1 C2 N2 N3 C4".split(),
    "C": "N1 C2 O2 N3 C4 N4 C5 C6".split(),
    "U": "N1 C2 O2 N3 C4 O4 C5 C6".split(),
}
# the true C+.G-C triple, and the pair the third strand drifts onto
TRUE_TRIPLE = [("B", 12), ("C", 37), ("C", 8)]
SHIFT_PAIR = [("C", 7), ("C", 38)]
HB_CUT = 3.30  # both canonical H-bonds must be at or under this to call it formed


def load(path):
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    st.remove_waters()
    res, prot = {}, []
    for ch in st[0]:
        names = {r.name for r in ch}
        is_rna = names <= set("ACGU") and len(names) <= 4
        for r in ch:
            if is_rna:
                res[(ch.name, r.seqid.num)] = (
                    r.name,
                    {a.name: np.array([a.pos.x, a.pos.y, a.pos.z]) for a in r},
                )
            else:
                for a in r:
                    prot.append(
                        (
                            r.seqid.num,
                            np.array([a.pos.x, a.pos.y, a.pos.z]),
                            a.name[0] in "NO",
                        )
                    )
    return res, prot


def base_coords(res, key):
    if key not in res:
        return None, None
    name, atoms = res[key]
    names = BASE_ATOMS.get(name, [])
    sel = [(n, v) for n, v in atoms.items() if n in names]
    if not sel:
        return None, None
    return name, sel


def dist(a, b):
    return float(np.linalg.norm(a - b))


def hbonds(res, third, g):
    """canonical protonated-C . G Hoogsteen pair distances"""
    if third not in res or g not in res:
        return None, None
    ta, ga = res[third][1], res[g][1]
    n3n7 = dist(ta["N3"], ga["N7"]) if "N3" in ta and "N7" in ga else None
    n4o6 = dist(ta["N4"], ga["O6"]) if "N4" in ta and "O6" in ga else None
    return n3n7, n4o6


def screen(path):
    try:
        res, prot = load(path)
    except Exception as exc:  # noqa: BLE001
        return {"file": str(path), "error": type(exc).__name__}
    row = {"file": str(path)}
    n3n7, n4o6 = hbonds(res, ("B", 12), ("C", 37))
    row["cgc_N3_N7"], row["cgc_N4_O6"] = n3n7, n4o6
    row["cgc_formed"] = int(
        n3n7 is not None and n4o6 is not None and n3n7 <= HB_CUT and n4o6 <= HB_CUT
    )
    s3, s4 = hbonds(res, ("B", 12), ("C", 7))
    row["sh_N3_N7"], row["sh_N4_O6"] = s3, s4

    if prot:
        P = np.array([p[1] for p in prot])
        pres = np.array([p[0] for p in prot])
        ppolar = np.array([p[2] for p in prot])
        touch40 = touch45 = hb = 0
        for key in TRUE_TRIPLE + SHIFT_PAIR:
            tag = f"{key[0]}{key[1]}"
            name, sel = base_coords(res, key)
            if sel is None:
                continue
            B = np.array([v for _, v in sel])
            D = np.linalg.norm(P[:, None] - B[None], axis=-1)
            per_atom_min = D.min(axis=1)
            row[f"pmin_{tag}"] = float(D.min())
            n40 = len(set(pres[per_atom_min <= 4.0]))
            n45 = len(set(pres[per_atom_min <= 4.5]))
            row[f"n40_{tag}"], row[f"n45_{tag}"] = n40, n45
            # H-bond-capable: polar protein atom (N/O) to polar base atom (N/O) <= 3.5 A.
            # The biology is a CHEMICAL readout of the triple's identity, so a specific
            # polar contact is the metric that matters, not a vdW brush.
            polar_b = [i for i, (n, _) in enumerate(sel) if n[0] in "NO"]
            n_hb = 0
            if polar_b:
                pidx = np.where(ppolar)[0]
                Dp = D[np.ix_(pidx, polar_b)]
                if Dp.size:
                    row[f"hbmin_{tag}"] = float(Dp.min())
                    hits = sorted(set(pres[pidx][Dp.min(axis=1) <= 3.5]))
                    n_hb = len(hits)
                    if hits:
                        row[f"whohb_{tag}"] = ";".join(str(x) for x in hits)
            row[f"nhb_{tag}"] = n_hb
            if key in TRUE_TRIPLE:
                touch40 += n40
                touch45 += n45
                hb += n_hb
                # which protein residues touch, for the true triple only
                if n45:
                    row[f"who_{tag}"] = ";".join(
                        str(x) for x in sorted(set(pres[per_atom_min <= 4.5]))
                    )
        row["cgc_touch40"] = touch40
        row["cgc_touch45"] = touch45
        row["cgc_hbond"] = hb
    return row


FIELDS = (
    ["file", "cgc_N3_N7", "cgc_N4_O6", "cgc_formed", "sh_N3_N7", "sh_N4_O6"]
    + [
        f"{p}_{c}{n}"
        for p in ("pmin", "n40", "n45", "hbmin", "nhb")
        for c, n in TRUE_TRIPLE + SHIFT_PAIR
    ]
    + [f"who_{c}{n}" for c, n in TRUE_TRIPLE]
    + [f"whohb_{c}{n}" for c, n in TRUE_TRIPLE + SHIFT_PAIR]
    + ["cgc_touch40", "cgc_touch45", "cgc_hbond", "error"]
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="pool root (searched for *.cif)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--glob", default="**/predictions/*.cif")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()

    files = sorted(Path(a.root).glob(a.glob))
    print(f"{len(files)} predictions", file=sys.stderr)
    with ProcessPoolExecutor(a.workers) as ex, open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for i, row in enumerate(ex.map(screen, files, chunksize=8), 1):
            w.writerow(row)
            if i % 200 == 0:
                print(f"  {i}/{len(files)}", file=sys.stderr)
    print("wrote", a.out, file=sys.stderr)


if __name__ == "__main__":
    main()
