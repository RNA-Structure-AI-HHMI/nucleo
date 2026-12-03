#!/usr/bin/env python3
"""Exact planarity audit of the C+.G-C identity element B.C12 . C.G37 - C.C8.

"Planarity" means two different things here and they fail independently, so both are measured:

  (1) INTRA-base planarity -- is each individual nucleobase itself flat (out-of-plane pucker)?
      Metric: RMSD of the base atoms from their OWN least-squares plane. OST's stereochemistry module
      tests bonds, angles and clashes, and phenix.clashscore tests only clashes, so neither of the two
      tools in the standard QC gate sees this.
      CORRECTED 2026-08-01 after independent review. This is NOT the same quantity as DSSR's
      per-nucleotide column, and the earlier claim that it was is FALSE. Synthetic test on B.C12 of the
      crystal: a 10% IN-PLANE ring inflation moves self-plane RMSD 0.0073 -> 0.0079 (blind) while
      DSSR's column moves 0.008 -> 0.129 (sees it); a 0.25 A out-of-plane push moves them together
      (0.128 vs 0.120). They agree only for pure out-of-plane deformation. So the ring-INFLATION
      failure mode this docstring used to cite as motivation is exactly what self-plane RMSD cannot
      see -- `dssr_planarity_max` is the column for that, and both are reported.

  (2) INTER-base coplanarity -- do the three bases of the triple lie in a COMMON plane, as a base
      triple must? Metric: the interplanar angle between each pair of base planes, the perpendicular
      offset of each base centroid from the others' planes, and the RMSD of all three bases' atoms
      from a single common plane.

THE PLANE IS FIT TO THE FULL BASE -- ring atoms PLUS exocyclic substituents (cytosine O2/N4,
guanine O6/N2) -- not to the ring alone. A ring-only fit is the documented proxy that once produced an
overstated planarity claim which the exact full-base metric then reversed.

RETRACTED 2026-08-01 after an independent k-sweep control. This file previously claimed that
C12's intra-base distortion is "the amber14 fingerprint" of a missing protonated-cytosine term. That
is FALSE and the control refutes it: with the SAME force field and k_pair = 0, C12's self-plane RMSD
is 0.0143 A at percentile 47 of its own model -- indistinguishable from the median -- and rises
MONOTONICALLY with our own restraint (k=2000 -> 0.0338, k=5000 -> 0.0438, k=20000 shipped -> 0.0446),
while every other base is flat across the sweep. The restraint acts on exactly the atoms that move
(C12's worst atom is N4 in 46/58 models, the restrained one). The distortion is caused by OUR
RESTRAINT, not by the force field.
The "69% worst of three" figure was arithmetically right but selectively framed: it compares C12 with
the more favourable of the two ordinary bases. In the five models that actually SHIP, the worst base
of the triple is the ordinary guanine G37 in 4 of 5 (0.0374-0.0624 A), whose worst atom is N2 -- its
Watson-Crick amine, geometry with no connection to protonation. Guanine is also the least planar base
TYPE in every relaxed arm.
The force field IS why a restraint is wanted (at k=0 the pair opens to 4.27/4.67 A), but that is a
different claim from the one retracted here.

Every number is compared against the same quantity measured on 4PLX, and against the nine U.A-U
triples of the SAME model. The U.A-U triples are the internal control: an unrestrained amber14 relax
TIGHTENS them while damaging the protonated C+.G-C, so a defect that shows up in both is the
minimiser being sloppy, whereas a defect only in the C+.G-C is the protonation problem.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DSSR = "x3dna-dssr"

# FULL base = ring + exocyclic substituents. Deliberately not ring-only.
FULL_BASE = {
    "C": ["N1", "C2", "O2", "N3", "C4", "N4", "C5", "C6"],
    "U": ["N1", "C2", "O2", "N3", "C4", "O4", "C5", "C6"],
    "G": ["N9", "C8", "N7", "C5", "C6", "O6", "N1", "C2", "N2", "N3", "C4"],
    "A": ["N9", "C8", "N7", "C5", "C6", "N6", "N1", "C2", "N3", "C4"],
}
# DSSR's own multiplet `planarity=` is a common least-squares plane through ring + exocyclic + C1'
# with an N-1 denominator. Independently reproduced to 3 decimal places on all 10 multiplets of 4PLX,
# and it is the same atom set as the CCP4 `plan-1` restraint -- two authorities agreeing. FULL (no C1')
# lands within 4.8% of it; ring-only is 25% LOW. The common-plane column below uses DSSR's exact
# convention so the number is directly comparable to DSSR's.
DSSR_PLANE = {k: v + ["C1'"] for k, v in FULL_BASE.items()}
RING_ONLY = {  # kept only to demonstrate the proxy/exact gap, never used for a verdict
    "C": ["N1", "C2", "N3", "C4", "C5", "C6"],
    "U": ["N1", "C2", "N3", "C4", "C5", "C6"],
    "G": ["N9", "C8", "N7", "C5", "C6", "N1", "C2", "N3", "C4"],
    "A": ["N9", "C8", "N7", "C5", "C6", "N1", "C2", "N3", "C4"],
}

CGC = [("B", 12), ("C", 37), ("C", 8)]
UAU = [(("B", 7), ("C", 32), ("C", 13)), (("B", 8), ("C", 33), ("C", 12)),
       (("B", 9), ("C", 34), ("C", 11)), (("B", 10), ("C", 35), ("C", 10)),
       (("B", 11), ("C", 36), ("C", 9)), (("B", 13), ("C", 39), ("C", 6)),
       (("B", 14), ("C", 40), ("C", 5)), (("B", 15), ("C", 41), ("C", 4)),
       (("B", 16), ("C", 42), ("C", 3))]


def load(p: Path):
    st = gemmi.read_structure(str(p))
    st.setup_entities()
    st.remove_hydrogens()
    out = {}
    for ch in st[0]:
        for r in ch:
            nm = r.name.strip()
            # match the FULL residue name, not its last letter: `nm[-1] in FULL_BASE` admits
            # ALA->A, LEU->U, ARG->G, GLU->U as nucleotides. Harmless here (the triple is on chains
            # B/C) but wrong on any target where a protein chain is in scope.
            if nm in FULL_BASE:
                out[(ch.name, r.seqid.num)] = (
                    nm[-1], {a.name: np.array([a.pos.x, a.pos.y, a.pos.z]) for a in r})
    return out


def base_atoms(res, table=FULL_BASE):
    nm, at = res
    pts = [at[a] for a in table[nm] if a in at]
    return np.array(pts) if pts else None


def plane(pts):
    """Least-squares plane: returns (centroid, unit normal, rmsd of points from the plane)."""
    c = pts.mean(0)
    u, s, vt = np.linalg.svd(pts - c)
    n = vt[2]
    d = (pts - c) @ n
    return c, n, float(np.sqrt((d ** 2).mean()))


def angle(n1, n2):
    a = np.degrees(np.arccos(np.clip(abs(np.dot(n1, n2)), -1, 1)))
    return float(a)


def dssr_nt_planarity(p: Path) -> dict:
    """DSSR's own per-nucleotide base-planarity RMSD (its authority, parsed from the nt list)."""
    tmp = Path(tempfile.mkdtemp(prefix="dssrpl_"))
    try:
        r = subprocess.run([DSSR, f"--input={p.resolve()}"], cwd=tmp,
                           capture_output=True, text=True, timeout=300)
        if not r.stdout.strip():
            raise RuntimeError(f"DSSR produced no output for {p}")
        out = {}
        # lines look like:  12  C . B.C12 0.008  anti,~C3'-endo,...
        # chain id may be numeric (CASP R-targets use 0/1/2), so \w not [A-Z]
        pat = re.compile(r"^\s*\d+\s+\S+\s+\S+\s+(\w+)\.([ACGU])(-?\d+)\s+([\d.]+)\s")
        for line in r.stdout.splitlines():
            m = pat.match(line)
            if m:
                out[(m.group(1), int(m.group(3)))] = float(m.group(4))
        if not out:
            raise RuntimeError(f"could not parse any nt-planarity value from DSSR for {p}")
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def triple_metrics(res, ids, dssr_pl):
    """All planarity quantities for one base triple."""
    got = [res.get(i) for i in ids]
    if any(g is None for g in got):
        return None
    A = [base_atoms(g) for g in got]
    if any(x is None or len(x) < 6 for x in A):
        return None
    pl = [plane(x) for x in A]
    ring = [plane(base_atoms(g, RING_ONLY)) for g in got]
    # single common plane through all three bases, in DSSR's exact convention
    allpts = np.vstack(A)
    _, _, common_rmsd = plane(allpts)
    Ad = [base_atoms(g, DSSR_PLANE) for g in got]
    pts_d = np.vstack(Ad)
    cd = pts_d.mean(0)
    _, _, vtd = np.linalg.svd(pts_d - cd)
    dd_ = (pts_d - cd) @ vtd[2]
    common_rmsd_dssr = float(np.sqrt((dd_ ** 2).sum() / (len(dd_) - 1)))
    third, wc1, wc2 = 0, 1, 2   # ids order: third strand, its Hoogsteen partner, the WC partner
    return {
        # (1) intra-base planarity
        "selfplane_rmsd_third": round(pl[third][2], 4),
        "selfplane_rmsd_hoog": round(pl[wc1][2], 4),
        "selfplane_rmsd_wc": round(pl[wc2][2], 4),
        "selfplane_rmsd_max": round(max(p[2] for p in pl), 4),
        "ringonly_rmsd_max": round(max(p[2] for p in ring), 4),
        "dssr_planarity_max": round(max(dssr_pl.get(i, float("nan")) for i in ids), 4),
        # (2) inter-base coplanarity
        "ang_third_hoog": round(angle(pl[third][1], pl[wc1][1]), 2),
        "ang_wc_pair": round(angle(pl[wc1][1], pl[wc2][1]), 2),
        "ang_third_wc": round(angle(pl[third][1], pl[wc2][1]), 2),
        "ang_max": round(max(angle(pl[third][1], pl[wc1][1]),
                             angle(pl[wc1][1], pl[wc2][1]),
                             angle(pl[third][1], pl[wc2][1])), 2),
        "offset_third_from_hoog": round(float(abs(np.dot(pl[third][0] - pl[wc1][0], pl[wc1][1]))), 2),
        "common_plane_rmsd": round(common_rmsd, 3),
        "common_plane_dssr": round(common_rmsd_dssr, 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--labels", nargs="*", default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "analysis" / "triple_planarity.tsv")
    a = ap.parse_args()

    labels = a.labels if a.labels and len(a.labels) == len(a.files) else a.files
    rows = []
    for lab, f in zip(labels, a.files):
        p = Path(f)
        res = load(p)
        dpl = dssr_nt_planarity(p)
        m = triple_metrics(res, CGC, dpl)
        if m is None:
            print(f"  {lab}: C+.G-C residues missing — SKIPPED")
            continue
        # internal control: the nine U.A-U triples of the same model
        ctrl = [triple_metrics(res, list(t), dpl) for t in UAU]
        ctrl = [c for c in ctrl if c]
        m["uau_ang_max_median"] = round(float(np.median([c["ang_max"] for c in ctrl])), 2) if ctrl else None
        m["uau_selfplane_max_median"] = round(float(np.median([c["selfplane_rmsd_max"] for c in ctrl])), 4) if ctrl else None
        m["uau_common_rmsd_median"] = round(float(np.median([c["common_plane_rmsd"] for c in ctrl])), 3) if ctrl else None
        rows.append({"model": lab, **m})
    df = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, sep="\t", index=False)
    pd.set_option("display.width", 250)
    print(df.to_string(index=False))
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
