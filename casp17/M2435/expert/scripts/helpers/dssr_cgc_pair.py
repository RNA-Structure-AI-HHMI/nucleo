#!/usr/bin/env python3
"""Authoritative C+*G-C pairing test: DSSR's own base-pair annotation.

Round 2 gated on the two canonical Hoogsteen H-bond DISTANCES. The expert caught that
this is a proxy, not the criterion: two bases can sit at H-bond distance and still not be
a base pair, because a pair also requires them to be COPLANAR -- in the same layer of the
helix, not one step apart. Measured on the round-2 bundle, C12's base centroid sits

    4PLX crystal   1.13 A from its own pair's plane (C8-G37), 1.81 A from the doublet
    shipped 1,2,3,5   1.26-2.38 A from C8-G37 but 0.04-1.45 A from the G7-C38 DOUBLET

i.e. in 4 of 5 delivered models C12 is coplanar with the wrong layer, exactly as the
expert described. DSSR sees the same thing and refuses to classify the pair.

THE TEST (what DSSR prints in its base-pair list for B.C.12):
    PASS  a `C+G` pair to C.G.37 classified `~Hoogsteen`, AND no competing pair to C.C.38
    FAIL  `C+G --` (unclassified -> the geometry is not a Hoogsteen pair)
    FAIL  any `C+C` pair to C.C.38 (C12 has drifted into the doublet's layer)

Reference behaviour, verified: 4PLX gives exactly one line, `C+G ~Hoogsteen`. Of the round-2
shipped models only rank_04 matches; 01/02/05 are bifurcated and 03 pairs C38 only.
"""
from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

DSSR = "x3dna-dssr"
FULL = {"A": "N9 C8 N7 C5 C6 N1 C2 N3 C4 N6".split(),
        "G": "N9 C8 N7 C5 C6 N1 C2 N3 C4 O6 N2".split(),
        "C": "N1 C2 N3 C4 C5 C6 N4 O2".split(),
        "U": "N1 C2 N3 C4 C5 C6 O4 O2".split()}


RNA_SET = {"A", "C", "G", "U"}


def rna_only(src: str, dst: str):
    """Write the RNA chains alone as PDB for DSSR.

    🚨 Read with gemmi, not by fixed-column slicing: the pool is .cif, where `line[21]`
    is not the chain ID. A PDB-shaped parser applied to CIF silently yields an empty
    file, DSSR then reports no base pairs, and the whole screen comes back as a
    confident row of zeros. That happened on the first run of this script.
    """
    import gemmi
    st = gemmi.read_structure(str(src))
    st.setup_entities()
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    st.remove_waters()
    out = gemmi.Structure()
    out.spacegroup_hm = "P 1"
    m = gemmi.Model("1")
    for ch in st[0]:
        names = {r.name for r in ch}
        if names and names <= RNA_SET and len(names) <= 4:
            c = gemmi.Chain(ch.name)
            for r in ch:
                c.add_residue(r)
            m.add_chain(c)
    out.add_model(m)
    out.setup_entities()
    out.write_pdb(dst)
    return sum(len(c) for c in m)


def bases(src):
    """{(chain, resnum): {'name','atoms'}} for the RNA, via gemmi (format-agnostic)."""
    import gemmi
    st = gemmi.read_structure(str(src))
    st.setup_entities()
    st.remove_hydrogens()
    res = {}
    for ch in st[0]:
        names = {r.name for r in ch}
        if not (names and names <= RNA_SET and len(names) <= 4):
            continue
        for r in ch:
            res[(ch.name, r.seqid.num)] = {
                "name": r.name,
                "atoms": {a.name: np.array([a.pos.x, a.pos.y, a.pos.z]) for a in r}}
    return res


def coplanar_offset(res, base_key, pair_keys):
    """Perpendicular distance from a base's centroid to a pair's least-squares plane."""
    def sel(k):
        r = res[k]
        return np.array([v for n, v in r["atoms"].items() if n in FULL[r["name"]]])
    try:
        P = np.vstack([sel(k) for k in pair_keys])
    except KeyError:
        return None
    c = P.mean(0)
    n = np.linalg.svd(P - c)[2][2]
    return abs(float(np.dot(sel(base_key).mean(0) - c, n)))


def evaluate(pdb: str) -> dict:
    out = {"file": pdb}
    with tempfile.TemporaryDirectory() as td:
        rna = f"{td}/rna.pdb"
        if rna_only(pdb, rna) == 0:
            return {**out, "error": "no RNA chains parsed"}
        r = subprocess.run([DSSR, f"-i={rna}", f"-o={td}/o.out", "--idstr=long"],
                           capture_output=True, text=True, cwd=td)
        try:
            txt = open(f"{td}/o.out").read()
        except FileNotFoundError:
            return {**out, "error": "dssr failed"}
    block = re.search(r"List of \d+ base pairs\n(.*?)\n\n", txt, re.S)
    lines = [l for l in (block.group(1).splitlines() if block else []) if "B.C.12" in l]
    hoog = any(re.search(r"C\.G\.37\..*C\+G\s+~Hoogsteen", l) for l in lines)
    to_g37 = any("C.G.37." in l for l in lines)
    to_c38 = any("C.C.38." in l for l in lines)
    out["dssr_hoogsteen"] = int(hoog)
    out["dssr_pairs_G37"] = int(to_g37)
    out["dssr_pairs_C38"] = int(to_c38)
    # a legitimate pair: DSSR calls the Hoogsteen AND C12 is not also pairing the doublet
    out["cgc_pair_ok"] = int(hoog and not to_c38)
    res = bases(pdb)
    off_own = coplanar_offset(res, ("B", 12), [("C", 8), ("C", 37)])
    off_dbl = coplanar_offset(res, ("B", 12), [("C", 7), ("C", 38)])
    out["coplanar_own"] = None if off_own is None else round(off_own, 2)
    out["coplanar_doublet"] = None if off_dbl is None else round(off_dbl, 2)
    out["in_right_layer"] = int(off_own is not None and off_dbl is not None
                                and off_own < off_dbl)
    return out


FIELDS = ["file", "dssr_hoogsteen", "dssr_pairs_G37", "dssr_pairs_C38", "cgc_pair_ok",
          "coplanar_own", "coplanar_doublet", "in_right_layer", "error"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="*", help="explicit PDB/CIF list")
    ap.add_argument("--root", help="pool root, searched with --glob")
    ap.add_argument("--glob", default="**/predictions/*.cif")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    files = list(a.files or [])
    if a.root:
        files += [str(p) for p in sorted(Path(a.root).glob(a.glob))]
    print(f"{len(files)} structures", file=sys.stderr)
    with ProcessPoolExecutor(a.workers) as ex, open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for i, row in enumerate(ex.map(evaluate, files, chunksize=4), 1):
            w.writerow(row)
            if i % 250 == 0:
                print(f"  {i}/{len(files)}", file=sys.stderr)
    print("wrote", a.out, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
