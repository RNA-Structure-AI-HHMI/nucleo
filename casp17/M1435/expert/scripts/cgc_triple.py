#!/usr/bin/env python3
"""Exact geometry of the C+*G-C Hoogsteen triple in M1435 models, and protein
contacts to it.

Ground truth (DSSR on 4PLX): the protonated third-strand C is B/C12; it makes a
cis-WC/Hoogsteen pair with G37 of chain C, which is WC-paired to C8.
    C12(B)+ . G37(C) - C8(C)
The adjacent G7(C)-C38(C) pair is the "helical reset" doublet that carries NO
third base.

Canonical C+*G Hoogsteen H-bonds:  C:N3(H+)...G:N7   and   C:N4-H...G:O6
(on 4PLX these measure 2.74 and 2.92 A; the transposed pairing N3...O6 / N4...N7
gives 4.01 / 3.72 A on the same structure and is NOT the Hoogsteen geometry.)
"""
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np

BASE_ATOMS = {  # nucleobase heavy atoms (ring + exocyclic), no sugar/phosphate
    "A": "N9 C8 N7 C5 C6 N6 N1 C2 N3 C4".split(),
    "G": "N9 C8 N7 C5 C6 O6 N1 C2 N2 N3 C4".split(),
    "C": "N1 C2 O2 N3 C4 N4 C5 C6".split(),
    "U": "N1 C2 O2 N3 C4 O4 C5 C6".split(),
}

def read_pdb(path):
    """-> {(chain, resnum): {'name':str, 'atoms':{atomname: xyz}}}, ordered."""
    res = {}
    for l in open(path):
        if not l.startswith("ATOM"):
            continue
        if l[76:78].strip() == "H" or l[12:16].strip().startswith("H"):
            continue
        key = (l[21], int(l[22:26]))
        r = res.setdefault(key, {"name": l[17:20].strip(), "atoms": {}})
        r["atoms"][l[12:16].strip()] = np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])
    return res

def d(a, b):
    return float(np.linalg.norm(a - b))

def hoogsteen_cgc(res, third=("B", 12), g=("C", 37), c=("C", 8)):
    """Return the two canonical C+*G Hoogsteen H-bond distances (and the WC pair check)."""
    out = {}
    T, G, C = res.get(third), res.get(g), res.get(c)
    if not (T and G and C):
        return None
    ta, ga, ca = T["atoms"], G["atoms"], C["atoms"]
    out["third_res"] = T["name"]; out["g_res"] = G["name"]; out["c_res"] = C["name"]
    out["N3_N7"] = d(ta["N3"], ga["N7"]) if "N3" in ta and "N7" in ga else None
    out["N4_O6"] = d(ta["N4"], ga["O6"]) if "N4" in ta and "O6" in ga else None
    # the underlying WC pair G:N1..C:N3 , G:O6..C:N4 , G:N2..C:O2
    out["wc_N1_N3"] = d(ga["N1"], ca["N3"]) if "N1" in ga and "N3" in ca else None
    out["wc_O6_N4"] = d(ga["O6"], ca["N4"]) if "O6" in ga and "N4" in ca else None
    return out

def min_base_dist(res, a, b):
    """min heavy-atom distance between the NUCLEOBASES of two residues."""
    A, B = res.get(a), res.get(b)
    if not (A and B):
        return None
    aa = [v for k, v in A["atoms"].items() if k in BASE_ATOMS.get(A["name"], [])]
    bb = [v for k, v in B["atoms"].items() if k in BASE_ATOMS.get(B["name"], [])]
    if not aa or not bb:
        return None
    return float(np.min(np.linalg.norm(np.array(aa)[:, None] - np.array(bb)[None], axis=-1)))

def protein_base_contacts(res, site, prot_chain="A", cutoffs=(4.0, 4.5)):
    """Protein heavy atoms within cutoff of any NUCLEOBASE atom of the site residues."""
    prot = [(k, n, v) for k, r in res.items() if k[0] == prot_chain
            for n, v in r["atoms"].items()]
    if not prot:
        return None
    P = np.array([p[2] for p in prot])
    result = {}
    for key in site:
        r = res.get(key)
        if not r:
            continue
        names = BASE_ATOMS.get(r["name"], [])
        B = np.array([v for n, v in r["atoms"].items() if n in names])
        bn = [n for n in r["atoms"] if n in names]
        if len(B) == 0:
            continue
        D = np.linalg.norm(P[:, None] - B[None], axis=-1)
        imin = np.unravel_index(np.argmin(D), D.shape)
        entry = {
            "res": r["name"], "min_dist": float(D.min()),
            "closest_prot": f"{prot[imin[0]][0][1]}:{prot[imin[0]][1]}",
            "closest_base_atom": bn[imin[1]],
        }
        for c in cutoffs:
            pr = sorted({prot[i][0][1] for i in np.where(D.min(axis=1) <= c)[0]})
            entry[f"n_prot_res_{c}"] = len(pr)
            entry[f"prot_res_{c}"] = pr
        result[f"{key[0]}{key[1]}"] = entry
    return result

TEMPLATE_SITE = [("B", 12), ("C", 37), ("C", 8)]   # true C+*G-C (4PLX / DSSR)
# The adjacent C-G doublet. Not a second "register": when the triple breaks, C12 turns
# so it presents O2 instead of N3(H+) and DSSR annotates a spurious pyrimidine-pyrimidine
# C12.C38 pair, reporting the multiplet as B.C12/C.G7/C.C38. Measured here to show that.
DOUBLET_SITE = [("B", 12), ("C", 7), ("C", 38)]

if __name__ == "__main__":
    for path in sys.argv[1:]:
        res = read_pdb(path)
        print("=" * 78)
        print(Path(path).name)
        for label, (t, g, c) in [("TRIPLE   C12+.G37-C8 ", (("B", 12), ("C", 37), ("C", 8))),
                                  ("DOUBLET  C12 .G7 -C38", (("B", 12), ("C", 7), ("C", 38)))]:
            h = hoogsteen_cgc(res, t, g, c)
            if h:
                f = lambda x: "  n/a" if x is None else f"{x:5.2f}"
                print(f"  {label}  Hoogsteen N3..N7={f(h['N3_N7'])}  N4..O6={f(h['N4_O6'])}"
                      f"   | WC N1..N3={f(h['wc_N1_N3'])} O6..N4={f(h['wc_O6_N4'])}")
        print(f"  base-base min dist: C12..G37 = {min_base_dist(res,('B',12),('C',37)):5.2f}   "
              f"C12..C38 = {min_base_dist(res,('B',12),('C',38)):5.2f}   "
              f"C12..G7 = {min_base_dist(res,('B',12),('C',7)):5.2f}")
        pc = protein_base_contacts(res, sorted(set(TEMPLATE_SITE + DOUBLET_SITE)))
        if pc:
            print("  protein -> base-atom contacts:")
            for k, v in pc.items():
                print(f"    {k:5s} {v['res']}  min={v['min_dist']:6.2f} A  "
                      f"(prot {v['closest_prot']} -> {v['closest_base_atom']})  "
                      f"n_res<=4.0={v['n_prot_res_4.0']}  n_res<=4.5={v['n_prot_res_4.5']}"
                      + (f"  {v['prot_res_4.5']}" if v['n_prot_res_4.5'] else ""))
