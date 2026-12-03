#!/usr/bin/env python3
"""Count how many STACKING and PAIRING interactions a bound purine nucleobase makes with RNA —
the empirical PDB benchmark the expert asked for (the typical stacking and pairing counts of purines
bound by natural RNAs, as a target for our GTP).

Geometric, uniform across all purine ligands (nucleotides, free bases, SAM-family) and identical
in spirit to how we score our R2365 GTP:
  - the ligand's purine ring (centroid c, normal n; SVD of the ring atoms present)
  - for each RNA base ring: STACK if parallel (angle<35) + |z| in [2.8,5.0] + lateral<5.0;
    PAIR if in-plane (|z|<2.5) + >=1 base-edge H-bond (N/O..N/O < 3.4 A).
Keeps only RNA-recognized ligand instances (>=1 RNA stack or pair) — drops protein-bound/incidental.
Output TSV: pdb, ligand, copy, n_stack, n_pair, n_total.
"""
import sys, json, argparse, os
import numpy as np
import gemmi
from concurrent.futures import ProcessPoolExecutor

PURINE_RING = ["N9", "C8", "N7", "C5", "C4", "N3", "C2", "N1", "C6", "C7"]   # C7 = deazapurine
PUR_EDGE = {"N1", "N2", "N3", "N6", "N7", "O6"}                              # base H-bond atoms
RNA_PUR = ["N9", "C8", "N7", "C5", "C4", "N3", "C2", "N1", "C6"]
RNA_PYR = ["N1", "C2", "N3", "C4", "C5", "C6"]
RNA_EDGE = {"A": {"N1", "N3", "N6", "N7"}, "G": {"N1", "N2", "N3", "O6", "N7"},
            "C": {"N3", "N4", "O2"}, "U": {"N3", "O2", "O4"}}
RNA_RES = set(RNA_EDGE)
HB = 3.4
RNA_ONLY = False
AA3 = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU",
       "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "MSE", "SEC", "PYL"}
DNA_RES = {"DA", "DC", "DG", "DT", "DU", "DI"}


def has_protein_or_dna(model):
    for chain in model:
        for res in chain:
            if res.name in AA3 or res.name in DNA_RES:
                return True
    return False


def ring(atoms, names):
    P = np.array([atoms[n] for n in names if n in atoms])
    if len(P) < 5:
        return None, None
    c = P.mean(0)
    return c, np.linalg.svd(P - c)[2][-1]


def analyze(args):
    pid, cif, ligs = args
    try:
        st = gemmi.read_structure(cif)
    except Exception:
        return []
    model = st[0]
    if RNA_ONLY and has_protein_or_dna(model):
        return [("__SKIP__", pid)]            # flag a dropped (protein/DNA-containing) structure
    ligand_res, rna = [], []
    for chain in model:
        for res in chain:
            atoms = {a.name: np.array([a.pos.x, a.pos.y, a.pos.z]) for a in res}
            if res.name in ligs and sum(1 for n in PURINE_RING if n in atoms) >= 5:
                ligand_res.append((res.name, atoms))
            elif res.name in RNA_RES and "C1'" in atoms:
                rna.append((res.name, atoms))
    out = []
    for ci, (lname, latoms) in enumerate(ligand_res):
        lc, ln = ring(latoms, PURINE_RING)
        if lc is None:
            continue
        ledge = {n: xyz for n, xyz in latoms.items() if n in PUR_EDGE}
        n_stack = n_pair = 0
        for rname, ratoms in rna:
            rc, rn = ring(ratoms, RNA_PUR if rname in ("A", "G") else RNA_PYR)
            if rc is None:
                continue
            v = rc - lc
            z = float(np.dot(v, ln))
            lat = float(np.linalg.norm(v - z * ln))
            ang = float(np.degrees(np.arccos(min(1.0, abs(float(np.dot(ln, rn)))))))
            if 2.8 <= abs(z) <= 5.0 and lat < 5.0 and ang < 35:
                n_stack += 1
                continue
            if abs(z) < 2.5:
                redge = {n: xyz for n, xyz in ratoms.items() if n in RNA_EDGE[rname]}
                if any(np.linalg.norm(a - b) < HB for a in ledge.values() for b in redge.values()):
                    n_pair += 1
        if n_stack + n_pair >= 1:
            out.append((pid, lname, ci, n_stack, n_pair, n_stack + n_pair))
    return out


def partners(pdb, lig_codes=("GTP",)):
    """Return WHICH RNA residues the benchmark counts as stacking (by face) and pairing —
    same geometric criteria as analyze(), so a figure can highlight exactly the counted bases."""
    st = gemmi.read_structure(pdb)
    model = st[0]
    lig = None; rna = []
    for chain in model:
        for res in chain:
            atoms = {a.name: np.array([a.pos.x, a.pos.y, a.pos.z]) for a in res}
            if res.name in lig_codes and sum(1 for n in PURINE_RING if n in atoms) >= 5:
                lig = atoms
            elif res.name in RNA_RES and "C1'" in atoms:
                rna.append((res.seqid.num, res.name, atoms))
    if lig is None:
        return dict(stack_above=[], stack_below=[], pair=[])
    lc, ln = ring(lig, PURINE_RING)
    ledge = {n: xyz for n, xyz in lig.items() if n in PUR_EDGE}
    sa, sb, pr = [], [], []
    for rid, rname, ratoms in rna:
        rc, rn = ring(ratoms, RNA_PUR if rname in ("A", "G") else RNA_PYR)
        if rc is None:
            continue
        v = rc - lc
        z = float(np.dot(v, ln))
        lat = float(np.linalg.norm(v - z * ln))
        ang = float(np.degrees(np.arccos(min(1.0, abs(float(np.dot(ln, rn)))))))
        if 2.8 <= abs(z) <= 5.0 and lat < 5.0 and ang < 35:
            (sa if z > 0 else sb).append(rid)
            continue
        if abs(z) < 2.5:
            redge = {n: xyz for n, xyz in ratoms.items() if n in RNA_EDGE[rname]}
            if any(np.linalg.norm(a - b) < HB for a in ledge.values() for b in redge.values()):
                pr.append(rid)
    return dict(stack_above=sorted(sa), stack_below=sorted(sb), pair=sorted(pr))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("list_json")
    ap.add_argument("--out", default="-")
    ap.add_argument("--workers", type=int, default=min(64, os.cpu_count() or 8))
    ap.add_argument("--rna-only", action="store_true",
                    help="drop any structure containing a protein or DNA chain")
    a = ap.parse_args()
    global RNA_ONLY
    RNA_ONLY = a.rna_only
    recs = json.load(open(a.list_json))
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        flat = [r for batch in ex.map(analyze, recs) for r in batch]
    dropped = sum(1 for r in flat if r[0] == "__SKIP__")
    res = [r for r in flat if r[0] != "__SKIP__"]
    out = sys.stdout if a.out == "-" else open(a.out, "w")
    out.write("pdb\tligand\tcopy\tn_stack\tn_pair\tn_total\n")
    for r in res:
        out.write("\t".join(map(str, r)) + "\n")
    if out is not sys.stdout:
        out.close()
    sys.stderr.write(f"{len(res)} RNA-recognized purine instances from {len(recs)} structures "
                     f"({dropped} dropped: protein/DNA present)\n")


if __name__ == "__main__":
    main()
