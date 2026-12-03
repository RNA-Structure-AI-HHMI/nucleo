#!/usr/bin/env python3
"""Mechanism-consistency ranker for R2390 (NAD+-II / likely mini-NAD+-II riboswitch).

Turns the expert analysis-doc mechanism (analysis.md §4/§7) into per-prediction,
geometrically-checkable clause scores so the AHS pool collapses to a
mechanistically-consistent shortlist — instead of ranking purely by pLDDT, which
is risk-aligned the wrong way here (near-native 8HBA template inflates pLDDT on the
template-on ckpts; INV-40).

Clauses (R2390 1-43 numbering; seq GGUGCGUUGCUUCCGAUGACGGCACCUUAAAAACAAUAGGAGA):

  PK  (PRIMARY)   H-type pseudoknot pairs (11,42)(12,41)(13,40)(14,39)
                  = U.G wobble, U.A, C.G, C.G. Sequesters the 3' RBS (SD core),
                  the class-defining tertiary feature. Conserved + covarying, so
                  ORTHOGONAL to template-mimicry: a model forming it realizes the
                  mechanism whether it came from a template-on or template-off ckpt.

  TRI (RANK)      A5 minor-groove triplex: A29-A33 inserting their WC/sugar edge
                  into a helix minor groove (A-minor). DSSR multiplets/A-minor +
                  geometric minor-groove-contact proxy.

  P1  (SCAFFOLD)  5' conserved core (4-11) base-paired downstream. Soft validity.

  NAD (BONUS, holo only)  nicotinamide moiety (ring N1N..C6N, carboxamide
                  C7N/O7N/N7N) stacked and/or H-bonded in the conserved pocket.
                  Bonus only -- never gates (only complex ckpts emit NAD; gating
                  would down-rank the rnaonly ckpts, which fold strongest).

  VALID           chain breaks (consecutive C1'-C1' too long). Phenix clashscore is
                  joined separately from the clash pipeline.

Detectors intersect DSSR (authoritative pair/multiplet annotation) with direct
geometry (register-specific, transparent), mirroring R2365 score_pocket_mechanism.py.
Clause functions take the feature positions as arguments so validate_mechanism_8hba.py
can re-run them on the 8HBA reference at alignment-mapped positions.

Usage:
  python mechanism_score.py --glob '<pool glob>'            # score a pool -> TSV
  python mechanism_score.py --glob '...' --no-dssr          # geometry only (fast)
  python mechanism_score.py --pdb one.pdb --verbose         # debug one structure
"""
from __future__ import annotations
import argparse
import glob
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

DSSR = "x3dna-dssr"

# ---------------- target feature definitions (R2390 numbering) ----------------
SEQ = "GGUGGGUUCUUCCUCGCCACGGUAAAAACAAGGA"   # R2390 (34 nt)
# H-type PK 7-11 :: 30-34 (antiparallel) = U.A, U.G, C.G, U.A, U.A. Sequesters the 3' RBS
# (SD core AAGGA, 30-34); the class-defining tertiary feature (analysis.md §4/§5).
PK_PAIRS = [(7, 34), (8, 33), (9, 32), (10, 31), (11, 30)]
A5_TRIPLEX = [24, 25, 26, 27, 28]                     # A-rich minor-groove strand (AAAAA tract)
P1_CORE = [1, 2, 3, 4, 5, 6]                          # 5' P1 strand (pairs to 13-18)
P1_PARTNER_MIN = 11                                   # P1 3' strand starts at 13; partner must be >11

# ---------------- geometry constants ----------------
HB = 3.4          # H-bond heavy-atom cutoff (A)
POCKET_A = 8.0    # NAD pocket radius (A)
C1C1_LO, C1C1_HI = 8.0, 12.8   # plausible WC/wobble C1'-C1' span
BREAK_C1 = 9.0    # consecutive C1'-C1' above this = chain break

# canonical WC / wobble H-bonds, keyed by ordered (base1, base2): (atom_on_base1, atom_on_base2)
WC_HB = {
    ("A", "U"): [("N1", "N3"), ("N6", "O4")],
    ("G", "C"): [("N1", "N3"), ("N2", "O2"), ("O6", "N4")],
    ("G", "U"): [("N1", "O2"), ("O6", "N3")],          # wobble
}
# nucleobase polar atoms (H-bonding face)
BASE_POLAR = {
    "A": ("N1", "N3", "N6", "N7"), "G": ("N1", "N2", "N3", "N7", "O6"),
    "C": ("N3", "N4", "O2"), "U": ("N3", "O2", "O4"),
}
# minor-groove edge acceptors (the A-minor receptor atoms), per base
MINOR_ACC = {"A": ("N3",), "G": ("N3",), "C": ("O2",), "U": ("O2",)}
# adenine minor-groove / sugar edge donor-acceptor atoms used to read a minor groove
A_MINOR_EDGE = ("N1", "N3", "C2")
# base ring atoms for stacking plane fits
RING = {
    "A": ("N9", "C8", "N7", "C5", "C6", "N1", "C2", "N3", "C4"),
    "G": ("N9", "C8", "N7", "C5", "C6", "N1", "C2", "N3", "C4"),
    "C": ("N1", "C2", "N3", "C4", "C5", "C6"),
    "U": ("N1", "C2", "N3", "C4", "C5", "C6"),
}
# NMN nicotinamide moiety (the recognition group). CCD NMN atom names:
# pyridinium ring N1,C2,C3,C4,C5,C6 ; carboxamide C7(=O7)-N7. (NAD-style ..N names kept
# as a fallback so the same detector works if a model emits NAD-convention labels.)
NAD_RING = ["N1", "C2", "C3", "C4", "C5", "C6"]
NAD_AMIDE = ["C7", "O7", "N7"]      # carbonyl C, =O acceptor, -NH2 donor
NAD_RING_FALLBACK = ["N1N", "C2N", "C3N", "C4N", "C5N", "C6N"]
NAD_AMIDE_FALLBACK = ["C7N", "O7N", "N7N"]
NAD_NICOT = NAD_RING + NAD_AMIDE
LIG_RESNAMES = {"NAD", "NMN"}


def d(a, b):
    return float(np.linalg.norm(a - b))


# ---------------- PDB parsing ----------------
def parse_pdb(pdb, rna_chain=None):
    """rna = {resid -> {'res','atoms':{name:xyz}}}, lig = {atom -> xyz} (NAD/NMN),
    rna_b/lig_b = B-factor lists. If rna_chain given, keep only that chain's RNA."""
    rna, lig = {}, {}
    rna_b, lig_b = [], []
    for l in open(pdb):
        if not l.startswith(("ATOM", "HETATM")):
            continue
        nm = l[12:16].strip()
        res = l[17:20].strip()
        ch = l[21].strip()
        try:
            rid = int(l[22:26])
            xyz = np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])
            bf = float(l[60:66]) if l[60:66].strip() else 0.0
        except ValueError:
            continue
        if res in LIG_RESNAMES:
            lig[nm] = xyz
            lig_b.append(bf)
        elif res in ("A", "C", "G", "U"):
            if rna_chain is not None and ch != rna_chain:
                continue
            e = rna.setdefault(rid, {"res": res, "atoms": {}})
            e["atoms"][nm] = xyz
            rna_b.append(bf)
    return rna, lig, rna_b, lig_b


# ---------------- base-pair geometry ----------------
def pair_hbonds(rna, i, j):
    """(# canonical WC/wobble H-bonds < HB, C1'-C1' dist, min H-bond dist) for resids i,j."""
    if i not in rna or j not in rna:
        return 0, 99.0, 99.0
    ei, ej = rna[i], rna[j]
    bi, bj = ei["res"], ej["res"]
    ai, aj = ei["atoms"], ej["atoms"]
    if (bi, bj) in WC_HB:
        hbs, A, B = WC_HB[(bi, bj)], ai, aj
    elif (bj, bi) in WC_HB:
        hbs, A, B = WC_HB[(bj, bi)], aj, ai
    else:
        return 0, 99.0, 99.0
    dists = [d(A[x], B[y]) for x, y in hbs if x in A and y in B]
    nhb = sum(x < HB for x in dists)
    c1 = d(ai["C1'"], aj["C1'"]) if "C1'" in ai and "C1'" in aj else 99.0
    return nhb, round(c1, 2), round(min(dists), 2) if dists else 99.0


def is_paired(rna, i, j):
    """True if i,j form a plausible WC/wobble pair (>=1 H-bond + sane C1'-C1')."""
    nhb, c1, _ = pair_hbonds(rna, i, j)
    return nhb >= 1 and C1C1_LO < c1 < C1C1_HI


# ---------------- clause: PK ----------------
def clause_pk(rna, pk_pairs):
    formed, nhb_sum, detail = 0, 0, []
    for i, j in pk_pairs:
        nhb, c1, mind = pair_hbonds(rna, i, j)
        ok = nhb >= 1 and C1C1_LO < c1 < C1C1_HI
        formed += int(ok)
        nhb_sum += nhb
        detail.append(f"{i}-{j}:{nhb}hb/{c1}A{'*' if ok else ''}")
    return formed, nhb_sum, ";".join(detail)


# ---------------- clause: A5 triplex (A-minor) ----------------
def clause_triplex(rna, a5_list, dssr_multi_resids):
    """Count A5 adenines engaging a distal minor groove (A-minor) OR in a DSSR multiplet.
    Geometric proxy: adenine edge atom (N1/N3/C2) within HB of a distal residue's
    minor-groove acceptor (N3 purine / O2 pyrimidine / O2' sugar), |k-a|>=4."""
    engaged, detail = 0, []
    for a in a5_list:
        e = rna.get(a)
        if not e or e["res"] != "A":
            continue
        edge = [e["atoms"][x] for x in A_MINOR_EDGE if x in e["atoms"]]
        geo_partner = None
        for k, ek in rna.items():
            if abs(k - a) < 4:
                continue
            accs = [ek["atoms"][x] for x in MINOR_ACC.get(ek["res"], ()) if x in ek["atoms"]]
            if "O2'" in ek["atoms"]:
                accs.append(ek["atoms"]["O2'"])
            if any(d(p, q) < HB for p in edge for q in accs):
                geo_partner = k
                break
        in_multi = a in dssr_multi_resids
        if geo_partner is not None or in_multi:
            engaged += 1
            tag = []
            if geo_partner is not None:
                tag.append(f"mg{geo_partner}")
            if in_multi:
                tag.append("dssr")
            detail.append(f"A{a}:{'+'.join(tag)}")
    return engaged, ";".join(detail)


# ---------------- clause: P1 scaffold ----------------
def clause_p1(rna, p1_core, dssr_pairs, partner_min=P1_PARTNER_MIN):
    """Fraction of P1-core residues paired to a downstream (resid>partner_min) partner.
    DSSR pair set primary; geometric WC scan as backup."""
    paired = 0
    for i in p1_core:
        if i not in rna:
            continue
        hit = any((i in (a, b) and max(a, b) > partner_min) for a, b in dssr_pairs)
        if not hit:
            hit = any(is_paired(rna, i, j) for j in rna if j > partner_min and abs(j - i) > 2)
        paired += int(hit)
    n = sum(1 for i in p1_core if i in rna)
    return paired, n, round(paired / n, 2) if n else 0.0


# ---------------- clause: NAD pocket (holo bonus) ----------------
def _plane(atoms, names):
    P = np.array([atoms[n] for n in names if n in atoms])
    if len(P) < 3:
        return None, None
    c = P.mean(0)
    return c, np.linalg.svd(P - c)[2][-1]


def clause_nad(rna, lig):
    """(n_pocket, n_amide_hb, stacked) for the NMN nicotinamide moiety. Holo only.
    Resolves ring/amide atom names from whichever convention the model emitted."""
    ring = NAD_RING if any(a in lig for a in NAD_RING) else NAD_RING_FALLBACK
    amide_names = NAD_AMIDE if ring is NAD_RING else NAD_AMIDE_FALLBACK
    nicot_names = ring + amide_names
    if not any(a in lig for a in ring):
        return 0, 0, 0, ""
    nicot = np.array([lig[a] for a in nicot_names if a in lig])
    # pocket residues (nearest atom < POCKET_A of any nicotinamide atom)
    pocket = []
    for rid, e in rna.items():
        ats = np.array(list(e["atoms"].values()))
        if np.min(np.linalg.norm(ats[:, None] - nicot[None], axis=-1)) < POCKET_A:
            pocket.append(rid)
    # carboxamide H-bonds to RNA base polar atoms
    amide = {a: lig[a] for a in amide_names if a in lig}
    n_hb = 0
    for rid in pocket:
        for a in BASE_POLAR.get(rna[rid]["res"], ()):
            if a in rna[rid]["atoms"]:
                if any(d(amide[x], rna[rid]["atoms"][a]) < HB for x in amide):
                    n_hb += 1
    # stacking: nicotinamide ring vs a pocket base ring (centroid < 4.5, normals < 30 deg)
    rc, rn = _plane(lig, ring)
    stacked = 0
    if rc is not None:
        for rid in pocket:
            bc, bn = _plane(rna[rid]["atoms"], RING.get(rna[rid]["res"], ()))
            if bc is None:
                continue
            if d(rc, bc) < 4.5 and np.degrees(np.arccos(min(1.0, abs(float(np.dot(rn, bn)))))) < 30:
                stacked = 1
                break
    return len(pocket), n_hb, stacked, ";".join(map(str, sorted(pocket)))


# ---------------- validity ----------------
def validity(rna):
    """# chain breaks (consecutive present resids with C1'-C1' > BREAK_C1) + n missing."""
    ids = sorted(rna)
    if not ids:
        return 99, 0
    breaks = 0
    for i in range(ids[0], ids[-1]):
        if i in rna and i + 1 in rna and "C1'" in rna[i]["atoms"] and "C1'" in rna[i + 1]["atoms"]:
            if d(rna[i]["atoms"]["C1'"], rna[i + 1]["atoms"]["C1'"]) > BREAK_C1:
                breaks += 1
    missing = (ids[-1] - ids[0] + 1) - len(ids)
    return breaks, missing


# ---------------- DSSR ----------------
def run_dssr(pdb):
    pdb = os.path.abspath(pdb)
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "out.txt")
        try:
            subprocess.run([DSSR, f"-i={pdb}", f"-o={out}", "--more"],
                           cwd=td, capture_output=True, timeout=180)
            return open(out).read() if os.path.exists(out) else ""
        except Exception as e:
            return f"(DSSR error: {e})"


def _resid(tok):
    m = re.match(r"[\w]+\.([A-Za-z]+)(\d+)", tok)
    return int(m.group(2)) if m else None


def parse_dssr(txt):
    """Return (pair_set {(min,max)}, multiplet_resids {int})."""
    pairs = set()
    m = re.search(r"List of (\d+) base pair", txt)
    if m:
        for line in txt[m.end():].splitlines():
            if line.startswith("****") or line.startswith("List of"):
                break
            mm = re.match(r"\s*\d+\s+(\S+)\s+(\S+)\s+(\S+)", line)
            if not mm:
                continue
            a, b = _resid(mm.group(1)), _resid(mm.group(2))
            if a and b:
                pairs.add((min(a, b), max(a, b)))
    multi = set()
    m = re.search(r"List of (\d+) multiplet", txt)
    if m:
        for line in txt[m.end():].splitlines():
            if line.startswith("****"):
                break
            for tok in re.findall(r"[\w]+\.[A-Za-z]+\d+", line):
                r = _resid(tok)
                if r:
                    multi.add(r)
    return pairs, multi


# ---------------- per-prediction driver ----------------
def score_one(pdb, do_dssr=True, rna_chain=None,
              pk_pairs=PK_PAIRS, a5_list=A5_TRIPLEX, p1_core=P1_CORE):
    rna, lig, rna_b, lig_b = parse_pdb(pdb, rna_chain=rna_chain)
    if len(rna) < 5:
        return None
    dssr_pairs, dssr_multi = (parse_dssr(run_dssr(pdb)) if do_dssr else (set(), set()))

    pk_formed, pk_nhb, pk_detail = clause_pk(rna, pk_pairs)
    tri_n, tri_detail = clause_triplex(rna, a5_list, dssr_multi)
    p1_paired, p1_n, p1_frac = clause_p1(rna, p1_core, dssr_pairs)
    breaks, missing = validity(rna)
    holo = any(a in lig for a in NAD_RING)
    nad_pocket, nad_hb, nad_stack, nad_pocket_ids = clause_nad(rna, lig) if holo else (0, 0, 0, "")

    # composite: PK weighted highest (key discriminator); applies to all models.
    mech_core = 2.0 * (pk_formed / 5.0) + 1.0 * (tri_n / 5.0) + 0.5 * p1_frac
    nad_bonus = (0.5 * min(1.0, nad_hb / 2.0) + 0.25 * nad_stack) if holo else 0.0
    mech = round(mech_core + nad_bonus, 3)

    return dict(
        pdb=pdb,
        valid=int(breaks == 0 and missing == 0),
        breaks=breaks, missing=missing,
        pk_formed=pk_formed, pk_nhb=pk_nhb,
        tri_n=tri_n, p1_paired=p1_paired, p1_n=p1_n, p1_frac=p1_frac,
        holo=int(holo), nad_pocket=nad_pocket, nad_hb=nad_hb, nad_stack=nad_stack,
        plddt_rna=round(float(np.mean(rna_b)), 1) if rna_b else 0.0,
        plddt_lig=round(float(np.mean(lig_b)), 1) if lig_b else 0.0,
        mech_core=round(mech_core, 3), nad_bonus=round(nad_bonus, 3), mech=mech,
        pk_detail=pk_detail, tri_detail=tri_detail, nad_pocket_ids=nad_pocket_ids,
    )


COLS = ["pdb_id", "valid", "breaks", "missing", "mech", "mech_core", "nad_bonus",
        "pk_formed", "pk_nhb", "tri_n", "p1_paired", "p1_n", "p1_frac",
        "holo", "nad_pocket", "nad_hb", "nad_stack", "plddt_rna", "plddt_lig",
        "pk_detail", "tri_detail", "pdb"]


def short_id(pdb):
    parts = pdb.split("/")
    tail = "/".join(parts[-4:])
    return tail.replace("/predictions", "").replace(".pdb", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default=None, help="pool glob of prediction PDBs")
    ap.add_argument("--pdb", default=None, help="score a single PDB (debug)")
    ap.add_argument("--no-dssr", action="store_true")
    ap.add_argument("--rna_chain", default=None, help="restrict RNA to this chain id")
    ap.add_argument("--out", default=None, help="TSV output path")
    ap.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 8))
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    do_dssr = not args.no_dssr

    if args.pdb:
        r = score_one(args.pdb, do_dssr=do_dssr, rna_chain=args.rna_chain)
        if r is None:
            print("no RNA parsed", file=sys.stderr); return 1
        for k in COLS[:-1]:
            print(f"  {k:14s} {r.get(k, short_id(args.pdb) if k=='pdb_id' else '')}")
        return 0

    files = sorted(glob.glob(args.glob)) if args.glob else []
    if not files:
        print("no files matched --glob", file=sys.stderr); return 1
    print(f"scoring {len(files)} predictions (DSSR={'on' if do_dssr else 'off'}, "
          f"workers={args.workers})", file=sys.stderr)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(score_one, f, do_dssr, args.rna_chain): f for f in files}
        for fu in as_completed(futs):
            r = fu.result()
            if r is not None:
                r["pdb_id"] = short_id(r["pdb"])
                rows.append(r)
    # validity gate first, then mechanism, then pLDDT tiebreak
    rows.sort(key=lambda r: (-r["valid"], -r["mech"], -r["plddt_rna"]))
    out = args.out or "analysis/mechanism_score.tsv"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as fh:
        fh.write("\t".join(COLS) + "\n")
        for r in rows:
            fh.write("\t".join(str(r.get(c, "")) for c in COLS) + "\n")
    n_valid = sum(r["valid"] for r in rows)
    n_pk = sum(r["pk_formed"] >= 4 for r in rows)
    print(f"\n{len(rows)} scored | {n_valid} valid | {n_pk} with >=4/5 PK pairs", file=sys.stderr)
    disp = ["pdb_id", "valid", "mech", "pk_formed", "tri_n", "p1_frac",
            "holo", "nad_hb", "nad_stack", "plddt_rna"]
    print("\t".join(disp))
    for r in rows[:25]:
        print("\t".join(str(r.get(c, "")) for c in disp))
    print(f"\nwrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
