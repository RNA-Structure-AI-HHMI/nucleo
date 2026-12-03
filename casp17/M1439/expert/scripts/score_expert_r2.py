#!/usr/bin/env python
"""Per-model scorer for the M1439 iter04 expert round-2 criteria (CRIT-A/B/C/D).

Implements iterations/iter04_expert_r2/CRITERIA.md literally. One row per model file.
Bundle-level C_flex is NOT here (separate script).

Discipline: base-mediated contacts (A-minor, base pair, stacking) come from DSSR calls or
explicit donor->acceptor heavy-atom typing. No min-heavy-atom-distance is used as a contact
call anywhere; the only distance criteria are the ones CRITERIA.md defines (H-bond 3.5 A
donor->acceptor, protein-RNA 4.0 A any-heavy-atom, stacking centroid/angle).

Where CRITERIA.md admits two readings, BOTH are emitted as separate columns (see NOTES at
the bottom of this file).

Usage:
  score_expert_r2.py <pdb-or-glob-or-dir> [--json out.json] [--tsv out.tsv] [--nproc N] [--fast]
  --fast skips DSSR entirely: every DSSR-derived column is emitted as None.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
from multiprocessing import Pool

import numpy as np

DSSR = os.path.expanduser("x3dna-dssr")
V1_REF = ("$NUCLEO_REPO/projects/CAMPAIGN/"
          "expert_review/models/rank_01.pdb")
RNA_RESN = {"A", "U", "G", "C"}


def rng(*pairs):
    out = set()
    for a, b in pairs:
        out |= set(range(a, b + 1))
    return out


# ---- CRIT-A ranges
LOOP = rng((296, 299), (324, 326))
P7_HEADLINE = rng((264, 268))
P7_OURS = rng((217, 223), (261, 266))
P7_LIT307 = rng((307, 311))
# ---- CRIT-B
P4 = rng((82, 87), (176, 181))
B_TARGET = (83, 180)                      # the CRIT-B G83.C180 pair
# ---- CRIT-C
CORE = sorted(rng((26, 74), (72, 77), (227, 232), (217, 223), (261, 266),
                  (233, 254), (255, 260), (270, 287)))
P1_5P, P1_3P = rng((27, 31)), rng((40, 44))
P1_REG = [(27, 44), (28, 43), (29, 42), (30, 41), (31, 40)]
P1_WOBBLE = (30, 41)
# ---- CRIT-D
D_P91_RANGE = rng((300, 323))
D_P61_RANGE = rng((118, 147))
PROT_SITES = {"D_r261": (261, "ARG"), "D_k269": (269, "LYS"),
              "D_k258": (258, "LYS"), "D_r265": (265, "ARG")}
PROT_BB = {"N", "CA", "C", "O", "OXT"}

# ---- H-bond donor/acceptor typing (heavy atoms only), per base
DON_BB = {"O2'"}
ACC_BB = {"O2'", "O3'", "O4'", "O5'", "OP1", "OP2", "OP3"}
DON_BASE = {"A": {"N6"}, "G": {"N1", "N2"}, "C": {"N4"}, "U": {"N3"}}
ACC_BASE = {"A": {"N1", "N3", "N7"}, "G": {"O6", "N3", "N7"},
            "C": {"O2", "N3"}, "U": {"O2", "O4"}}
HB_CUT = 3.5
# CRIT-B H-bond corroboration atom sets
A_EDGE = {"N1", "N3", "N6", "C2"}
SUGAR_O = {"O2'", "O3'", "O4'"}
# base ring atoms for the stacking geometry fallback
RING = {"purine": ["N9", "C8", "N7", "C5", "C4", "C6", "N1", "C2", "N3"],
        "pyrimidine": ["N1", "C2", "N3", "C4", "C5", "C6"]}
STACK_DIST, STACK_ANGLE = 4.5, 30.0


# --------------------------------------------------------------------------- IO
def load(path):
    """-> (rna, rna_resn, prot, prot_resn). RNA chain = the chain whose residues are
    named A/U/G/C (most such residues wins); protein = every other chain. Nothing hardcoded."""
    by_chain = {}
    for l in open(path):
        if not l.startswith(("ATOM", "HETATM")):
            continue
        el = (l[76:78].strip() or l[12:16].strip()[0])
        if el == "H" or el == "D":
            continue
        if l[16] not in (" ", "A"):          # keep only the primary altloc
            continue
        if l[26] != " ":
            raise ValueError(f"insertion code at {l[21]}{l[22:27]} in {path}; not supported")
        ch, resn = l[21], l[17:20].strip()
        num = int(l[22:26])
        an = l[12:16].strip()
        xyz = np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])
        c = by_chain.setdefault(ch, {"nrna": 0, "atoms": {}, "resn": {}})
        c["atoms"].setdefault(num, {})[an] = xyz
        c["resn"][num] = resn
        if resn in RNA_RESN:
            c["nrna"] += 1
    rna_ch = max(by_chain, key=lambda c: by_chain[c]["nrna"])
    if by_chain[rna_ch]["nrna"] == 0:
        raise ValueError(f"no RNA chain in {path}")
    rna = by_chain[rna_ch]["atoms"]
    rna_resn = by_chain[rna_ch]["resn"]
    prot, prot_resn = {}, {}
    for ch, c in by_chain.items():
        if ch == rna_ch:
            continue
        for num, at in c["atoms"].items():
            prot[(ch, num)] = at
            prot_resn[(ch, num)] = c["resn"][num]
    return rna, rna_resn, prot, prot_resn


def kabsch_rmsd(P, Q):
    Pc, Qc = P.mean(0), Q.mean(0)
    H = (P - Pc).T @ (Q - Qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return float(np.sqrt((((R @ (P - Pc).T).T - (Q - Qc)) ** 2).sum(1).mean()))


_ref_rna, _, _, _ = load(V1_REF)
REF_CORE_RES = [r for r in CORE if r in _ref_rna and "C1'" in _ref_rna[r]]
REF_CORE = np.array([_ref_rna[r]["C1'"] for r in REF_CORE_RES])


# ------------------------------------------------------------------- H-bond typing
def _don(resn, an):
    return an in DON_BB or an in DON_BASE.get(resn, set())


def _acc(resn, an):
    return an in ACC_BB or an in ACC_BASE.get(resn, set())


def hbonds(rna, resn, setA, setB, cut=HB_CUT):
    """Unique donor<->acceptor heavy-atom pairs (N/O to N/O) at <= cut between two residue
    sets. Returns (count, min typed donor-acceptor distance, sorted list of 'i:atom-j:atom')."""
    A = [(i, an, v) for i in sorted(setA) if i in rna for an, v in rna[i].items()]
    B = [(j, bn, v) for j in sorted(setB) if j in rna for bn, v in rna[j].items()]
    n, best, hits = 0, float("nan"), []
    for i, an, va in A:
        ra = resn.get(i, "")
        da, aa = _don(ra, an), _acc(ra, an)
        if not (da or aa):
            continue
        for j, bn, vb in B:
            rb = resn.get(j, "")
            if not ((da and _acc(rb, bn)) or (aa and _don(rb, bn))):
                continue
            d = float(np.linalg.norm(va - vb))
            if np.isnan(best) or d < best:
                best = d
            if d <= cut:
                n += 1
                hits.append(f"{ra}{i}:{an}-{rb}{j}:{bn}[{d:.2f}]")
    return n, best, hits


# ------------------------------------------------------------------------- stacking
def base_plane(rna, resn, i):
    kind = "purine" if resn.get(i) in ("A", "G") else "pyrimidine"
    pts = [rna[i][a] for a in RING[kind] if i in rna and a in rna[i]]
    if len(pts) < 3:
        return None, None
    P = np.array(pts)
    c = P.mean(0)
    n = np.linalg.svd(P - c)[2][-1]
    return c, n


def stack_geom(rna, resn, i, j):
    ci, ni = base_plane(rna, resn, i)
    cj, nj = base_plane(rna, resn, j)
    if ci is None or cj is None:
        return float("nan"), float("nan"), False
    d = float(np.linalg.norm(ci - cj))
    ang = float(np.degrees(np.arccos(min(1.0, abs(float(ni @ nj))))))
    return d, ang, bool(d <= STACK_DIST and ang <= STACK_ANGLE)


# ----------------------------------------------------------------------------- DSSR
NT = re.compile(r"[\w]+\.([A-Za-z]+)(-?\d+)")


def _nt(tok):
    m = NT.match(tok)
    return (m.group(1), int(m.group(2))) if m else None


def run_dssr(path):
    keep = [l for l in open(path)
            if l.startswith(("ATOM", "HETATM")) and l[17:20].strip() in RNA_RESN]
    with tempfile.TemporaryDirectory() as td:
        p, o = os.path.join(td, "rna.pdb"), os.path.join(td, "out.dssr")
        open(p, "w").writelines(keep + ["END\n"])
        r = subprocess.run([DSSR, f"--i={p}", f"--o={o}"], capture_output=True, cwd=td)
        txt = open(o).read() if os.path.exists(o) else ""
        # A failed/empty DSSR run must NOT masquerade as "no pairs, no stacks, P1 broken".
        if "List of" not in txt:
            raise RuntimeError(f"DSSR produced no annotation for {path} "
                               f"(rc={r.returncode}): {r.stderr.decode()[:200]}")
        return txt


def parse_dssr(txt):
    """-> {'pairs': [(i,j,name,lw,bi,bj)], 'aminor': [(type,a,p1,p2)], 'stacks': [[nums]]}"""
    lines = txt.splitlines()
    pairs, aminor, stacks = [], [], []

    def block(pred, skip):
        for k, l in enumerate(lines):
            if pred(l):
                out = []
                for m in lines[k + 1 + skip:]:
                    if m.startswith("***"):
                        break
                    out.append(m)
                return out
        return []

    for l in block(lambda l: re.match(r"^List of \d+ base pairs?$", l), 1):
        t = l.split()
        if len(t) != 8:
            continue
        a, b = _nt(t[1]), _nt(t[2])
        if a and b:
            pairs.append((a[1], b[1], t[4], t[6], a[0], b[0]))

    for l in block(lambda l: re.match(r"^List of \d+ A-minor motifs?", l), 0):
        m = re.search(r"type=(\S+).*?([\w]+\.[A-Za-z]+-?\d+)\|"
                      r"([\w]+\.[A-Za-z]+-?\d+),([\w]+\.[A-Za-z]+-?\d+)", l)
        if m:
            a, p1, p2 = _nt(m.group(2)), _nt(m.group(3)), _nt(m.group(4))
            if a and p1 and p2:
                aminor.append((m.group(1), a[1], p1[1], p2[1]))

    for l in block(lambda l: re.match(r"^List of \d+ stacks?$", l), 0):
        if l.startswith("Nucleotides not involved"):
            break
        m = re.match(r"^\s*\d+\s+nts=\d+\s+\S+\s+(\S+)\s*$", l)
        if m:
            nts = [_nt(t) for t in m.group(1).split(",")]
            stacks.append([x[1] for x in nts if x])
    return {"pairs": pairs, "aminor": aminor, "stacks": stacks}


def pair_between(pairs, setA, setB):
    return [p for p in pairs if (p[0] in setA and p[1] in setB) or (p[1] in setA and p[0] in setB)]


def aminor_between(aminor, aset, pset):
    """A-minor calls whose adenosine is in aset and whose receptor pair touches pset."""
    return [m for m in aminor if m[1] in aset and (m[2] in pset or m[3] in pset)]


# ------------------------------------------------------------------------- scoring
def score(path, fast=False):
    rna, resn, prot, prot_resn = load(path)
    rec = {"model": os.path.basename(path).replace(".pdb", ""), "file": os.path.abspath(path)}

    # ---------------- CRIT-A : geometry (typed H-bond) columns
    for tag, tgt in (("", P7_HEADLINE), ("_ours", P7_OURS), ("_literal307", P7_LIT307)):
        n, mn, hits = hbonds(rna, resn, LOOP, tgt)
        if tag == "":
            rec["A_pass"], rec["A_nhb"], rec["A_min_don_acc"] = bool(n >= 1), n, mn
            rec["A_hbonds"] = ";".join(hits)
        else:
            rec[f"A_pass{tag}"], rec[f"A_nhb{tag}"] = bool(n >= 1), n
            rec[f"A_min_don_acc{tag}"] = mn

    # ---------------- CRIT-B : geometry columns
    d, ang, ok = stack_geom(rna, resn, 152, 153)
    rec["B_stack_dist"], rec["B_stack_angle"], rec["B_stack_geom"] = d, ang, ok
    for a, key in ((153, "B_a153"), (152, "B_a152")):  # H-bond corroboration, CRITERIA.md CRIT-B
        cnt, best = 0, float("nan")
        for j in B_TARGET:
            for an in A_EDGE:
                if a not in rna or an not in rna[a]:
                    continue
                for bn in SUGAR_O:
                    if j not in rna or bn not in rna[j]:
                        continue
                    dd = float(np.linalg.norm(rna[a][an] - rna[j][bn]))
                    if np.isnan(best) or dd < best:
                        best = dd
                    if dd <= HB_CUT:
                        cnt += 1
        rec[f"{key}_nhb"], rec[f"{key}_min_dist"] = cnt, best
    rec["B_resn_ok"] = (resn.get(152) == "A" and resn.get(153) == "A"
                        and resn.get(83) == "G" and resn.get(180) == "C")

    # ---------------- CRIT-C : core RMSD (geometry)
    have = [r for r in REF_CORE_RES if r in rna and "C1'" in rna[r]]
    if len(have) == len(REF_CORE_RES):
        rec["C_core_rmsd"] = kabsch_rmsd(np.array([rna[r]["C1'"] for r in REF_CORE_RES]), REF_CORE)
    else:
        idx = [k for k, r in enumerate(REF_CORE_RES) if r in have]
        rec["C_core_rmsd"] = kabsch_rmsd(np.array([rna[r]["C1'"] for r in have]), REF_CORE[idx])
    rec["C_core_nres"] = len(have)
    rec["C_core_pass"] = bool(rec["C_core_rmsd"] <= 2.5)     # CRITERIA.md CRIT-C threshold

    # ---------------- CRIT-D : protein contacts (4.0 A any heavy atom)
    rna_xyz, rna_own = [], []
    for r, at in rna.items():
        for v in at.values():
            rna_xyz.append(v)
            rna_own.append(r)
    rna_xyz, rna_own = np.array(rna_xyz), np.array(rna_own)
    prot_xyz = np.array([v for at in prot.values() for v in at.values()]) if prot else np.zeros((0, 3))

    def contacts(rmask, patoms):
        if len(patoms) == 0 or not rmask.any():
            return [], float("nan")
        D = np.sqrt(((rna_xyz[rmask][:, None] - patoms[None]) ** 2).sum(-1))
        near = D.min(1) <= 4.0
        nts = sorted(set(rna_own[rmask][near].tolist()))
        return nts, float(D.min())

    for key, rset in (("D_p91", D_P91_RANGE), ("D_p61", D_P61_RANGE)):
        mask = np.isin(rna_own, list(rset))
        nts, mind = contacts(mask, prot_xyz)
        rec[key] = bool(nts)
        rec[f"{key}_nts"] = ",".join(map(str, nts))
        rec[f"{key}_min_dist"] = mind
    rec["D_both"] = bool(rec["D_p91"] and rec["D_p61"])

    allmask = np.ones(len(rna_own), bool)
    for key, (num, want) in PROT_SITES.items():
        sc = [v for (ch, n), at in prot.items() if n == num
              for an, v in at.items() if an not in PROT_BB]
        rec[f"{key}_resn"] = ",".join(sorted({prot_resn[(ch, n)] for (ch, n) in prot if n == num})) or "NA"
        nts, mind = contacts(allmask, np.array(sc) if sc else np.zeros((0, 3)))
        rec[key] = bool(nts)
        rec[f"{key}_nts"] = ",".join(map(str, nts))
        rec[f"{key}_min_dist"] = mind
    rec["D_resn_ok"] = all(rec[f"{k}_resn"] == w for k, (_, w) in PROT_SITES.items())

    # ---------------- DSSR columns
    dssr_cols = ["A_dssr", "A_dssr_headline", "A_dssr_ours", "A_dssr_calls",
                 "B_stack_dssr", "B_stack", "B_amini_p4", "B_a153_pair_S", "B_a153_amini", "B_a153",
                 "B_a152_pair_S", "B_a152_amini", "B_a152", "B_pass", "B_pass_soft",
                 "B_amini_calls", "C_p1_intact", "C_p1_intact_reg", "C_p1_wobble",
                 "C_p1_wobble_strict", "C_p1_wobble_lw", "C_p1_npairs", "C_p1_nreg",
                 "C_p1_pairs"]
    if fast:
        for c in dssr_cols:
            rec[c] = None
        return rec

    d = parse_dssr(run_dssr(path))
    pairs, aminor, stacks = d["pairs"], d["aminor"], d["stacks"]

    # CRIT-A (DSSR): base pair or A-minor between a LOOP nt and a P7 nt
    calls = []
    for tag, tgt in (("headline", P7_HEADLINE), ("ours", P7_OURS)):
        c = [f"bp:{p[4]}{p[0]}-{p[5]}{p[1]}({p[3]})" for p in pair_between(pairs, LOOP, tgt)]
        c += [f"amin:{m[0]}:A{m[1]}|{m[2]}.{m[3]}" for m in aminor_between(aminor, LOOP, tgt)]
        c += [f"amin:{m[0]}:A{m[1]}|{m[2]}.{m[3]}"
              for m in aminor if m[1] in tgt and (m[2] in LOOP or m[3] in LOOP)]
        c = sorted(set(c))
        rec[f"A_dssr_{tag}"] = bool(c)
        calls += c
    rec["A_dssr"] = bool(rec["A_dssr_headline"] or rec["A_dssr_ours"])
    rec["A_dssr_calls"] = ";".join(sorted(set(calls)))

    # CRIT-B stacking (DSSR): 152 and 153 adjacent inside one DSSR stack
    rec["B_stack_dssr"] = any(abs(s.index(152) - s.index(153)) == 1
                              for s in stacks if 152 in s and 153 in s)
    rec["B_stack"] = bool(rec["B_stack_dssr"] or rec["B_stack_geom"])

    # CRIT-B A-minor / sugar-edge pair into G83.C180
    rec["B_amini_calls"] = ";".join(f"{m[0]}:A{m[1]}|{m[2]}.{m[3]}"
                                    for m in aminor if m[1] in (152, 153))
    for a, key in ((153, "B_a153"), (152, "B_a152")):
        sedge = []
        for p in pairs:
            if p[0] == a and p[1] in B_TARGET and len(p[3]) == 3 and p[3][2] == "S":
                sedge.append(f"{p[4]}{p[0]}-{p[5]}{p[1]}({p[3]})")
            elif p[1] == a and p[0] in B_TARGET and len(p[3]) == 3 and p[3][1] == "S":
                sedge.append(f"{p[4]}{p[0]}-{p[5]}{p[1]}({p[3]})")
        am = [m for m in aminor if m[1] == a and {m[2], m[3]} == set(B_TARGET)]
        rec[f"{key}_pair_S"] = ";".join(sedge)
        rec[f"{key}_amini"] = bool(am)
        rec[key] = bool(sedge or am)
    rec["B_pass"] = bool(rec["B_stack"] and (rec["B_a153"] or rec["B_a152"]))
    soft = [m for m in aminor if m[1] in (152, 153) and m[2] in P4 and m[3] in P4]
    rec["B_amini_p4"] = bool(soft)          # the A-minor conjunct of B_pass_soft, on its own
    rec["B_pass_soft"] = bool(rec["B_stack"] and soft)

    # CRIT-C P1
    p1 = pair_between(pairs, P1_5P, P1_3P)
    reg = [p for p in p1 if (p[0], p[1]) in P1_REG or (p[1], p[0]) in P1_REG]
    wob = [p for p in p1 if {p[0], p[1]} == set(P1_WOBBLE)]
    rec["C_p1_npairs"], rec["C_p1_nreg"] = len(p1), len(reg)
    rec["C_p1_wobble"] = bool(wob)
    # strict reading: 30-41 must be called a U.G Wobble, not merely "some pair 30-41"
    rec["C_p1_wobble_strict"] = bool([p for p in wob if p[2] == "Wobble"
                                      and {p[4], p[5]} == {"U", "G"}])
    rec["C_p1_wobble_lw"] = ";".join(f"{p[2]}/{p[3]}" for p in wob)
    rec["C_p1_pairs"] = ";".join(f"{p[4]}{p[0]}-{p[5]}{p[1]}({p[2]})" for p in sorted(p1))
    rec["C_p1_intact"] = bool(rec["C_p1_wobble"] and len(p1) >= 3)
    rec["C_p1_intact_reg"] = bool(rec["C_p1_wobble_strict"] and len(reg) >= 3)
    return rec


COLS = ["model",
        "A_pass", "A_nhb", "A_min_don_acc", "A_pass_ours", "A_nhb_ours", "A_min_don_acc_ours",
        "A_pass_literal307", "A_nhb_literal307", "A_min_don_acc_literal307",
        "A_dssr", "A_dssr_headline", "A_dssr_ours",
        "B_stack", "B_stack_dssr", "B_stack_geom", "B_stack_dist", "B_stack_angle",
        "B_a153", "B_a153_amini", "B_a153_nhb", "B_a153_min_dist",
        "B_a152", "B_a152_amini", "B_a152_nhb", "B_a152_min_dist",
        "B_pass", "B_pass_soft", "B_amini_p4", "B_resn_ok",
        "C_core_rmsd", "C_core_pass", "C_core_nres",
        "C_p1_intact", "C_p1_intact_reg", "C_p1_wobble", "C_p1_wobble_strict",
        "C_p1_npairs", "C_p1_nreg",
        "D_p91", "D_p61", "D_both", "D_r261", "D_k269", "D_k258", "D_r265", "D_resn_ok",
        "D_p91_min_dist", "D_p61_min_dist",
        "D_r261_min_dist", "D_k269_min_dist", "D_k258_min_dist", "D_r265_min_dist",
        "D_p91_nts", "D_p61_nts", "D_r261_nts", "D_k269_nts", "D_k258_nts", "D_r265_nts",
        "A_dssr_calls", "B_amini_calls", "B_a153_pair_S", "B_a152_pair_S",
        "C_p1_wobble_lw", "C_p1_pairs"]


def fmt(v):
    if v is None:
        return "NA"
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, float):
        return "nan" if np.isnan(v) else f"{v:.2f}"
    return str(v)


def _work(args):
    path, fast = args
    try:
        return score(path, fast)
    except Exception as e:
        return {"model": os.path.basename(path).replace(".pdb", ""),
                "file": os.path.abspath(path), "error": f"{type(e).__name__}: {e}"}


def expand(spec):
    if os.path.isdir(spec):
        return sorted(glob.glob(os.path.join(spec, "**", "*.pdb"), recursive=True))
    return sorted(glob.glob(spec))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("target", help="pdb file, glob, or directory")
    ap.add_argument("--json")
    ap.add_argument("--tsv")
    ap.add_argument("--nproc", type=int, default=8)
    ap.add_argument("--fast", action="store_true", help="skip DSSR; geometry columns only")
    a = ap.parse_args()

    files = expand(a.target)
    if not files:
        sys.exit(f"no .pdb matched {a.target}")
    jobs = [(f, a.fast) for f in files]
    if a.nproc > 1 and len(files) > 1:
        with Pool(a.nproc) as pool:
            rows = pool.map(_work, jobs, chunksize=1)
    else:
        rows = [_work(j) for j in jobs]
    rows = [r for r in rows if r]

    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)
    line = lambda r: "\t".join(fmt(r.get(c)) for c in COLS)
    txt = "\t".join(COLS) + "\n" + "\n".join(line(r) for r in rows) + "\n"
    if a.tsv:
        open(a.tsv, "w").write(txt)
    sys.stdout.write(txt)
    bad = [r for r in rows if "error" in r]
    for r in bad:
        sys.stderr.write(f"ERROR {r['model']}: {r['error']}\n")


if __name__ == "__main__":
    main()

# NOTES on ambiguities in CRITERIA.md -- BOTH readings are emitted, none silently chosen:
#  * A_dssr: "a LOOP nt and a P7_HEADLINE/P7_OURS nt" -> A_dssr_headline, A_dssr_ours, and
#    A_dssr = their OR.
#  * B_a15x: "LW annotation involves the S edge of the G83/C180 partner" -> B_a15x_pair_S lists
#    only pairs where the PARTNER's LW edge is S; the A-minor route is B_a15x_amini; B_a15x = OR.
#  * B_stack: DSSR call OR the centroid<=4.5 A / angle<=30 deg fallback -> both sub-columns kept.
#  * C_p1_intact: "pairs within 27..31 / 40..44" (any cross-range pair, C_p1_npairs) vs "3 of the
#    5 P1 pairs" (the in-register set 27-44,28-43,29-42,30-41,31-40, C_p1_nreg) -> C_p1_intact
#    uses the cross-range count, C_p1_intact_reg uses the in-register count. Both require the
#    U30.G41 wobble: C_p1_intact only that SOME pair 30-41 is called, C_p1_intact_reg that DSSR
#    names it a U.G Wobble (C_p1_wobble vs C_p1_wobble_strict).
#  * B_pass_soft requires the A-minor receptor pair to have BOTH nts in P4 (82-87/176-181).
