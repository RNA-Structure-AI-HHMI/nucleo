#!/usr/bin/env python3
"""Score R2429 predictions against the frozen iter02 CRITERIA contract.

One row per prediction. Every column is one of the CRIT-A..J predicates in
iterations/iter02_p1_rebuild/CRITERIA.md, measured in the 9KGG core frame.

🚨 Instrument discipline (repo rule: validate a custom score on the canonical structure first):
  --selftest scores 9KGG against itself through the same code path and asserts the reference
  values. Nothing else runs until that passes.

🚨 DSSR is called with ABSOLUTE paths from a per-model scratch subdir. A relative path from a
temp cwd silently returns ZERO pairs, and a crashed run must RAISE, never read as "motif absent"
(both traps have produced wrong verdicts in this repo).

Usage:
  score_arms.py --selftest
  score_arms.py --glob 'pool/R2429_t1_msaon/**/*.cif' --tag t1 --out research/scores_t1.tsv
  score_arms.py --models picks/base_final/rank_0*.pdb --tag base_final --out research/scores_base.tsv
"""
import argparse
import csv
import glob as globmod
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import gemmi
import numpy as np

CAMPAIGN = Path("$NUCLEO_REPO/projects/CAMPAIGN")
CIF9KGG = CAMPAIGN / "templates" / "cif" / "9KGG.cif"
SEQ = (CAMPAIGN / "R2429.fasta").read_text().split("\n")[1].strip()
DSSR = "x3dna-dssr"

# construct -> 9KGG, the exact 1:1 correspondence (100.0 % base identity, 260 residues)
CORE_BLOCKS = [(22, 188, 101), (230, 322, 3)]
# the P1 module, in the register the models actually build and GenBank confirms
P1_STEM = [(226, 241), (227, 240), (228, 239), (229, 238)]
P1_ALT = [(230, 238), (230, 237)]          # the naive-graft pair + the 5'SS-into-stem pair
P1_LOOP = list(range(231, 238))            # construct 231-237 <-> 9KGG 4-10
# G-site: 9KGG G122/C197/G267 -> construct G43/C118/G188
GSITE = [("G", 43, "N7", "G", 188, "N2", 2.750),
         ("G", 43, "O6", "G", 188, "N1", 3.139),
         ("C", 118, "N4", "G", 188, "O6", 3.221)]
# 9KGG's tertiary anchors for the P1 module, in construct numbering
TERTIARY = [(227, 108), (227, 109), (238, 300)]
CLAMP_ARM = [(13 + i, 331 - i) for i in range(9)]      # designed homology arm, 9 bp
CLAMP_NAT = [(22 + i, 322 - i) for i in range(9)]      # natural P6 helix, 9 bp
CLAMP_CAP = [(12, 332)]
ROI = list(range(189, 227))                # the expert's free region
ROI_SHELL = set(range(184, 233))           # self-shell excluded from the orphan metric


def core_pairs():
    out = []
    for c_lo, c_hi, k_lo in CORE_BLOCKS:
        for off in range(c_hi - c_lo + 1):
            out.append((c_lo + off, k_lo + off))
    return out


def load_struct(path):
    st = gemmi.read_structure(str(path))
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    ch = max(st[0], key=lambda c: sum(1 for r in c if r.name.strip() in "ACGU"))
    res = {r.seqid.num: r for r in ch if r.name.strip() in "ACGU"}
    return st, res


def c1p(res):
    out = {}
    for n, r in res.items():
        a = r.find_atom("C1'", "*")
        if a:
            out[n] = np.array([a.pos.x, a.pos.y, a.pos.z])
    return out


def atom(res, n, name):
    r = res.get(n)
    if r is None:
        return None
    a = r.find_atom(name, "*")
    return np.array([a.pos.x, a.pos.y, a.pos.z]) if a else None


def heavy(res, n):
    r = res.get(n)
    return [] if r is None else [np.array([a.pos.x, a.pos.y, a.pos.z]) for a in r]


def kabsch(P, Q):
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, qc - R @ pc


def run_dssr(path):
    """Return (pairs, multiplets). RAISES on a crashed/empty run - never 'motif absent'."""
    work = tempfile.mkdtemp(prefix="dssr_")
    try:
        out = os.path.join(work, "out.txt")
        p = subprocess.run([DSSR, f"-i={os.path.abspath(path)}", f"-o={out}", "--more"],
                           cwd=work, capture_output=True, text=True, timeout=600)
        if not os.path.exists(out):
            raise RuntimeError(f"DSSR produced no output for {path}: {p.stderr[-400:]}")
        txt = open(out).read()
        m = re.search(r"List of (\d+) base pair", txt)
        if not m:
            raise RuntimeError(f"DSSR reported no base-pair list for {path} "
                               f"(the relative-path zero-pair trap?)")
        npair = int(m.group(1))
        if npair == 0:
            raise RuntimeError(f"DSSR returned 0 pairs for {path}")

        # Exact DSSR v1.9.10 column layout, verified against a real run:
        #   idx  nt1            nt2            bp  name        Saenger   LW   DSSR
        #     1  U.G1           U.C13          G-C WC          19-XIX    cWW  cW-W
        #    80  U.G122         U.G267         G+G --          06-VI     cHW  cM+W
        # Continuation lines never start with an integer, so token[0] discriminates.
        RES = re.compile(r"^\w+\.[A-Z]+(-?\d+)$")

        def resid(tok):
            mm = RES.match(tok)
            return int(mm.group(1)) if mm else None

        pairs = {}
        for line in txt.splitlines():
            tok = line.split()
            if len(tok) < 7 or not tok[0].lstrip("-").isdigit():
                continue
            a, b = resid(tok[1]), resid(tok[2])
            if a is None or b is None:
                continue
            saenger, lw = tok[5], tok[6]
            pairs[(min(a, b), max(a, b))] = (saenger, lw)
        if not pairs:
            raise RuntimeError(f"parsed 0 pairs from a DSSR run reporting {npair} for {path}")

        # Multiplets section:  "List of N multiplets" then
        #   14 nts=3 GCG U.G122,U.C197,U.G267   planarity=0.329
        mult, in_mult = [], False
        for line in txt.splitlines():
            if re.search(r"List of \d+ multiplets", line):
                in_mult = True
                continue
            if in_mult:
                if re.match(r"\s*List of ", line):
                    in_mult = False
                    continue
                tok = line.split()
                if len(tok) >= 4 and tok[0].isdigit() and tok[1].startswith("nts="):
                    ids = {resid(t) for t in tok[3].split(",")}
                    ids.discard(None)
                    if ids:
                        mult.append(ids)
        return pairs, mult
    finally:
        shutil.rmtree(work, ignore_errors=True)


def is_cww(v):
    return v is not None and v[1].startswith("cWW")


def score(path, ref_res, ref_c1, cp):
    st, res = load_struct(path)
    mc1 = c1p(res)
    row = {"file": str(path), "n_res": len(res)}

    have = [(c, k) for c, k in cp if c in mc1 and k in ref_c1]
    P = np.array([mc1[c] for c, k in have]); Q = np.array([ref_c1[k] for c, k in have])
    R, t = kabsch(P, Q)
    dev = np.linalg.norm((P @ R.T) + t - Q, axis=1)
    row["core_n"] = len(have)
    row["core_rmsd"] = round(float(np.sqrt((dev ** 2).mean())), 3)          # CRIT-H
    row["core_dev_med"] = round(float(np.median(dev)), 3)
    fit = lambda c: (R @ mc1[c] + t) if c in mc1 else None

    # CRIT-B: P1 docking, and the register discriminator
    for c, k in [(227, 1), (228, 2), (229, 3), (230, 3)]:
        p = fit(c)
        row[f"d_{c}_K{k}"] = round(float(np.linalg.norm(p - ref_c1[k])), 3) if p is not None else ""
    # CRIT-C: P1 loop obedience, 231-237 <-> 9KGG 4-10
    d = [np.linalg.norm(fit(c) - ref_c1[c - 227]) for c in P1_LOOP if fit(c) is not None]
    row["p1loop_rms"] = round(float(np.sqrt(np.mean(np.square(d)))), 3) if d else ""
    # template obedience over the linker 230-236 (rows T0/T2 assert, T1 blanks)
    d = [np.linalg.norm(fit(c) - ref_c1[c - 227]) for c in range(230, 237) if fit(c) is not None]
    row["linker230_236_rms"] = round(float(np.sqrt(np.mean(np.square(d)))), 3) if d else ""
    # residue 188 (omega-G) obedience to its own template row
    p = fit(188)
    row["d_188_K267"] = round(float(np.linalg.norm(p - ref_c1[267])), 3) if p is not None else ""

    pairs, mult = run_dssr(path)

    # CRIT-A: the P1 stem, exact LW types
    n_stem = 0
    for a, b in P1_STEM:
        v = pairs.get((a, b))
        row[f"bp_{a}_{b}"] = f"{v[1]}/{v[0]}" if v else "-"
        if (a, b) != (226, 241) and is_cww(v):
            n_stem += 1
    row["p1_core_cww"] = n_stem                                            # /3
    row["p1_4th_bp"] = 1 if is_cww(pairs.get((226, 241))) else 0
    for a, b in P1_ALT:
        v = pairs.get((a, b))
        row[f"bp_{a}_{b}"] = f"{v[1]}/{v[0]}" if v else "-"

    # CRIT-D: omega-G in the P7 G-site. EXACT = DSSR class; PROXY = the distance triple.
    v = pairs.get((43, 188))
    row["gsite_dssr_pair"] = f"{v[1]}/{v[0]}" if v else "-"
    row["gsite_exact"] = 1 if (v and "cHW" in v[1] and "VI" in v[0]) else 0
    row["gsite_multiplet"] = 1 if any({43, 118, 188} <= m for m in mult) else 0
    ds = []
    for rn1, n1, a1, rn2, n2, a2, refv in GSITE:
        p1, p2 = atom(res, n1, a1), atom(res, n2, a2)
        dd = float(np.linalg.norm(p1 - p2)) if p1 is not None and p2 is not None else np.nan
        ds.append(dd)
        row[f"gs_{n1}{a1}_{n2}{a2}"] = round(dd, 3) if dd == dd else ""
    row["gsite_worst"] = round(float(np.nanmax(ds)), 3) if not all(np.isnan(ds)) else ""
    row["gsite_proxy_3x35"] = 1 if (not all(np.isnan(ds)) and np.nanmax(ds) <= 3.5) else 0
    row["spurious_188_121"] = 1 if is_cww(pairs.get((121, 188))) else 0

    # P1's tertiary anchors (9KGG G1+G187, G1+A188, G11+A73)
    row["tert_n"] = sum(1 for a, b in TERTIARY if (min(a, b), max(a, b)) in pairs)
    for a, b in TERTIARY:
        row[f"tert_{a}_{b}"] = 1 if (min(a, b), max(a, b)) in pairs else 0

    # CRIT-G: the terminal clamp
    row["arm9"] = sum(1 for a, b in CLAMP_ARM if is_cww(pairs.get((min(a, b), max(a, b)))))
    row["clamp19"] = row["arm9"] + sum(1 for a, b in CLAMP_NAT + CLAMP_CAP
                                       if is_cww(pairs.get((min(a, b), max(a, b)))))

    # CRIT-F / CRIT-J: ROI engagement. Orphan = no heavy atom within 5 A of anything outside the shell.
    outside = [(n, np.array([[a.pos.x, a.pos.y, a.pos.z] for a in r]))
               for n, r in res.items() if n not in ROI_SHELL]
    orphan, mind_all = 0, []
    for n in ROI:
        A = heavy(res, n)
        if not A:
            continue
        A = np.array(A)
        best = min((float(np.min(np.linalg.norm(A[:, None, :] - B[None, :, :], axis=-1)))
                    for _, B in outside), default=np.inf)
        mind_all.append(best)
        if best > 5.0:
            orphan += 1
    row["roi_orphan"] = orphan                                             # of 38
    row["roi_min_dist_med"] = round(float(np.median(mind_all)), 3) if mind_all else ""
    # ROI conformation in the common frame, for diversity clustering
    roic = [fit(c) for c in ROI if fit(c) is not None]
    if roic:
        cen = np.mean(roic, axis=0)
        row["roi_centroid_x"], row["roi_centroid_y"], row["roi_centroid_z"] = [round(float(v), 3) for v in cen]
        corec = np.mean([fit(c) for c, _ in have if fit(c) is not None], axis=0)
        row["roi_centroid_off"] = round(float(np.linalg.norm(cen - corec)), 3)

    # confidence, if the fleet wrote it into the B-factor column
    b = [a.b_iso for n, r in res.items() for a in r]
    row["mean_b"] = round(float(np.mean(b)), 2) if b else ""
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--glob"); ap.add_argument("--models", nargs="*")
    ap.add_argument("--tag", default=""); ap.add_argument("--out")
    a = ap.parse_args()

    _, ref_res = load_struct(CIF9KGG)
    ref_c1 = c1p(ref_res)
    cp = core_pairs()
    assert len(cp) == 260, len(cp)
    for c, k in cp:
        assert SEQ[c - 1] == ref_res[k].name.strip(), (c, k)

    if a.selftest:
        # 9KGG scored against itself, through the same code path, in 9KGG's own numbering
        r = score(CIF9KGG, ref_res, ref_c1, [(k, k) for _, k in cp])
        print("SELFTEST on 9KGG (construct indices replaced by 9KGG's own):")
        # NB r's bp_* keys are in CONSTRUCT numbering, so they are absent here by design;
        # the P1ext stem is checked directly against 9KGG's own numbering below.
        checks = [("core_rmsd == 0", abs(r["core_rmsd"]) < 1e-6)]
        # the G-site clauses in 9KGG's OWN numbering
        d = []
        for rn1, n1, a1, rn2, n2, a2, refv in [("G", 122, "N7", "G", 267, "N2", 2.750),
                                               ("G", 122, "O6", "G", 267, "N1", 3.139),
                                               ("C", 197, "N4", "G", 267, "O6", 3.221)]:
            v = float(np.linalg.norm(atom(ref_res, n1, a1) - atom(ref_res, n2, a2)))
            d.append((f"{n1}{a1}-{n2}{a2}", round(v, 3), refv, abs(v - refv) < 0.02))
            print(f"   {d[-1][0]:16s} {v:6.3f}  (expect {refv})  {'OK' if d[-1][3] else 'FAIL'}")
        pairs, mult = run_dssr(CIF9KGG)
        gs_exact = (122, 267) in pairs and "cHW" in pairs[(122, 267)][1] and "VI" in pairs[(122, 267)][0]
        gs_mult = any({122, 197, 267} <= m for m in mult)
        p1 = all("cWW" in pairs.get(k, ("", ""))[1] for k in [(1, 13), (2, 12), (3, 11)])
        checks += [("G-site 3 H-bonds match deposit", all(c[3] for c in d)),
                   ("G-site DSSR class 06-VI cHW on (122,267)", gs_exact),
                   ("G-site multiplet {122,197,267}", gs_mult),
                   ("P1ext 1:13 / 2:12 / 3:11 all cWW", p1)]
        bad = [n for n, ok in checks if not ok]
        for n, ok in checks:
            print(f"   {'OK  ' if ok else 'FAIL'} {n}")
        print("\nSELFTEST", "PASS" if not bad else f"FAIL: {bad}")
        return 0 if not bad else 1

    files = list(a.models or [])
    if a.glob:
        files += [f for f in globmod.glob(a.glob, recursive=True) if "fleet_top" not in f]
    files = sorted(set(files))
    if not files:
        raise SystemExit("no models matched")
    rows, errs = [], []
    for i, f in enumerate(files, 1):
        try:
            r = score(f, ref_res, ref_c1, cp)
            r["tag"] = a.tag
            rows.append(r)
        except Exception as e:                                   # a crash must be visible, not a False
            errs.append((f, repr(e)))
        if i % 25 == 0:
            print(f"  {i}/{len(files)}", flush=True)
    if not rows:
        raise SystemExit(f"every model failed; first error: {errs[0] if errs else '?'}")
    keys = list(rows[0].keys())
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}  ({len(rows)} rows, {len(errs)} errors)")
    for f, e in errs[:5]:
        print("  ERROR", f, e)
    return 0


if __name__ == "__main__":
    sys.exit(main())
