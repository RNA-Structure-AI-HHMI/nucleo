#!/usr/bin/env python3
"""EXACT structural metrics for R2452 — no geometric proxies.

Division of authority:
  * DSSR is the authority for CLASSIFICATION — whether a base pair is canonical (Leontis-Westhof
    cWW), whether the L3 reverse wobble is a tWW, and whether an adenosine forms an A-minor motif
    (DSSR's own type-I/II/X detector, with the partner pair it names).
  * gemmi is used only for MEASURED interatomic distances (a measured distance is exact; a distance
    used as a stand-in for "is this a base pair" is a proxy, and is not used here).

What this replaces, and why (repo CLAUDE.md: EXACT METRIC, NO SHORTCUTS):
  - `catc_c1c1` (C1'-C1' between the catalytic C42 and G1) was a PROXY for the active site. It reads
    "in the 7.4-9.8 A reference range" on models whose actual catalytic H-bond is 6 A long. The exact
    quantity is the C42:N3 ... G1:O5' hydrogen bond, 2.67 A in 1DRZ and 2.83 A in 1CX0 (the two
    wild-type product structures).
  - `p11_n` / `cl_p*` unioned DSSR with an in-house "any base-polar contact < 3.4 A and C1'-C1' in
    [8.0,12.8]" test. That union accepts pairings DSSR does not call canonical. Here a pair counts
    only if DSSR classifies it cWW.
  - `aminor_a1/a2` measured the closest polar contact to the expected P3 partner. That is a distance,
    not a motif call, and it fired at ~100 % in every cell including the template-free arm. DSSR's
    A-minor detector is the exact call and it also names the partner pair, so a wrong-partner
    A-minor is caught.

Every detector RAISES on tool failure; a negative result is only trustworthy if DSSR demonstrably ran.

Usage:
  exact_metrics.py --pool pool.tsv --out exact_metrics.tsv [--workers N]
  exact_metrics.py <structure.pdb|cif> ...            # ad-hoc, R2452 numbering
  exact_metrics.py --preset hdv <ref.cif> ...         # reference validation (resnum = 100 + nt)
"""
import argparse
import csv
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed

import gemmi

DSSR_BIN = os.environ.get("DSSR_BIN") or "x3dna-dssr"
RNA = ("A", "C", "G", "U")

PRESETS = {
    # R2452 (brief.md 2.2)
    "r2452": dict(
        offset=0, nt1=1, cat_c=42,
        helices={"p1": [(1, 33), (2, 32), (3, 31), (4, 30), (5, 29), (6, 28)],
                 "p2": [(9, 51), (10, 50), (11, 49), (12, 48), (13, 47), (14, 46)],
                 "p3": [(15, 27), (16, 26), (17, 25)],
                 "p11": [(19, 35), (20, 34)]},
        tww=(18, 23),
        # adenosine -> the P3 pair DSSR must name as its A-minor partner
        aminor={44: (17, 25), 45: (16, 26)},
    ),
    # genomic HDV ribozyme, PDB resnum = 100 + ribozyme nt
    "hdv": dict(
        offset=100, nt1=1, cat_c=63,
        helices={"p1": [(1, 37), (2, 36), (3, 35), (4, 34), (5, 33), (6, 32), (7, 31)],
                 "p2": [(11, 72), (12, 71), (13, 70), (14, 69), (15, 68), (16, 67)],
                 "p3": [(17, 30), (18, 29), (19, 28)],
                 "p11": [(21, 39), (22, 38)]},
        tww=(20, 25),
        aminor={65: (19, 28), 66: (18, 29)},
    ),
}

# The base-pair line is:  "  1 A.G1   A.U33   G-U Wobble   28-XXVIII cWW  cW-W"
# The Leontis-Westhof class is the field AFTER the Saenger number, not before it, and the same
# leading-integer + two-residue shape also occurs in DSSR's multiplet/stacking sections. Both
# mistakes were made once and silently returned 0 formed pairs on structures that plainly have
# them, so: parse ONLY inside the "List of N base pairs" block, and anchor on the LW token.
PAIR_RE = re.compile(
    r"^\s*\d+\s+\S+\.([ACGU])(-?\d+)\s+\S+\.([ACGU])(-?\d+)\s+"      # index + the two residues
    r"\S+\s+\S+\s+"                                                   # bp name + Saenger-ish name
    r"\S+\s+"                                                         # Saenger number or n/a
    r"([ct.][WHSMm.+][WHSMm.+])(?=\s|$)")  # Leontis-Westhof class ("..." = unassigned, and it occurs).
# NB the lookahead, not \b: a class like "tW." ends in a non-word character, and \b never matches
# between "." and a space -- that silently dropped one real pair and tripped the completeness guard.
BP_START = re.compile(r"^List of (\d+) base pairs?")
AMIN_RE = re.compile(r"type=(I{1,2}|X)\s+A\|\S+\s+\S*?\.A(-?\d+)\|\S*?\.[ACGU](-?\d+),\S*?\.[ACGU](-?\d+)")
HELIX_RE = re.compile(r"^List of (\d+) helice")


def run_dssr(path, offset):
    """Returns (pairs, aminors, n_helix).
       pairs   : {(i,j) -> Leontis-Westhof class string}, i<j, ribozyme numbering
       aminors : {adenosine -> (type, (p1, p2))}
       Raises if DSSR produced no output."""
    with tempfile.TemporaryDirectory() as td:
        p = subprocess.run([DSSR_BIN, f"-i={os.path.abspath(path)}"],
                           cwd=td, capture_output=True, text=True, timeout=600)
    txt = p.stdout
    if not txt.strip():
        raise RuntimeError(f"DSSR produced no output for {path} (rc={p.returncode}): "
                           f"{p.stderr.strip()[:200]}")
    pairs, aminors, nhel = {}, {}, None
    in_bp, n_declared, seen_bp = False, None, 0
    for line in txt.splitlines():
        s = line.strip()
        m = BP_START.match(s)
        if m:
            in_bp, n_declared = True, int(m.group(1))
            continue
        if in_bp and s.startswith("****"):
            in_bp = False
        if in_bp:
            m = PAIR_RE.match(line)
            if m:
                i, j, lw = int(m.group(2)) - offset, int(m.group(4)) - offset, m.group(5)
                pairs.setdefault((min(i, j), max(i, j)), lw)
                seen_bp += 1
        m = AMIN_RE.search(line)
        if m:
            aminors[int(m.group(2)) - offset] = (m.group(1),
                                                 (int(m.group(3)) - offset, int(m.group(4)) - offset))
        m = HELIX_RE.match(s)
        if m:
            nhel = int(m.group(1))
    # A silently-empty parse must RAISE, not read as "no pairs formed".
    if n_declared is None:
        raise RuntimeError(f"DSSR output for {path} has no 'List of N base pairs' block")
    if seen_bp < n_declared:
        raise RuntimeError(f"parsed {seen_bp} of {n_declared} declared base pairs in {path} "
                           f"-- the pair-line format changed; refusing to report a partial count")
    return pairs, aminors, nhel


def chain_of(path):
    st = gemmi.read_structure(path)
    st.setup_entities()
    return max(st[0], key=lambda c: sum(1 for r in c if r.name.strip() in RNA))


def exact(path, preset="r2452"):
    cfg = PRESETS[preset]
    off = cfg["offset"]
    pairs, aminors, nhel = run_dssr(path, off)
    res = {r.seqid.num - off: r for r in chain_of(path) if r.name.strip() in RNA}
    out = {"n_helix": nhel}

    # --- helices: a pair counts ONLY if DSSR classifies it cWW ---
    for name, prs in cfg["helices"].items():
        formed = sum(1 for ij in prs if pairs.get((min(ij), max(ij)), "").startswith("cWW"))
        out[f"{name}_cww"] = formed
        out[f"{name}_of"] = len(prs)

    # --- L3 reverse wobble: DSSR must call it tWW ---
    ti, tj = cfg["tww"]
    out["tww_cls"] = pairs.get((min(ti, tj), max(ti, tj)), "")
    out["tww_ok"] = int(out["tww_cls"].startswith("tWW"))

    # --- A-minor: DSSR motif call AND the partner pair it names must be the expected P3 pair ---
    n_ok = 0
    detail = []
    for a, want in cfg["aminor"].items():
        got = aminors.get(a)
        if got and set(got[1]) == set(want):
            n_ok += 1
            detail.append(f"A{a}:type{got[0]}->{got[1][0]},{got[1][1]}")
        elif got:
            detail.append(f"A{a}:type{got[0]}->WRONG_PARTNER{got[1]}")
        else:
            detail.append(f"A{a}:none")
    out["aminor_ok"] = n_ok
    out["aminor_detail"] = ";".join(detail)

    # --- catalytic site: the EXACT hydrogen bond, measured ---
    cat, nt1 = cfg["cat_c"], cfg["nt1"]

    def atom(i, n):
        r = res.get(i)
        if not r:
            return None
        a = r.find_atom(n, "*")
        return a.pos if a else None

    n3 = atom(cat, "N3")
    o5 = atom(nt1, "O5'")
    out["cat_n3_o5p"] = round(n3.dist(o5), 2) if (n3 and o5) else None
    # 3.5 A is the standard N/O donor-acceptor hydrogen-bond cutoff (and the same cutoff the viz
    # verifier applies to a drawn dash). An earlier 3.4 was arbitrary and had a real cost: it
    # excluded a clash-free 3.43 A candidate and left only a clashscore-21 model in its cell.
    HB_CUTOFF = 3.5
    out["cat_hbond"] = int(out["cat_n3_o5p"] is not None and out["cat_n3_o5p"] <= HB_CUTOFF)
    # is the catalytic cytosine base-paired? in all 5 references it is NOT
    out["cat_paired"] = int(any(cat in ij for ij in pairs))
    # its nearest polar partner, measured
    best = None
    for an in ("N3", "N4", "O2"):
        p = atom(cat, an)
        if p is None:
            continue
        for k, r in res.items():
            if k == cat:
                continue
            for x in r:
                if x.element.name in ("N", "O"):
                    d = p.dist(x.pos)
                    if best is None or d < best[0]:
                        best = (d, f"C{cat}:{an}-{r.name}{k}:{x.name}")
    out["cat_nearest"] = f"{best[1]} {best[0]:.2f}" if best else ""

    # --- compactness (a measured geometric quantity, not a proxy for anything else) ---
    pts = [r.find_atom("C1'", "*").pos for r in res.values() if r.find_atom("C1'", "*")]
    n = len(pts)
    cx = sum(p.x for p in pts) / n
    cy = sum(p.y for p in pts) / n
    cz = sum(p.z for p in pts) / n
    rg = (sum((p.x - cx) ** 2 + (p.y - cy) ** 2 + (p.z - cz) ** 2 for p in pts) / n) ** 0.5
    out["n_res"] = n
    out["rg_ratio"] = round(rg / (5.5 * n ** (1 / 3)), 3)

    # --- the complete-fold call: every claimed element, by the exact metric ---
    out["fold_complete"] = int(
        out["p1_cww"] == out["p1_of"] and out["p2_cww"] == out["p2_of"]
        and out["p3_cww"] == out["p3_of"] and out["p11_cww"] == out["p11_of"]
        and out["tww_ok"] and out["aminor_ok"] == 2)
    return out


COLS = ["p1_cww", "p1_of", "p2_cww", "p2_of", "p3_cww", "p3_of", "p11_cww", "p11_of",
        "tww_ok", "tww_cls", "aminor_ok", "aminor_detail", "cat_n3_o5p", "cat_hbond",
        "cat_paired", "cat_nearest", "n_helix", "n_res", "rg_ratio", "fold_complete"]


def _one(args):
    pid, path, preset = args
    try:
        return pid, exact(path, preset), None
    except Exception as e:
        return pid, None, str(e)[:150]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool")
    ap.add_argument("--out")
    ap.add_argument("--preset", default="r2452", choices=list(PRESETS))
    ap.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 8))
    ap.add_argument("files", nargs="*")
    a = ap.parse_args()

    if a.files:
        for f in a.files:
            m = exact(f, a.preset)
            print(f"{os.path.basename(f):22s} " + "  ".join(
                f"{k}={m[k]}" for k in ("p1_cww", "p2_cww", "p3_cww", "p11_cww", "tww_ok",
                                        "aminor_ok", "cat_n3_o5p", "cat_paired", "fold_complete")))
            print(f"{'':22s} aminor: {m['aminor_detail']}   catC nearest: {m['cat_nearest']}")
        return

    rows = list(csv.DictReader(open(a.pool), delimiter="\t"))
    print(f"exact_metrics: {len(rows)} structures, preset={a.preset}", flush=True)
    jobs = [(r["pred_id"], r["pdb_path"], a.preset) for r in rows]
    res, errs = {}, 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(_one, j) for j in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            pid, m, err = fu.result()
            if err:
                errs += 1
                res[pid] = {"error": err}
            else:
                res[pid] = m
            if i % 200 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["pred_id"] + COLS + ["error"])
        for r in rows:
            m = res.get(r["pred_id"], {})
            w.writerow([r["pred_id"]] + [m.get(c, "") for c in COLS] + [m.get("error", "")])
    print(f"wrote {a.out}  ({errs} detector errors)")
    if errs:
        print("  !! detector errors present -- negative results on those rows are NOT trustworthy")


if __name__ == "__main__":
    main()
