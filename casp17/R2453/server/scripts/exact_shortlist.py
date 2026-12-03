#!/usr/bin/env python3
"""Exact Phenix clashscore on a confidence-ranked SHORTLIST, so selection sees the real number.

Why a shortlist. The gate must be applied to the coordinates that ship, which means every candidate
needs its exact clashscore -- but Phenix costs ~7 s/model and the pool has ~9,200 variants. A
heavy-atom vdW-overlap proxy was tried and is NOT sufficient: it correlates r = 0.883 with Phenix but
Phenix is H-INCLUSIVE (Reduce adds hydrogens first), so a model can have almost no heavy-atom overlap
and still score 72. Two picks slipped through on the proxy.

So: rank the admissible representatives by confidence, take the top N per target, and measure the
EXACT clashscore for every admissible variant of those. Selection then runs on exact numbers.
This is "relax a superset and select from the relaxed superset", done with the real metric.
"""
from __future__ import annotations
import argparse, csv, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
PHENIX = "$PHENIX_HOME/bin/phenix.clashscore"
KEY = ("target", "spec", "arm", "cell", "seed", "sample")


def num(x, d=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return d


def admissible(r):
    return (not r.get("detector_error") and r.get("n_tetrads") == "3"
            and r.get("hoogsteen_total") == "24" and num(r.get("n_inverted_ribose"), 0) == 0)


def area3(r):
    a = (r.get("area") or "").split(";")
    return num(a[-1]) if a and a[-1] else None


def phenix(p):
    try:
        out = subprocess.run([PHENIX, str(p)], capture_output=True, text=True, timeout=600).stdout
        m = re.findall(r"clashscore\s*=\s*([0-9.]+)", out)
        return float(m[-1]) if m else None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=80)
    ap.add_argument("--per-cell", type=int, default=5)
    ap.add_argument("--clash-target", type=float, default=2.0)
    ap.add_argument("--out", default="scored_exact.tsv")
    a = ap.parse_args()

    allv = []
    for f in ("scored.tsv", "research/scored_relax100.tsv", "research/scored_relax500.tsv"):
        for r in csv.DictReader(open(PROJ / f), delimiter="\t"):
            r.setdefault("variant", "raw")
            allv.append(r)
    groups = {}
    for r in allv:
        groups.setdefault(tuple(r[k] for k in KEY), []).append(r)

    # shortlist: predictions with >=1 admissible variant, ranked by confidence, top N per target
    cands, allpred = [], []
    for k, rows in groups.items():
        adm = [r for r in rows if admissible(r)]
        raw = next((r for r in rows if r["variant"] == "raw"), rows[0])
        entry = (k[0], num(raw.get("plddt"), 0), raw, adm or rows)
        allpred.append(entry)
        if adm:
            cands.append(entry)
    # ALWAYS include the frozen-policy BASE members, whatever their confidence rank -- BASE must
    # be measured with the same exact metric as EXPERT or the two are not comparable.
    forced = set()
    for t in ("R2454", "R2453"):
        man = (PROJ / "pool" / f"calibrated_20260424_re0512_msa_both__{t}_regA" / t
               / "fleet_top_5_by_plddt" / "manifest.tsv")
        if man.exists():
            for m in csv.DictReader(open(man), delimiter="\t"):
                forced.add((t, m["ckpt_id"], str(m["seed"]), str(m["sample_idx"])))
    # STRATIFY BY CELL, do not truncate globally by confidence. A global top-N starves the
    # low-confidence CELLS entirely, and the free-protected selection needs every cell represented
    # (a global cut left R2453 with zero template-free candidates and forced three backfills from
    # one cell). Top `per_cell` per (target, cell) instead.
    short, seen = [], set()
    for t in ("R2454", "R2453"):
        bycell = {}
        for c in cands:
            if c[0] != t:
                continue
            bycell.setdefault(c[2]["cell"], []).append(c)
        sub = []
        for cell, lst in bycell.items():
            sub += sorted(lst, key=lambda c: -c[1])[:a.per_cell]
        for c in sub:
            seen.add((c[0], c[2]["cell"], str(c[2]["seed"]), str(c[2]["sample"])))
        extra = [c for c in allpred if c[0] == t
                 and (c[0], c[2]["cell"], str(c[2]["seed"]), str(c[2]["sample"])) in forced
                 and (c[0], c[2]["cell"], str(c[2]["seed"]), str(c[2]["sample"])) not in seen]
        if extra:
            print(f"[shortlist] {t}: +{len(extra)} forced frozen-BASE member(s)")
        sub = sub + extra
        short += sub
        print(f"[shortlist] {t}: {len([c for c in cands if c[0]==t])} admissible predictions "
              f"-> top {len(sub)} by pLDDT ({sub[-1][1]:.1f}-{sub[0][1]:.1f})")

    jobs = [(i, v) for i, (_, _, _, adm) in enumerate(short) for v in adm]
    print(f"[phenix] measuring {len(jobs)} variants exactly ...")
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = {ex.submit(phenix, j[1]["file"]): j for j in jobs}
        for n, f in enumerate(as_completed(futs), 1):
            futs[f][1]["phenix"] = f.result()
            if n % 60 == 0:
                print(f"  {n}/{len(jobs)}")

    out = []
    stats = {}
    for t, conf, raw, adm in short:
        ra3 = area3(raw)
        clean = [r for r in adm if (r.get("phenix") is not None
                                    and float(r["phenix"]) <= a.clash_target)]
        pool_ = clean or adm
        if clean:
            best = min(pool_, key=lambda r: (abs((area3(r) or 0) - (ra3 or area3(r) or 0)),
                                             float(r["phenix"])))
        else:
            best = min(pool_, key=lambda r: (float(r["phenix"]) if r.get("phenix") is not None else 1e9))
        for fld in ("plddt", "gpde", "ptm", "ranking_score"):
            if raw.get(fld):
                best[fld] = raw[fld]
        best["chosen_variant"] = best["variant"]
        best["clashscore_exact"] = best.get("phenix")
        best["n_clean_variants"] = len(clean)
        out.append(best)
        stats[best["variant"]] = stats.get(best["variant"], 0) + 1

    keys = []
    for r in out:
        for k in r:
            if k not in keys:
                keys.append(k)
    dst = PROJ / a.out
    with open(dst, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, delimiter="\t", restval="")
        w.writeheader(); w.writerows(out)

    ok = [r for r in out if r.get("clashscore_exact") is not None
          and float(r["clashscore_exact"]) <= a.clash_target]
    print(f"\n[exact] {len(out)} shortlisted predictions; chosen variant {stats}")
    print(f"  clash-clean (Phenix <= {a.clash_target}): {len(ok)}/{len(out)}")
    for t in ("R2454", "R2453"):
        s = [r for r in out if r["target"] == t]
        o = [r for r in s if r.get("clashscore_exact") is not None
             and float(r["clashscore_exact"]) <= a.clash_target]
        print(f"    {t}: {len(o)}/{len(s)} clash-clean and gate-passing")
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
