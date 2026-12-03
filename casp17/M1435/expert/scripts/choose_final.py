#!/usr/bin/env python3
"""Pick the final M1435 bundle from POST-RELAX coordinates.

Selecting on raw predictions and relaxing afterwards is how the shipped bundle ended
up with a broken C+*G-C triple: the filter was measured on coordinates that were not
the ones delivered. Doing it in the other order caught a second instance -- the
top-ranked raw candidate carries a marginal Watson-Crick pair (A36-U9 at 3.29 A) that
the minimizer pulls apart to 7.0 A, taking the neighbouring base triple 43 deg out of
plane with it. Nothing about the raw model shows that; only the relaxed one does.

So every gate here is re-measured on the relaxed file:
  wc_ok        Watson-Crick pairs of the 18-pair duplex clause still made (<= 3.5 A on
               both canonical H-bonds). scorer_spec.json gates at >= 16/18.
  ua_ok        of the 9 U*A-U Hoogsteen triples, how many survive (<= 3.5 A mean)
  cgc_ok       the C12(B)+ . G37(C) - C8(C) Hoogsteen still made (<= 3.3 A both)
  n_struct     polar protein->nucleobase contacts to the Mut3 site from a structured
               RNA-binding region -- the expert's requirement, on the shipped coords
  max_coplanar worst base-triple plane angle (exact full-base fit, from qc_bundle.py)
  clashscore   Phenix

Then the same diverse cover over docking modes as scripts/select_cgc.py.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "analysis"))
from cgc_triple import read_pdb, d  # noqa: E402
from screen_pool_cgc import screen  # noqa: E402
from select_cgc import STRUCTURED, _region, readout_residues, TRIPLE_PROPER  # noqa: E402

# the 18 WC/wobble pairs, verbatim from scorer_spec.json clause "duplex"
DUPLEX = [(("B", 2), ("C", 20)), (("B", 3), ("C", 19)), (("B", 4), ("C", 18)),
          (("B", 5), ("C", 17)), (("B", 6), ("C", 16)), (("B", 17), ("C", 2)),
          (("B", 18), ("C", 1)), (("C", 3), ("C", 42)), (("C", 4), ("C", 41)),
          (("C", 5), ("C", 40)), (("C", 6), ("C", 39)), (("C", 7), ("C", 38)),
          (("C", 8), ("C", 37)), (("C", 9), ("C", 36)), (("C", 10), ("C", 35)),
          (("C", 11), ("C", 34)), (("C", 12), ("C", 33)), (("C", 13), ("C", 32))]
# third strand (chain B) -> purine partner (chain C); B12/C37 is the C+*G-C
UA_TRIPLES = [(7, 32), (8, 33), (9, 34), (10, 35), (11, 36),
              (13, 39), (14, 40), (15, 41), (16, 42)]
WC_HB = {("G", "C"): [("N1", "N3"), ("O6", "N4"), ("N2", "O2")],
         ("A", "U"): [("N1", "N3"), ("N6", "O4")],
         ("G", "U"): [("O6", "N3"), ("N1", "O2")]}


def wc_made(res, p, q, cut=3.5):
    if p not in res or q not in res:
        return False
    (pn, pa), (qn, qa) = res[p], res[q]
    hb = WC_HB.get((pn, qn)) or [(b, a) for a, b in WC_HB.get((qn, pn), [])]
    if not hb:
        return False
    ds = [d(pa[x], qa[y]) for x, y in hb if x in pa and y in qa]
    return bool(ds) and max(ds) <= cut


def hoog(res, b, c):
    if ("B", b) not in res or ("C", c) not in res:
        return None
    (bn, ba), (cn, ca) = res[("B", b)], res[("C", c)]
    if bn == "U" and cn == "A":
        return (d(ba["N3"], ca["N7"]) + d(ba["O4"], ca["N6"])) / 2
    if bn == "C" and cn == "G":
        return (d(ba["N3"], ca["N7"]) + d(ba["N4"], ca["O6"])) / 2
    return None


def measure(pdb):
    r0 = read_pdb(pdb)
    res = {k: (v["name"], v["atoms"]) for k, v in r0.items()}
    out = {"wc_ok": sum(wc_made(res, p, q) for p, q in DUPLEX),
           "ua_ok": sum(1 for b, c in UA_TRIPLES
                        if (h := hoog(res, b, c)) is not None and h <= 3.5)}
    s = screen(pdb)
    out["cgc_N3_N7"] = round(s["cgc_N3_N7"], 2)
    out["cgc_N4_O6"] = round(s["cgc_N4_O6"], 2)
    out["cgc_ok"] = s["cgc_formed"]
    rr = readout_residues(s)
    out["n_struct"] = sum(1 for x in rr if _region(x) in STRUCTURED)
    out["n_struct_triple"] = sum(1 for x in readout_residues(s, TRIPLE_PROPER)
                                 if _region(x) in STRUCTURED)
    out["readout_res"] = ";".join(str(x) for x in rr)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--relaxed", type=Path, required=True)
    ap.add_argument("--shortlist", type=Path, required=True, help="shortlist.tsv with km_mode")
    ap.add_argument("--qc", type=Path, help="qc_bundle.py tsv (clashscore + coplanarity)")
    ap.add_argument("--raw", type=Path, required=True, help="raw shortlist dir, for the CASP build")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--min-wc", type=int, default=16)
    ap.add_argument("--min-ua", type=int, default=7)
    ap.add_argument("--max-coplanar", type=float, default=35.0)
    ap.add_argument("--max-clash", type=float, default=10.0,
                    help="Phenix clashscore ceiling. Not the CASP threshold (30) -- this "
                         "catches a relax that only PARTIALLY minimized: those come out at "
                         "40-66 while every real one is under 4.")
    a = ap.parse_args()

    meta = pd.read_csv(a.shortlist, sep="\t").rename(columns={"cand": "model"})
    rows = []
    for pdb in sorted(a.relaxed.glob("rank_*.pdb")):
        rows.append({"model": pdb.stem, **measure(str(pdb))})
    meta = meta.drop(columns=[c for c in ("n_struct", "n_struct_triple",
                                          "cgc_N3_N7", "cgc_N4_O6") if c in meta])
    df = pd.DataFrame(rows).merge(meta, on="model", how="left")
    if a.qc and a.qc.exists():
        q = pd.read_csv(a.qc, sep="\t").rename(columns={"model": "model"})
        df = df.merge(q[["model", "clashscore", "max_coplanar_deg", "worst_triples"]],
                      on="model", how="left")
    else:
        df["clashscore"], df["max_coplanar_deg"], df["worst_triples"] = np.nan, np.nan, ""

    ok = df[(df.wc_ok >= a.min_wc) & (df.ua_ok >= a.min_ua) & (df.cgc_ok == 1)
            & (df.n_struct > 0)]
    if "max_coplanar_deg" in ok and ok.max_coplanar_deg.notna().any():
        ok = ok[ok.max_coplanar_deg.isna() | (ok.max_coplanar_deg <= a.max_coplanar)]
    if "clashscore" in ok and ok.clashscore.notna().any():
        ok = ok[ok.clashscore.isna() | (ok.clashscore <= a.max_clash)]
    print(f"shortlist {len(df)} -> post-relax gate {len(ok)}  "
          f"(wc>={a.min_wc}, ua>={a.min_ua}, C+*G-C made, structured readout, "
          f"coplanar<={a.max_coplanar}deg)")
    rejected = df[~df.model.isin(ok.model)]
    if len(rejected):
        print("  rejected on the RELAXED coordinates:")
        for _, r in rejected.iterrows():
            why = []
            if r.wc_ok < a.min_wc:
                why.append(f"wc {int(r.wc_ok)}/18")
            if r.ua_ok < a.min_ua:
                why.append(f"UA {int(r.ua_ok)}/9")
            if not r.cgc_ok:
                why.append(f"C+*G-C {r.cgc_N3_N7}/{r.cgc_N4_O6}")
            if r.n_struct == 0:
                why.append("no structured readout")
            if pd.notna(r.get("max_coplanar_deg")) and r.max_coplanar_deg > a.max_coplanar:
                why.append(f"coplanar {r.max_coplanar_deg}deg ({r.get('worst_triples')})")
            if pd.notna(r.get("clashscore")) and r.clashscore > a.max_clash:
                why.append(f"clashscore {r.clashscore} (relax did not complete)")
            print(f"    {r.model} mode {r.km_mode}: {', '.join(why)}")

    order, asc = ["n_struct_triple", "n_struct", "ipde"], [False, False, True]
    ok = ok.sort_values(order, ascending=asc)
    picks = ok.groupby("km_mode", as_index=False).first().sort_values(order, ascending=asc)
    picks = picks.head(a.n)
    # A docking mode can lose every candidate to the post-relax gate, which would leave
    # the bundle short. Top up with the next-best survivors (mode may then repeat) rather
    # than ship fewer than n or relax the gate.
    if len(picks) < a.n:
        extra = ok[~ok.model.isin(picks.model)].head(a.n - len(picks))
        if len(extra):
            print(f"   only {len(picks)} modes survived; topping up with "
                  f"{list(extra.model)} (mode repeats)")
        picks = pd.concat([picks, extra], ignore_index=True).sort_values(order, ascending=asc)

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "raw").mkdir(exist_ok=True)
    (a.out / "relaxed").mkdir(exist_ok=True)
    man = []
    for i, (_, r) in enumerate(picks.iterrows(), 1):
        shutil.copy(a.relaxed / f"{r['model']}.pdb", a.out / "relaxed" / f"rank_{i:02d}.pdb")
        shutil.copy(a.raw / f"{r['model']}.pdb", a.out / "raw" / f"rank_{i:02d}.pdb")
        man.append({"rank": i, **r.to_dict()})
    out = pd.DataFrame(man)
    out.to_csv(a.out / "manifest.tsv", sep="\t", index=False)
    cols = ["rank", "km_mode", "wc_ok", "ua_ok", "cgc_N3_N7", "cgc_N4_O6",
            "n_struct_triple", "n_struct", "clashscore", "max_coplanar_deg", "readout_res"]
    print("\nFINAL (all numbers measured on the relaxed coordinates that ship):")
    print(out[[c for c in cols if c in out]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
