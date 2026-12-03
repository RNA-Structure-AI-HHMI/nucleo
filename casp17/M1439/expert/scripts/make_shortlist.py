#!/usr/bin/env python
"""Build pool_shortlist.tsv from the exact (DSSR-on) pool scores.

Gate  : C_core_pass (C_core_rmsd <= 2.5) AND C_p1_intact  -- CRITERIA.md bundle rule 2.
Keep  : gate AND at least one criterion feature (A / B / D_both).
Sort  : `useful` (transparent weighted sum, printed as a column), ties -> lower C_core_rmsd.
Every exact column from the scorer is carried through unchanged.
"""
import csv
import sys

SRC = "tier2_full.tsv"
OUT = ("$NUCLEO_REPO/projects/CAMPAIGN/"
       "iterations/iter04_expert_r2/work/score/pool_shortlist.tsv")

W = [("B_pass", 120), ("A_dssr", 100), ("B_pass_soft", 70), ("A_pass", 60),
     ("B_stack", 30), ("A_pass_ours", 20), ("A_pass_literal307", 8),
     ("D_both_c5", 10), ("D_p91_c5", 5), ("D_p61_c5", 5), ("D_r261", 3),
     ("D_k269", 1)]
FEATURES = ["A_pass", "A_dssr", "A_pass_ours", "B_pass", "B_pass_soft", "B_stack",
            "D_both_c5"]


def b(r, k):
    return r.get(k) == "1"


def main():
    rows = list(csv.DictReader(open(SRC), delimiter="\t"))
    cols = list(rows[0].keys())
    err = [r for r in rows if r.get("error", "NA") != "NA"]
    gate = [r for r in rows if b(r, "C_core_pass") and b(r, "C_p1_intact")]
    keep = [r for r in gate if any(b(r, f) for f in FEATURES)]
    for r in keep:
        r["useful"] = str(sum(w for k, w in W if b(r, k)))
    keep.sort(key=lambda r: (-int(r["useful"]), float(r["C_core_rmsd"])))
    out_cols = ["useful"] + cols
    with open(OUT, "w") as fh:
        fh.write("\t".join(out_cols) + "\n")
        for r in keep:
            fh.write("\t".join(r.get(c, "NA") for c in out_cols) + "\n")

    def n(k):
        return sum(1 for r in rows if b(r, k))

    print(f"scored={len(rows)} errors={len(err)}")
    for k in ["A_pass", "A_dssr", "A_dssr_headline", "A_dssr_ours", "A_pass_ours",
              "A_pass_literal307", "B_stack", "B_stack_dssr", "B_stack_geom",
              "B_a153", "B_a152", "B_pass", "B_pass_soft", "B_amini_p4",
              "C_core_pass", "C_p1_intact", "C_p1_intact_reg",
              "D_p91", "D_p61", "D_both", "D_p91_c5", "D_p61_c5", "D_both_c5",
              "D_r261", "D_k269"]:
        print(f"  {k:22s} all={n(k):5d}  core+P1={sum(1 for r in gate if b(r,k)):5d}")
    print(f"gate(core+P1)={len(gate)}  shortlist={len(keep)}")
    print(f"A_pass&B_pass all={sum(1 for r in rows if b(r,'A_pass') and b(r,'B_pass'))}"
          f"  A&Bsoft all={sum(1 for r in rows if b(r,'A_pass') and b(r,'B_pass_soft'))}"
          f"  Adssr|Apass & core+P1="
          f"{sum(1 for r in gate if b(r,'A_pass') or b(r,'A_dssr'))}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
