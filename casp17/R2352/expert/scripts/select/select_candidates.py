#!/usr/bin/env python3
"""Select ~10 DIVERSE R2352 candidates for expert review from candidate_table.tsv.
Spans the hypothesis space the expert asked for: ITT near-9K9G models (clean, hole-free) + the decent native
baseline + corrected-conditioning variants. All picks require breaks==0. Within each arm, diversify by
(cell, seed). Writes picks.tsv (label, pool, cell, register, recep, path).
"""
import sys, csv, os
from collections import defaultdict

TSV = "$NUCLEO_REPO/projects/CAMPAIGN/candidate_table.tsv"
OUT = "$NUCLEO_REPO/projects/CAMPAIGN/picks.tsv"

rows = [r for r in csv.DictReader(open(TSV), delimiter="\t")]
for r in rows:
    r["register"] = float(r["register"]); r["recep"] = float(r["recep"]); r["breaks"] = int(r["breaks"])
clean = [r for r in rows if r["breaks"] == 0 and r["register"] == r["register"]]

def best_per_key(pool_rows, keyfn, n, regmax=99):
    """Lowest-register row per distinct key, then take the n best such reps."""
    by = {}
    for r in sorted(pool_rows, key=lambda r: r["register"]):
        k = keyfn(r)
        if k not in by and r["register"] <= regmax:
            by[k] = r
    return sorted(by.values(), key=lambda r: r["register"])[:n]

picks = []
# --- ITT arm: near-9K9G hero + method/sampling diversity (distinct candidate family) ---
itt = [r for r in clean if r["pool"] == "ITT" and "atomin" not in r["cell"]]   # seq-only ITT (atomin degenerates)
def itt_family(r):  # collapse step, keep base+lr
    c = r["cell"]
    return c.split("_seqonly")[0]
itt_picks = best_per_key(itt, itt_family, 3, regmax=1.5)
for i, r in enumerate(itt_picks):
    picks.append(("ITT_%d" % (i + 1), r))

# --- NATIVE arm: distinct conditioning cells (A1/A2/A3/A4...) ---
nat = [r for r in clean if r["pool"] == "NATIVE"]
nat_picks = best_per_key(nat, lambda r: r["cell"], 4, regmax=2.5)
for i, r in enumerate(nat_picks):
    picks.append(("NATIVE_%d" % (i + 1), r))

# --- PERM arm: corrected-conditioning variants (distinct cell) ---
perm = [r for r in clean if r["pool"] == "PERM"]
perm_picks = best_per_key(perm, lambda r: r["cell"], 3, regmax=2.5)
for i, r in enumerate(perm_picks):
    picks.append(("PERM_%d" % (i + 1), r))

with open(OUT, "w") as f:
    f.write("label\tpool\tcell\tseed\tsample\tregister\trecep\tpath\n")
    for label, r in picks:
        f.write(f"{label}\t{r['pool']}\t{r['cell']}\t{r['seed']}\t{r['sample']}\t{r['register']:.2f}\t{r['recep']:.2f}\t{r['path']}\n")
print(f"wrote {OUT} ({len(picks)} picks)")
print(f"{'label':10s}{'register':>9}{'recep':>7}  cell / seed / sample")
for label, r in picks:
    print(f"{label:10s}{r['register']:>9.2f}{r['recep']:>7.2f}  {r['cell']} / {r['seed']} / s{r['sample']}")
