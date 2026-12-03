"""Classify each R2341 prediction's dot-bracket as 5-SL / 4-SL / partial / other by
the topology of its SLIII/SLIV span (R2341 pos ~58-112). Adds fold_class + the raw
pair counts to master_table.tsv.

5-SL  = SLIII and SLIV are separate local hairpins (linker ~76-83 not crossed).
4-SL  = SLIII+SLIV merged: cross-linker pairs join the SLIII zone to the SLIV zone.
"""
import csv
from pathlib import Path

EXP = Path("$NUCLEO_REPO/projects/CAMPAIGN")
MT = EXP / "master_table.tsv"

# R2341 1-based zones (from the 5-SL MFE: SLIII insert 27-44, linker 45-52, SLIV 53-81)
SL3 = (58, 75)        # SLIII
SL4 = (84, 112)       # SLIV
# (linker 76-83 sits between)

def parse_pairs(db):
    """Return list of (a,b) 1-based pairs; handles nested + pseudoknot brackets/letters."""
    pairs = []
    stacks = {}
    openers = "([{<" + "".join(chr(c) for c in range(ord("A"), ord("Z") + 1))
    closers = ")]}>" + "".join(chr(c) for c in range(ord("a"), ord("z") + 1))
    match = {c: o for o, c in zip(openers, closers)}
    for i, ch in enumerate(db):
        if ch in openers:
            stacks.setdefault(ch, []).append(i)
        elif ch in closers:
            o = match[ch]
            if stacks.get(o):
                j = stacks[o].pop()
                pairs.append((j + 1, i + 1))   # 1-based
    return pairs

def classify(db):
    pairs = parse_pairs(db)
    def inz(x, z): return z[0] <= x <= z[1]
    local3 = sum(1 for a, b in pairs if inz(a, SL3) and inz(b, SL3))
    local4 = sum(1 for a, b in pairs if inz(a, SL4) and inz(b, SL4))
    cross = sum(1 for a, b in pairs if inz(a, SL3) and inz(b, SL4))   # SLIII->SLIV across linker
    if cross >= 4:
        cls = "4SL_combined"
    elif local3 >= 3 and local4 >= 3 and cross <= 1:
        cls = "5SL_separate"
    elif (local3 >= 3) ^ (local4 >= 3):
        cls = "partial_1hairpin"
    else:
        cls = "other"
    return cls, local3, local4, cross

rows = list(csv.DictReader(open(MT), delimiter="\t"))
hdr = list(rows[0].keys())
# insert new cols just before dotbracket
newcols = ["fold_class", "n_slIII", "n_slIV", "n_cross"]
for c in newcols:
    if c in hdr: hdr.remove(c)
di = hdr.index("dotbracket")
hdr = hdr[:di] + newcols + hdr[di:]
for r in rows:
    cls, l3, l4, x = classify(r["dotbracket"])
    r["fold_class"], r["n_slIII"], r["n_slIV"], r["n_cross"] = cls, l3, l4, x

with MT.open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=hdr, delimiter="\t"); w.writeheader()
    for r in rows: w.writerow(r)

# ---- report ------------------------------------------------------------------
import statistics as st
from collections import Counter
print(f"classified {len(rows)} structures -> {MT}\n")
print(f"{'pool':<18}{'5SL':>6}{'4SL':>6}{'partial':>9}{'other':>7}")
for src in sorted(set(r["source"] for r in rows)):
    sub = [r for r in rows if r["source"] == src]
    c = Counter(r["fold_class"] for r in sub)
    print(f"{src:<18}{c['5SL_separate']:>6}{c['4SL_combined']:>6}{c['partial_1hairpin']:>9}{c['other']:>7}")
print(f"\n{'TOTAL':<18}", dict(Counter(r['fold_class'] for r in rows)))

# best candidates per class: low clash + (gpde low / plddt high)
print("\n=== 4SL candidates (the hedge we want) ===")
fours = [r for r in rows if r["fold_class"] == "4SL_combined"]
fours.sort(key=lambda r: float(r["clashscore"]) if r["clashscore"] not in ("", "nan") else 1e9)
for r in fours[:8]:
    print(f"  {r['source']:<16} tpl={r['template']:<10} seed={r['seed']} samp={r['sample']} "
          f"plddt={r['plddt']} gpde={r['gpde'] or '-'} clash={r['clashscore']} cross={r['n_cross']}")
print(f"  (total 4SL = {len(fours)})")
