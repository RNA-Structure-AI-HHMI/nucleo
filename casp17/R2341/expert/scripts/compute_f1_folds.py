"""Classify each prediction by base-pair F1 against the two reference 2D structures
(5-SL = ViennaRNA MFE of the insert; 4-SL = combined SL III/IV model). Adds F1 cols
to master_table.tsv and cross-checks against the zone-heuristic fold_class.

For each prediction we compute base-pair F1 vs each reference, in two scopes:
  - region  : SLIII/SLIV span (R2341 58-112) where 5-SL & 4-SL DIFFER -> the discriminator
  - insert  : whole RRE insert (R2341 31-149)                         -> overall fold quality
F1 = 2*P*R/(P+R), P=TP/|pred|, R=TP/|ref|, over pairs with BOTH ends in scope.
"""
import csv, json, sys
from pathlib import Path
sys.path.insert(0, "$RNAVIZ_PATH")
import RNA

EXP = Path("$NUCLEO_REPO/projects/CAMPAIGN")
MT = EXP / "master_table.tsv"
PROJ = json.load(open(EXP / "sequence_analysis/rfam_projection.json"))
INSERT = PROJ["insert"]                          # 119 nt, R2341 pos 31-149
OFF = 30                                          # insert 1-based pos m -> R2341 pos OFF+m

def parse_pairs(db):
    pairs, stacks = [], {}
    openers = "([{<" + "".join(chr(c) for c in range(65, 91))
    closers = ")]}>" + "".join(chr(c) for c in range(97, 123))
    match = {c: o for o, c in zip(openers, closers)}
    for i, ch in enumerate(db):
        if ch in openers: stacks.setdefault(ch, []).append(i)
        elif ch in closers and stacks.get(match[ch]):
            j = stacks[match[ch]].pop(); pairs.append((j + 1, i + 1))   # 1-based
    return pairs

# ---- references in R2341 coordinates ----------------------------------------
INS_MFE = RNA.fold(INSERT)[0]                    # 5-SL
# 4-SL: merge SLIII+linker+SLIV (insert idx 27-81) into one hairpin
def comp(x, y): return (x + y) in ("AU", "UA", "GC", "CG", "GU", "UG")
def combined(s):
    L = len(s); d = ["."] * L; i, j = 0, L - 1
    while i < j - 3:
        if comp(s[i], s[j]): d[i] = "("; d[j] = ")"; i += 1; j -= 1
        elif comp(s[i + 1], s[j]): i += 1
        elif comp(s[i], s[j - 1]): j -= 1
        else: i += 1; j -= 1
    return "".join(d)
a, b = 27, 81
ch = combined(INSERT[a:b + 1]); full = list(INS_MFE)
for k in range(a, b + 1): full[k] = ch[k - a]
INS_4SL = "".join(full)

def ref_pairs(db):  # insert dotbracket -> R2341-coord pair set
    return {(OFF + m, OFF + n) for (m, n) in parse_pairs(db)}
REF5, REF4 = ref_pairs(INS_MFE), ref_pairs(INS_4SL)

def f1(pred, ref, lo, hi):
    inscope = lambda s: {(p, q) for (p, q) in s if lo <= p <= hi and lo <= q <= hi}
    P, R = inscope(pred), inscope(ref)
    if not R: return 0.0
    tp = len(P & R)
    if not P: return 0.0
    prec, rec = tp / len(P), tp / len(R)
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)

rows = list(csv.DictReader(open(MT), delimiter="\t"))
for r in rows:
    pred = set(parse_pairs(r["dotbracket"]))
    f5r, f4r = f1(pred, REF5, 58, 112), f1(pred, REF4, 58, 112)   # discriminating region
    f5i = f1(pred, REF5, 31, 149)                                  # whole-insert quality vs 5-SL
    if max(f5r, f4r) < 0.2: cls = "poor"
    elif f5r >= f4r + 0.05: cls = "5SL"
    elif f4r >= f5r + 0.05: cls = "4SL"
    else: cls = "ambiguous"
    r["f1_5sl_reg"], r["f1_4sl_reg"], r["f1_5sl_insert"], r["fold_f1"] = (
        f"{f5r:.3f}", f"{f4r:.3f}", f"{f5i:.3f}", cls)

hdr = list(rows[0].keys())
for c in ["f1_5sl_reg", "f1_4sl_reg", "f1_5sl_insert", "fold_f1"]:
    if c in hdr: hdr.remove(c)
di = hdr.index("dotbracket"); hdr = hdr[:di] + ["f1_5sl_reg", "f1_4sl_reg", "f1_5sl_insert", "fold_f1"] + hdr[di:]
with MT.open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=hdr, delimiter="\t"); w.writeheader()
    for r in rows: w.writerow(r)

# ---- report + agreement with zone heuristic ---------------------------------
from collections import Counter
import statistics as st
print(f"refs: 5-SL bp(region 58-112)={len([1 for p,q in REF5 if 58<=p<=112 and 58<=q<=112])}  "
      f"4-SL bp(region)={len([1 for p,q in REF4 if 58<=p<=112 and 58<=q<=112])}\n")
print(f"{'pool':<18}{'5SL':>6}{'4SL':>6}{'ambig':>7}{'poor':>6}  median f1_5sl_insert")
for src in sorted(set(r["source"] for r in rows)):
    sub = [r for r in rows if r["source"] == src]; c = Counter(r["fold_f1"] for r in sub)
    med = st.median(float(r["f1_5sl_insert"]) for r in sub)
    print(f"{src:<18}{c['5SL']:>6}{c['4SL']:>6}{c['ambiguous']:>7}{c['poor']:>6}     {med:.3f}")
print("\nagreement F1-class vs zone-heuristic fold_class:")
agree = Counter((r["fold_f1"], r["fold_class"]) for r in rows)
for k, v in sorted(agree.items(), key=lambda x: -x[1]): print(f"  F1={k[0]:<10} zone={k[1]:<18} {v}")
