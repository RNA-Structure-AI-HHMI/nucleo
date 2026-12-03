"""DSSR + base-pair-F1 fold classification + Phenix clash + AF3 confidence for the
5 AlphaFold3 R2341 models. Requires x3dna-dssr, phenix.clashscore on PATH; RNA importable."""
import json, subprocess, tempfile, os, glob, sys
from pathlib import Path
sys.path.insert(0, "$RNAVIZ_PATH")
import RNA

EXP = Path("$NUCLEO_REPO/projects/CAMPAIGN")
AF3 = Path("$NUCLEO_REPO/projects/CAMPAIGN/other_methods/alphafold_r2341")
DSSR = "x3dna-dssr"
PROJ = json.load(open(EXP / "sequence_analysis/rfam_projection.json"))
INSERT = PROJ["insert"]; OFF = 30

def parse_pairs(db):
    pairs, st = [], {}
    op = "([{<" + "".join(chr(c) for c in range(65, 91)); cl = ")]}>" + "".join(chr(c) for c in range(97, 123))
    m = {c: o for o, c in zip(op, cl)}
    for i, ch in enumerate(db):
        if ch in op: st.setdefault(ch, []).append(i)
        elif ch in cl and st.get(m[ch]): pairs.append((st[m[ch]].pop() + 1, i + 1))
    return pairs

def comp(x, y): return (x + y) in ("AU", "UA", "GC", "CG", "GU", "UG")
def combined(s):
    L = len(s); d = ["."] * L; i, j = 0, L - 1
    while i < j - 3:
        if comp(s[i], s[j]): d[i] = "("; d[j] = ")"; i += 1; j -= 1
        elif comp(s[i + 1], s[j]): i += 1
        elif comp(s[i], s[j - 1]): j -= 1
        else: i += 1; j -= 1
    return "".join(d)
INS_MFE = RNA.fold(INSERT)[0]
a, b = 27, 81; ch = combined(INSERT[a:b + 1]); fl = list(INS_MFE)
for k in range(a, b + 1): fl[k] = ch[k - a]
INS_4SL = "".join(fl)
ref = lambda db: {(OFF + p, OFF + q) for p, q in parse_pairs(db)}
REF5, REF4 = ref(INS_MFE), ref(INS_4SL)
def f1(pred, R, lo, hi):
    sc = lambda s: {(p, q) for p, q in s if lo <= p <= hi and lo <= q <= hi}
    P, Rr = sc(pred), sc(R)
    if not Rr or not P: return 0.0
    tp = len(P & Rr); pr, rc = tp / len(P), tp / len(Rr)
    return 0.0 if pr + rc == 0 else 2 * pr * rc / (pr + rc)

def dssr_db(cif):
    t = tempfile.mkdtemp()
    subprocess.run([DSSR, f"-i={cif}", "--output=o.txt"], cwd=t, capture_output=True, text=True, timeout=120)
    p = os.path.join(t, "dssr-2ndstrs.dbn")
    if os.path.exists(p):
        body = [l.strip() for l in open(p) if l.strip() and not l.startswith(">")]
        if len(body) >= 2: return body[1]
    return ""

def clash(cif):
    t = tempfile.mkdtemp()
    r = subprocess.run(["phenix.clashscore", f"model={cif}", "json=True", "keep_hydrogens=False", "do_flips=False"],
                       cwd=t, capture_output=True, text=True, timeout=240)
    s = r.stdout; i = s.find("{")
    if i < 0: return float("nan"), -1
    try:
        obj = json.loads(s[i:s.rfind("}") + 1]); sr = next(iter(obj.get("summary_results", {}).values()), {})
        return sr.get("clashscore", float("nan")), sr.get("num_clashes", -1)
    except Exception: return float("nan"), -1

print(f"{'model':<8}{'fold':<8}{'f1_5sl_reg':>11}{'f1_4sl_reg':>11}{'f1_insert':>10}{'clash':>8}{'nclash':>7}{'AF3_rank':>9}{'AF3_pTM':>8}{'plddt':>7}")
rows = []
for i in range(5):
    cif = AF3 / f"fold_r2341_model_{i}.cif"
    db = dssr_db(str(cif)); pred = set(parse_pairs(db))
    f5r, f4r = f1(pred, REF5, 58, 112), f1(pred, REF4, 58, 112)
    f5i = f1(pred, REF5, 31, 149)
    fold = "poor" if max(f5r, f4r) < 0.2 else ("5SL" if f5r >= f4r + 0.05 else ("4SL" if f4r >= f5r + 0.05 else "ambig"))
    cs, nc = clash(str(cif))
    sc = json.load(open(AF3 / f"fold_r2341_summary_confidences_{i}.json"))
    fd = json.load(open(AF3 / f"fold_r2341_full_data_{i}.json"))
    plddt = sum(fd["atom_plddts"]) / len(fd["atom_plddts"]) if "atom_plddts" in fd else float("nan")
    print(f"model_{i:<2}{fold:<8}{f5r:>11.3f}{f4r:>11.3f}{f5i:>10.3f}{cs:>8.1f}{nc:>7}{sc.get('ranking_score',float('nan')):>9.3f}{sc.get('ptm',float('nan')):>8.2f}{plddt:>7.1f}")
    rows.append((i, fold, f5r, f4r, f5i, cs, nc, db))
with (EXP / "other_methods_af3.tsv").open("w") as fh:
    fh.write("model\tfold_f1\tf1_5sl_reg\tf1_4sl_reg\tf1_5sl_insert\tclashscore\tnum_clashes\tdotbracket\n")
    for i, fold, f5r, f4r, f5i, cs, nc, db in rows:
        fh.write(f"af3_model_{i}\t{fold}\t{f5r:.3f}\t{f4r:.3f}\t{f5i:.3f}\t{cs}\t{nc}\t{db}\n")
print(f"\n[OK] wrote {EXP/'other_methods_af3.tsv'}")
