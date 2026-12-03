#!/usr/bin/env python3
"""Score R2353 predictions vs the 3MXH Vc2 reference. Metrics (see screen_register):
  recep    : all-atom receptor RMSD to 3MXH after Kabsch on the receptor      [internal geometry]
  register : loop displacement after receptor superposition [the register signal; low=correct]
  inf      : DSSR-INF recall over the 8 3MXH receptor pairs                     [/8]
  dock     : of those, the 1 loop<->receptor docking pair DSSR calls            [/1]
  breaks   : O3'(i)-P(i+1) > 2.5 A backbone breaks
Writes a TSV (path + metrics) sorted by register. DSSR run isolated, one file at a time (looping artifact guard).
Usage: score_pool.py <out.tsv> <glob_or_file> [<glob_or_file> ...]
"""
import sys, os, glob, subprocess, tempfile, re, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import screen_register as S

DSSR = os.path.expanduser("x3dna-dssr")

def dssr_pairs(p):
    p = os.path.abspath(p)   # DSSR runs with cwd=tempdir, so a relative input path would not resolve
    d = tempfile.mkdtemp()
    out = subprocess.run([DSSR, f"-i={p}"], cwd=d, capture_output=True, text=True).stdout
    for f in glob.glob(d + "/dssr-*"):
        try: os.remove(f)
        except OSError: pass
    try: os.rmdir(d)
    except OSError: pass
    pairs = []; inb = False
    for ln in out.splitlines():
        if re.search(r"List of \d+ base pair", ln): inb = True; continue
        if inb:
            m = re.match(r'\s*\d+\s+(\S+)\s+(\S+)\s+', ln)
            if not m:
                if ln.strip() == "" and pairs: break
                continue
            try:
                a = int(re.search(r'(-?\d+)$', m.group(1).split('.')[1]).group(1))
                b = int(re.search(r'(-?\d+)$', m.group(2).split('.')[1]).group(1))
                pairs.append(tuple(sorted((a, b))))
            except Exception: pass
    return set(pairs)

def main():
    out_tsv = sys.argv[1]
    files = []
    for g in sys.argv[2:]:
        files += sorted(glob.glob(g)) if any(c in g for c in "*?[") else [g]
    rows = []
    for p in files:
        try:
            a = S.load_all(p); ah = a[a.element != "H"]
            rec = S.recep_rmsd(ah); reg = S.register_rmsd(ah); brk = S.breaks(ah)
            ps = dssr_pairs(p); time.sleep(0.6)
            inf = sum(1 for rp in S.REF_PAIRS if rp in ps)
            dock = sum(1 for rp in S.DOCK_PAIRS if rp in ps)
        except Exception as e:
            rec = reg = float("nan"); brk = -1; inf = dock = -1
        rows.append((p, rec, reg, inf, dock, brk))
    rows.sort(key=lambda r: (r[2] if r[2] == r[2] else 9e9))
    with open(out_tsv, "w") as f:
        f.write("recep\tregister\tinf\tdock\tbreaks\tpred\n")
        for p, rec, reg, inf, dock, brk in rows:
            f.write(f"{rec:.2f}\t{reg:.2f}\t{inf}/{len(S.REF_PAIRS)}\t{dock}/{len(S.DOCK_PAIRS)}\t{brk}\t{p}\n")
    print(f"wrote {out_tsv} ({len(rows)} preds)")
    print(f"{'recep':>6}{'register':>9}{'inf':>5}{'dock':>5}{'brk':>4}  pred")
    for p, rec, reg, inf, dock, brk in rows[:12]:
        print(f"{rec:>6.2f}{reg:>9.2f}{str(inf)+'/'+str(len(S.REF_PAIRS)):>5}{str(dock)+'/'+str(len(S.DOCK_PAIRS)):>5}{brk:>4}  {'/'.join(p.split('/')[-3:])}")

if __name__ == "__main__":
    main()
