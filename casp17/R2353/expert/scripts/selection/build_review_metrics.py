#!/usr/bin/env python3
"""Build review/REVIEW_METRICS.tsv for the 10 R2353 picks (RELAXED), for the expert package.
Per pick: register & recep & INF & breaks (on the relaxed+restored model), gPDE/pLDDT (from the raw
prediction's summary_confidence JSON), and global C1' RMSD to the ITT hero (ITT_1) for the diversity axis.
"""
import os, sys, csv, json, glob, subprocess, tempfile, re
import numpy as np
sys.path.insert(0, "$NUCLEO_REPO/projects/CAMPAIGN/20260608_R2353_itt/scripts")
import screen_register as S

CORR = "$NUCLEO_REPO/projects/CAMPAIGN"
REV = f"{CORR}/review"
DSSR = os.path.expanduser("x3dna-dssr")

def conf_json(raw_path):
    d = os.path.dirname(raw_path); b = os.path.basename(raw_path)
    cj = os.path.join(d, b.replace("_sample_", "_summary_confidence_sample_").replace(".pdb", ".json"))
    if os.path.exists(cj):
        j = json.load(open(cj)); return j.get("gpde"), j.get("plddt")
    return None, None

def dssr_inf(p):
    p = os.path.abspath(p); d = tempfile.mkdtemp()
    out = subprocess.run([DSSR, f"-i={p}"], cwd=d, capture_output=True, text=True).stdout
    for f in glob.glob(d + "/dssr-*"):
        try: os.remove(f)
        except OSError: pass
    try: os.rmdir(d)
    except OSError: pass
    pairs = set(); inb = False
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
                pairs.add(tuple(sorted((a, b))))
            except Exception: pass
    inf = sum(1 for rp in S.REF_PAIRS if rp in pairs)
    dock = sum(1 for rp in S.DOCK_PAIRS if rp in pairs)
    return inf, dock

def c1(path):
    a = S.load_all(path); a = a[a.element != "H"]
    return {int(r): x for r, n, x in zip(a.res_id, a.atom_name, a.coord) if n == "C1'"}

def global_rmsd(ca, cb):
    keys = sorted(set(ca) & set(cb)); P = np.array([ca[k] for k in keys]); Q = np.array([cb[k] for k in keys])
    Pc = P - P.mean(0); Qc = Q - Q.mean(0); V, _, W = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(V @ W)); U = V @ np.diag([1, 1, d]) @ W
    return float(np.sqrt(((Pc @ U - Qc) ** 2).sum(1).mean()))

picks = list(csv.DictReader(open(f"{CORR}/picks.tsv"), delimiter="\t"))
hero_c1 = c1(f"{REV}/restored/ITT_1.pdb")
rows = []
for r in picks:
    lbl = r["label"]; rp = f"{REV}/restored/{lbl}.pdb"
    a = S.load_all(rp); ah = a[a.element != "H"]
    reg = S.register_rmsd(ah); rec = S.recep_rmsd(ah); brk = S.breaks(ah)
    inf, dock = dssr_inf(rp)
    gpde, plddt = conf_json(r["path"])
    rmsd_hero = global_rmsd(c1(rp), hero_c1)
    rows.append(dict(label=lbl, pool=r["pool"], cell=r["cell"], register=reg, recep=rec,
                     inf=inf, dock=dock, breaks=brk, gpde=gpde, plddt=plddt, rmsd_hero=rmsd_hero))

with open(f"{REV}/REVIEW_METRICS.tsv", "w") as f:
    cols = ["label", "pool", "cell", "register", "recep", "inf", "dock", "breaks", "gpde", "plddt", "rmsd_hero"]
    f.write("\t".join(cols) + "\n")
    for r in sorted(rows, key=lambda r: r["register"]):
        f.write("\t".join(
            (f"{r[c]:.2f}" if isinstance(r[c], float) and c not in ("plddt",) else
             (f"{r[c]:.1f}" if c == "plddt" and r[c] is not None else str(r[c]))) for c in cols) + "\n")
print(f"wrote {REV}/REVIEW_METRICS.tsv")
print(f"{'label':10s}{'reg':>6}{'recep':>7}{'inf':>5}{'dock':>5}{'gPDE':>7}{'pLDDT':>7}{'rmsdHero':>9}")
for r in sorted(rows, key=lambda r: r["register"]):
    print(f"{r['label']:10s}{r['register']:>6.2f}{r['recep']:>7.2f}{str(r['inf'])+'/'+str(len(S.REF_PAIRS)):>5}{str(r['dock'])+'/'+str(len(S.DOCK_PAIRS)):>5}"
          f"{(r['gpde'] or 0):>7.3f}{(r['plddt'] or 0):>7.1f}{r['rmsd_hero']:>9.2f}")
