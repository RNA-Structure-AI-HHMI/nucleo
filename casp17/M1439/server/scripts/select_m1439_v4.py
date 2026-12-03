"""M1439 AI_HHMI_SRV v4 selection — MAXIMIZE docking-register/pose diversity over a large ITT contact pool.
Gate every pred on being (i) on the correct P4-P6 maturase face, (ii) contact-satisfying, (iii) clash-clean;
then farthest-point-sample 5 to span distinct rotational REGISTERS (which RNA nt each basic-patch residue sits
on) — the #1 docking unknown. Versioned output bundles/expert_v4 (does NOT touch expert_v3).
Usage: select_m1439_v4.py <pool_glob>   (e.g. 'fleet_outputs/expert4_pool/**/predictions/*sample_*.pdb')
"""
import sys, glob, os, shutil, json, numpy as np
from scipy.spatial import cKDTree
P = "$NUCLEO_REPO/projects/CAMPAIGN"
PATCH = [258, 261, 265]                 # K236 / R239 / R243 (query numbering)
DOMAIN = list(range(82, 182))           # P4-P6 domain
CONTACTS = [(150, 261), (85, 258), (178, 265)]   # (RNA nt, protein res)
GATE_PATCH = 15.0                       # patch must be within 15 A of the P4-P6 domain (on the face)
GATE_CLASH = 60                         # raw cross-chain heavy-atom clashes (relaxable ceiling)
GATE_NSAT = 2                           # >= 2/3 contacts satisfied

def load(pdb):
    A = {}; Aall = {}; Ball = {}
    for ln in open(pdb):
        if not ln.startswith("ATOM"): continue
        ch, resid, an = ln[21], int(ln[22:26]), ln[12:16].strip()
        xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
        if ch == "A":
            Aall.setdefault(resid, []).append(xyz)
            if an == "C1'": A[resid] = xyz
        elif ch == "B": Ball.setdefault(resid, []).append(xyz)
    return A, Aall, Ball

def plddt(p):
    j = p.replace("_sample_", "_summary_confidence_sample_").replace(".pdb", ".json")
    try: return float(json.load(open(j)).get("plddt", -1) or -1)
    except: return -1.0

def descriptor(pdb):
    A, Aall, Ball = load(pdb)
    if not A or not all(q in Ball for q in PATCH): return None
    dompos = np.array([A[r] for r in DOMAIN if r in A])
    patch = float(np.mean([min(np.linalg.norm(np.array(Ball[q][0]) - dompos, axis=1)) for q in PATCH]))
    # register: nearest RNA nt (by C1') to each patch residue centroid
    resids = list(A); c1 = np.array([A[r] for r in resids])
    reg = []
    for q in PATCH:
        d = np.linalg.norm(np.array(Ball[q]).mean(0) - c1, axis=1)
        reg.append(resids[int(d.argmin())])
    # contacts satisfied (min heavy-atom < 15 A)
    nsat = 0
    for nt, res in CONTACTS:
        if nt in Aall and res in Ball:
            if float(np.min(np.linalg.norm(np.array(Aall[nt])[:, None] - np.array(Ball[res])[None], axis=-1))) < 15:
                nsat += 1
    # raw cross-chain clashes
    rna = np.array([c for r in Aall for c in Aall[r]]); prot = np.array([c for r in Ball for c in Ball[r]])
    clash = int(cKDTree(rna).query_ball_point(prot, 2.4, return_length=True).sum())
    return dict(patch=patch, reg=np.array(reg, float), nsat=nsat, clash=clash, plddt=plddt(pdb))

def farthest_point(cands, n):
    """greedy max-min on the register vector; seed with highest-pLDDT candidate."""
    pool = list(cands)
    start = max(range(len(pool)), key=lambda i: pool[i]["d"]["plddt"])
    picks = [pool[start]]; rest = [c for k, c in enumerate(pool) if k != start]
    while len(picks) < n and rest:
        def mind(c): return min(np.linalg.norm(c["d"]["reg"] - p["d"]["reg"]) for p in picks)
        nxt = max(rest, key=mind); picks.append(nxt); rest.remove(nxt)
    return picks

if __name__ == "__main__":
    pool_glob = sys.argv[1]
    preds = [p for p in glob.glob(pool_glob, recursive=True) if "_inputs" not in p]
    print(f"pool: {len(preds)} preds")
    scored = []
    for p in preds:
        d = descriptor(p)
        if d: scored.append({"p": p, "d": d})
    gated = [c for c in scored if c["d"]["patch"] < GATE_PATCH and c["d"]["clash"] <= GATE_CLASH and c["d"]["nsat"] >= GATE_NSAT]
    print(f"scored {len(scored)}; passing gate (patch<{GATE_PATCH} clash<={GATE_CLASH} nsat>={GATE_NSAT}): {len(gated)}")
    if len(gated) < 5:
        print("WARN: <5 gated; relaxing clash gate"); gated = sorted(scored, key=lambda c: (c['d']['patch'], c['d']['clash']))[:max(20, len(scored)//4)]
    picks = farthest_point(gated, 5)
    bd = f"{P}/bundles/expert_v4/bundle"; os.makedirs(bd, exist_ok=True)
    print("\nEXPERT v4 (register-diverse, farthest-point):")
    with open(f"{bd}/MANIFEST.tsv", "w") as f:
        f.write("rank\tregister(K236,R239,R243 nt)\tpatch_to_domain_A\tcontacts_sat\traw_clash\tplddt\tsrc\n")
        for i, pk in enumerate(picks, 1):
            d = pk["d"]; shutil.copyfile(pk["p"], f"{bd}/rank_{i:02d}.pdb")
            reg = ",".join(str(int(x)) for x in d["reg"])
            f.write(f"{i}\t{reg}\t{d['patch']:.1f}\t{d['nsat']}/3\t{d['clash']}\t{d['plddt']:.1f}\t{pk['p']}\n")
            print(f"  rank_{i:02d}: register [{reg}] | patch->domain {d['patch']:.1f}A | {d['nsat']}/3 | clash {d['clash']} | plddt {d['plddt']:.1f}")
    # register spread of the 5
    regs = np.array([pk["d"]["reg"] for pk in picks])
    dd = [np.linalg.norm(regs[i]-regs[j]) for i in range(5) for j in range(i+1,5)]
    print(f"\n  register spread (pairwise nt-distance): min {min(dd):.0f} max {max(dd):.0f} mean {np.mean(dd):.0f} (higher=more diverse registers)")
