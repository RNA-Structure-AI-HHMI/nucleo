"""Topology-screen the full 150-prediction AHS pool for protein-through-RNA-ring
threading. For each prediction, run the closure-stable Gauss-linking gate on both
protein chains; a prediction is CLEAN iff neither chain threads any RNA ring.

Determines whether re-selection (vs an anti-crossing steer) can supply 5 clean picks.
Writes results/pool_threading_screen.tsv and prints per-cell clean counts.
"""
from __future__ import annotations
import os, re, sys, json, glob, tempfile, subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import gemmi

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from threadlib import linking_number, close_chain, pierce_count

DSSR = "x3dna-dssr"
POOL = "$NUCLEO_REPO/projects/CAMPAIGN/fleet_outputs_ahs_prod"
DOMAIN_MAX = 165


def resnum(nt):
    m = re.search(r"(-?\d+)\D*$", nt.split(".")[-1]); return int(m.group(1)) if m else None


def screen_one(pdb):
    try:
        st = gemmi.read_structure(pdb); md = st[0]
        prot = {}
        for ch in ["A", "B"]:
            ca = []; nums = []
            for res in md[ch]:
                a = res.find_atom("CA", "*")
                if a: ca.append([a.pos.x, a.pos.y, a.pos.z]); nums.append(res.seqid.num)
            prot[ch] = (np.array(ca, float), nums)
        rna = {}
        for res in md["C"]:
            a = res.find_atom("C1'", "*")
            if a: rna[res.seqid.num] = [a.pos.x, a.pos.y, a.pos.z]
        with tempfile.TemporaryDirectory() as td:
            o = gemmi.Structure(); o.add_model(gemmi.Model("1"))
            o[0].add_chain(md["C"].clone()); rp = f"{td}/r.pdb"; o.write_pdb(rp)
            oj = f"{td}/d.json"
            subprocess.run([DSSR, f"-i={rp}", "--json", f"-o={oj}", "--more"],
                           cwd=td, capture_output=True)
            j = json.load(open(oj))
        pairs = sorted({(min(resnum(p["nt1"]), resnum(p["nt2"])), max(resnum(p["nt1"]), resnum(p["nt2"])))
                        for p in j.get("pairs", [])
                        if resnum(p.get("nt1", "")) and resnum(p.get("nt2", ""))
                        and resnum(p["nt1"]) != resnum(p["nt2"]) and p.get("LW") == "cWW"})
        cen = np.mean(list(rna.values()), axis=0)
        fars = [cen + np.array([1., 0, 0]) * 1e4, cen + np.array([.31, .59, .74]) * 1e4]
        res = {"A": {}, "B": {}}
        for ch in ["A", "B"]:
            ca, pnums = prot[ch]
            cc = [close_chain(ca, f) for f in fars]
            best = None
            for (a, b) in pairs:
                seg = [rna[n] for n in range(a, b + 1) if n in rna]
                if len(seg) < 4: continue
                loop = np.array(seg)
                lk1 = linking_number(loop, cc[0])
                if abs(round(lk1)) < 1: continue
                lk2 = linking_number(loop, cc[1])
                if round(lk1) != round(lk2): continue
                if best is None or (b - a) < best[1]:
                    best = ((a, b), b - a, int(round(lk1)), loop)
            if best is None:
                res[ch] = {"threads": False}
            else:
                (a, b), arc, lk, loop = best
                net, cr = pierce_count(loop, ca)
                cres = [pnums[s] for s, _ in cr]
                dom = any(r <= DOMAIN_MAX for r in cres)
                res[ch] = {"threads": True, "bp": [a, b], "lk": lk, "domain": dom}
        return (pdb, res, None)
    except Exception as e:
        return (pdb, None, f"{type(e).__name__}: {e}")


def parse_meta(pdb):
    cell = pdb.split("fleet_outputs_ahs_prod/")[1].split("/")[0]
    seed = re.search(r"seed_(\d+)", pdb); samp = re.search(r"sample_(\d+)", pdb)
    return cell, (seed.group(1) if seed else "?"), (samp.group(1) if samp else "?")


def main():
    pdbs = sorted(glob.glob(f"{POOL}/*/*/seed_*/predictions/*.pdb"))
    print(f"screening {len(pdbs)} predictions ...")
    rows = []
    with ProcessPoolExecutor(max_workers=16) as ex:
        futs = {ex.submit(screen_one, p): p for p in pdbs}
        for fu in as_completed(futs):
            pdb, res, err = fu.result()
            cell, seed, samp = parse_meta(pdb)
            if err:
                rows.append((cell, seed, samp, "ERR", "", "", err)); continue
            tA = res["A"].get("threads", False); tB = res["B"].get("threads", False)
            domA = res["A"].get("domain", False); domB = res["B"].get("domain", False)
            clean = not (tA or tB)
            rows.append((cell, seed, samp, "CLEAN" if clean else "THREAD",
                         "T" if tA else ".", "T" if tB else ".",
                         f"domA={domA},domB={domB}"))
    rows.sort()
    out = os.path.join(HERE, "..", "analysis", "threading", "results", "pool_threading_screen.tsv")
    with open(out, "w") as f:
        f.write("cell\tseed\tsample\tverdict\tchainA\tchainB\tnote\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r) + "\n")
    # summary
    from collections import Counter
    cells = Counter(); clean = Counter(); err = Counter()
    for (cell, seed, samp, v, a, b, note) in rows:
        cells[cell] += 1
        if v == "CLEAN": clean[cell] += 1
        if v == "ERR": err[cell] += 1
    print("\n=== pool clean-fraction by cell ===")
    tot = tc = 0
    for cell in sorted(cells):
        print(f"  {cell:10s}: clean {clean[cell]:3d} / {cells[cell]:3d}"
              + (f"   (errors {err[cell]})" if err[cell] else ""))
        tot += cells[cell]; tc += clean[cell]
    print(f"  {'TOTAL':10s}: clean {tc:3d} / {tot:3d}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
