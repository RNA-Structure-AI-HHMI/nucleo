#!/usr/bin/env python3
"""Geometric scoring across ALL R2352 pools -> one labeled candidate table (fast; no DSSR).
Pools: ITT inference, the 8-cell conditioning permutation, and the native MSA-on diverse fleet.
Columns: pool, cell/candidate, seed, sample, recep_rmsd, register_rmsd, breaks, path.
register_rmsd vs 9K9G is the primary selector; DSSR-INF is confirmed later on the relaxed finalists only.
Usage: make_candidate_table.py <out.tsv>
"""
import sys, os, glob
sys.path.insert(0, "$NUCLEO_REPO/projects/CAMPAIGN/20260608_R2352_itt/scripts")
import screen_register as S

ITT  = "$NUCLEO_REPO/projects/CAMPAIGN/20260608_R2352_itt/outputs/infer"
PERM = "$NUCLEO_REPO/projects/CAMPAIGN/atom_template/perm_out"
NAT  = "$NUCLEO_REPO/projects/CAMPAIGN/fleet_outputs_expert/diverse_msaon/R2352"

def sources():
    for p in glob.glob(f"{ITT}/*/R2352/seed_*/predictions/*sample_*.pdb"):
        cell = p.split("/infer/")[1].split("/R2352/")[0]
        yield ("ITT", cell, p)
    for p in glob.glob(f"{PERM}/*/*/seed_*/predictions/*sample_*.pdb"):
        cell = p.split("/perm_out/")[1].split("/")[0]
        yield ("PERM", cell, p)
    for p in glob.glob(f"{NAT}/A*/R2352/seed_*/predictions/*sample_*.pdb"):
        cell = p.split(f"{NAT}/")[1].split("/")[0]   # e.g. A4_rnaonly_tpl
        yield ("NATIVE", cell, p)

def main():
    out = sys.argv[1]
    rows = []
    for pool, cell, p in sources():
        try:
            a = S.load_all(p); ah = a[a.element != "H"]
            rec = S.recep_rmsd(ah); reg = S.register_rmsd(ah); brk = S.breaks(ah)
        except Exception:
            rec = reg = float("nan"); brk = -1
        seed = next((s for s in p.split("/") if s.startswith("seed_")), "")
        samp = os.path.basename(p).replace(".pdb", "").split("_")[-1]
        rows.append((pool, cell, seed, samp, rec, reg, brk, p))
    rows.sort(key=lambda r: (r[5] if r[5] == r[5] else 9e9))
    with open(out, "w") as f:
        f.write("pool\tcell\tseed\tsample\trecep\tregister\tbreaks\tpath\n")
        for pool, cell, seed, samp, rec, reg, brk, p in rows:
            f.write(f"{pool}\t{cell}\t{seed}\t{samp}\t{rec:.2f}\t{reg:.2f}\t{brk}\t{p}\n")
    # summary
    import statistics as st
    print(f"wrote {out} ({len(rows)} preds)")
    for pool in ("ITT", "PERM", "NATIVE"):
        regs = [r[5] for r in rows if r[0] == pool and r[5] == r[5]]
        if regs:
            print(f"  {pool:7s} n={len(regs):3d}  register min {min(regs):.2f} / median {st.median(regs):.2f} / max {max(regs):.2f}")
    print("\nTop 12 overall by register:")
    print(f"{'pool':7s}{'register':>9}{'recep':>7}{'brk':>4}  cell / seed / sample")
    for pool, cell, seed, samp, rec, reg, brk, p in rows[:12]:
        print(f"{pool:7s}{reg:>9.2f}{rec:>7.2f}{brk:>4}  {cell} / {seed} / s{samp}")

if __name__ == "__main__":
    main()
