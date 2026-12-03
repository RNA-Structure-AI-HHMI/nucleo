"""M1439 v5h DELIBERATE-HEDGE selection (contact-specialist). Pool ALL preds from the 5 register configs
(hedge_reg1-5, all tight contact-specialist docks spanning v4's achievable registers/orientations), gate on
on-face + clash-clean, then FARTHEST-POINT-sample 5 to maximize the register vector (K236/R239/R243 nearest
nt) — tight AND maximally distinct, avoiding the near-duplicate that one-per-config produced. Versioned
bundles/expert_v5h (does not touch v3/v4/v5c)."""
import sys, glob, os, shutil, numpy as np
sys.path.insert(0, "$NUCLEO_REPO/projects/CAMPAIGN/scripts")
from select_m1439_v4 import descriptor, farthest_point
P = "$NUCLEO_REPO/projects/CAMPAIGN"

if __name__ == "__main__":
    preds = [p for p in glob.glob(f"{P}/fleet_outputs/hedge_reg*_pool/**/predictions/*sample_*.pdb", recursive=True) if "_inputs" not in p]
    print(f"combined hedge pool: {len(preds)} preds")
    scored = []
    for p in preds:
        d = descriptor(p)
        if d and d["patch"] < 15 and d["clash"] <= 60:      # on-face + clash-clean (contacts are per-config)
            scored.append({"p": p, "d": d})
    print(f"gated (on-face, clash<=60): {len(scored)}")
    picks = farthest_point(scored, 5)                       # maximize register-vector spread
    bd = f"{P}/bundles/expert_v5h/bundle"; os.makedirs(bd, exist_ok=True)
    print("\nEXPERT v5h (deliberate register hedge, contact-specialist, farthest-point):")
    with open(f"{bd}/MANIFEST.tsv", "w") as f:
        f.write("rank\tregister(K236,R239,R243 nt)\tpatch_to_domain_A\traw_clash\tplddt\tsrc\n")
        for i, pk in enumerate(picks, 1):
            d = pk["d"]; shutil.copyfile(pk["p"], f"{bd}/rank_{i:02d}.pdb")
            reg = ",".join(str(int(x)) for x in d["reg"])
            f.write(f"{i}\t{reg}\t{d['patch']:.1f}\t{d['clash']}\t{d['plddt']:.1f}\t{pk['p']}\n")
            print(f"  rank_{i:02d}: register [{reg}] | patch {d['patch']:.1f}A | clash {d['clash']} | plddt {d['plddt']:.1f}")
    regs = np.array([pk["d"]["reg"] for pk in picks])
    dd = [np.linalg.norm(regs[i]-regs[j]) for i in range(5) for j in range(i+1, 5)]
    print(f"\n  register spread (pairwise nt-distance): min {min(dd):.0f} max {max(dd):.0f} mean {np.mean(dd):.0f}")
