"""Tier-0 re-rank: demote the hard anchor gate, rank by confidence + the validated
affinity score, assign pose families, measure pose spread, compose a pose-hedged top-5.

Gates (NO anchor gate): threading-clean (both chains) + break-free + C2-symmetric.
Within that, the discriminator is gpde (confidence, lower better) + E_biv (basic-patch
burial, higher better). Pose families:
  A_stack   crosslink-faithful: cond_* with anchor < 5 (U stacked on Cys137)
  B_near    cond_* with 5 <= anchor < 8 (U near Cys137, not stacked)
  D_epitope epitope_* arm (loop buries basic patch, U free; anchor typically >10)
  C_shift   shifted_reg arm (a neighbor nt registers at Cys137)
  free      contact_free (diversity feeder)
Pose spread = Jaccard distance of interface fingerprints (which basic-patch residues each
model's RNA contacts), so the hedge spans genuinely different interface registers.
"""
from __future__ import annotations
import csv, os, sys
import numpy as np
import gemmi
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

ROOT = "$NUCLEO_REPO/projects/CAMPAIGN"
MASTER = f"{ROOT}/strategy_posehedge/results/master_scores.tsv"
THR_NEW = f"{ROOT}/strategy_posehedge/results/threading_new.tsv"
THR_OLD = f"{ROOT}/analysis/threading/results/pool_threading_screen.tsv"
PATCH = {123, 124, 125, 126, 140, 145, 149, 156}
CELLMAP = {"cond_a": "a_msa0", "cond_a_msa": "a_msa1", "cond_b": "b_msa0", "cond_b_msa": "b_msa1"}


def load_threading():
    v = {}
    for r in csv.DictReader(open(THR_OLD), delimiter="\t"):
        # map cell -> source
        inv = {vv: kk for kk, vv in CELLMAP.items()}
        v[(inv[r["cell"]], r["seed"], r["sample"])] = r["verdict"]
    for r in csv.DictReader(open(THR_NEW), delimiter="\t"):
        v[(r["arm"], r["seed"], r["sample"])] = r["verdict"]
    return v


def family(r):
    s = r["source"]; anc = float(r["anchor"])
    if s.startswith("cond"):
        if anc < 5: return "A_stack"
        if anc < 8: return "B_near"
        return "A_far"   # crosslink-conditioned but drifted; not a clean hypothesis member
    if s.startswith("epitope"): return "D_epitope"
    if s == "shifted_reg": return "C_shift"
    if s == "contact_free": return "free"
    return "?"


def fingerprint(pdb):
    """set of (chain,resnum) basic-patch residues whose heavy atoms are within 6 A of RNA."""
    m = gemmi.read_structure(pdb)[0]
    rna = []
    for r in m["C"]:
        for a in r:
            if not a.element.is_hydrogen:
                rna.append([a.pos.x, a.pos.y, a.pos.z])
    rna = np.array(rna, float)
    fp = set()
    for ch in ("A", "B"):
        for r in m[ch]:
            if r.seqid.num in PATCH:
                coords = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in r if not a.element.is_hydrogen])
                if len(coords) and np.linalg.norm(coords[:, None] - rna[None], axis=-1).min() < 6.0:
                    fp.add((ch, r.seqid.num))
    return fp


def jaccard(a, b):
    if not a and not b: return 0.0
    return 1 - len(a & b) / len(a | b)


def main():
    rows = list(csv.DictReader(open(MASTER), delimiter="\t"))
    thr = load_threading()
    for r in rows:
        r["verdict"] = thr.get((r["source"], r["seed"], r["sample"]), "?")
        r["fam"] = family(r)
        for k in ("gpde", "anchor", "E_biv", "dock_sym", "angle", "B"):
            r[k] = float(r[k])
        r["breaks"] = int(r["breaks"])

    def clean(r):
        return (r["verdict"] == "CLEAN" and r["breaks"] == 0 and not np.isnan(r["dock_sym"])
                and r["dock_sym"] <= 15 and 165 <= r["angle"] <= 195)
    pool = [r for r in rows if clean(r)]
    print(f"pool={len(rows)}  gated-clean (threading+break+C2, NO anchor gate)={len(pool)}")

    # family census
    from collections import Counter
    cen = Counter(r["fam"] for r in pool)
    print("clean by family:", dict(sorted(cen.items())))

    # composite score: lower gpde better, higher E_biv better -> rank by (gpde - 0.1*E_biv)
    def comp(r): return r["gpde"] - 0.10 * r["E_biv"]
    for r in pool: r["comp"] = comp(r)

    def best(fam, n, key=comp, maxseed=1):
        sel = sorted([r for r in pool if r["fam"] == fam], key=key)
        out, seen = [], Counter()
        for r in sel:
            if seen[(r["source"], r["seed"])] >= maxseed: continue
            out.append(r); seen[(r["source"], r["seed"])] += 1
            if len(out) == n: break
        return out

    # Hedged top-5: 1 stack-faithful + 1 near + 2 epitope-burial + 1 shift (fallbacks if a family empty)
    plan = [("A_stack", 1), ("B_near", 1), ("D_epitope", 2), ("C_shift", 1)]
    picks = []
    for fam, n in plan:
        picks += best(fam, n)
    # backfill to 5 from the best remaining clean (prefer high E_biv, distinct)
    if len(picks) < 5:
        for r in sorted(pool, key=comp):
            if r not in picks:
                picks.append(r)
            if len(picks) == 5: break
    picks = picks[:5]

    # fingerprints + pose spread
    for r in picks: r["fp"] = fingerprint(r["path"])
    print(f"\n{'rk':3s}{'family':11s}{'source':13s}{'seed':6s}{'smp':4s}{'gpde':>6s}{'E_biv':>6s}"
          f"{'anchor':>7s}{'dsym':>6s}  fingerprint(basic-patch res contacted)")
    for i, r in enumerate(picks, 1):
        fp = ",".join(f"{c}{n}" for c, n in sorted(r["fp"])) or "(none)"
        print(f"{i:<3d}{r['fam']:11s}{r['source']:13s}{r['seed']:6s}{r['sample']:4s}"
              f"{r['gpde']:6.2f}{r['E_biv']:6.2f}{r['anchor']:7.1f}{r['dock_sym']:6.1f}  {fp}")

    print("\npairwise pose distinctness (Jaccard distance of interface fingerprints):")
    print("     " + "".join(f"  r{j+1}" for j in range(len(picks))))
    for i in range(len(picks)):
        line = f"  r{i+1} "
        for j in range(len(picks)):
            line += f"{jaccard(picks[i]['fp'], picks[j]['fp']):5.2f}"
        print(line)
    md = np.mean([jaccard(picks[i]["fp"], picks[j]["fp"])
                  for i in range(len(picks)) for j in range(i+1, len(picks))])
    print(f"mean pairwise interface distinctness = {md:.2f}  (0=identical interface, 1=disjoint)")

    op = f"{ROOT}/strategy_posehedge/results/hedged_top5.tsv"
    with open(op, "w") as f:
        f.write("rank\tfamily\tsource\tseed\tsample\tgpde\tE_biv\tanchor\tdock_sym\tfingerprint\tpath\n")
        for i, r in enumerate(picks, 1):
            fp = ",".join(f"{c}{n}" for c, n in sorted(r["fp"]))
            f.write(f"{i}\t{r['fam']}\t{r['source']}\t{r['seed']}\t{r['sample']}\t{r['gpde']:.3f}\t"
                    f"{r['E_biv']:.2f}\t{r['anchor']:.2f}\t{r['dock_sym']:.2f}\t{fp}\t{r['path']}\n")
    print(f"\nwrote {op}")


if __name__ == "__main__":
    main()
