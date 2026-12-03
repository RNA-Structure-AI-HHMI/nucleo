#!/usr/bin/env python3
"""Cluster the gated A2445 pool by SAMURI-guest conformation, select an ENSEMBLE of N models
(10-100) covering the wobble fan, and assign per-model confidence in [0,1] = P(model in cryo-EM data).

Confidence model: the fleet's cluster populations estimate the conformational populations; a model's
confidence blends its cluster population share with its own pLDDT, mapped to [floor, ceil]. Ceiling
< 1.0 by design (the SAMURI docking is genuinely uncertain -> humility + hedge across the fan).

Reads pool/pool_ensemble.tsv + pool/guest_dist.npy (from ensemble_ingest.py).
Writes ensemble/clusters.tsv, ensemble/selected.tsv, ensemble/SELECTION_REPORT.md.

Usage: ensemble_select.py [--n-models 50] [--guest-clust 7.0] [--conf-floor 0.2] [--conf-ceil 0.9]
                          [--max-per-cluster 12] [--report-only]
"""
import os, sys, json, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)


def read_tsv(p):
    rows = []
    with open(p) as f:
        cols = f.readline().rstrip("\n").split("\t")
        for ln in f:
            v = ln.rstrip("\n").split("\t")
            d = dict(zip(cols, v))
            for k in ("idx", "seed", "sample", "has_clash", "n_breaks", "n_guest_c1", "gate_scaffold"):
                d[k] = int(float(d[k])) if d[k] not in ("", "None") else -1
            for k in ("plddt", "gpde", "ptm", "ranking_score", "scaf_rmsd"):
                d[k] = float(d[k]) if d[k] not in ("", "None") else float("nan")
            rows.append(d)
    return rows


def greedy_cluster(idxs, D, thresh, plddt):
    """Greedy: seed clusters by descending pLDDT; assign each unseen model to the first seed
    within `thresh` guest-frame RMSD, else it seeds a new cluster."""
    order = sorted(idxs, key=lambda i: -plddt[i])
    seeds = []
    assign = {}
    for i in order:
        placed = False
        for s in seeds:
            d = D[i, s]
            if np.isfinite(d) and d <= thresh:
                assign[i] = s; placed = True; break
        if not placed:
            seeds.append(i); assign[i] = i
    clusters = {}
    for i, s in assign.items():
        clusters.setdefault(s, []).append(i)
    return clusters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-models", type=int, default=50)
    ap.add_argument("--guest-clust", type=float, default=7.0)
    ap.add_argument("--conf-floor", type=float, default=0.20)
    ap.add_argument("--conf-ceil", type=float, default=0.90)
    ap.add_argument("--max-per-cluster", type=int, default=12)
    ap.add_argument("--min-cluster-pop", type=int, default=2, help="clusters smaller than this get at most 1 rep")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--pool-dir", default=os.path.join(PROJ, "pool"))
    ap.add_argument("--out-dir", default=os.path.join(PROJ, "ensemble"))
    args = ap.parse_args()

    rows = read_tsv(os.path.join(args.pool_dir, "pool_ensemble.tsv"))
    D = np.load(os.path.join(args.pool_dir, "guest_dist.npy"))
    plddt = {r["idx"]: (r["plddt"] if np.isfinite(r["plddt"]) else 0.0) for r in rows}
    by_idx = {r["idx"]: r for r in rows}

    gated = [r["idx"] for r in rows if r["gate_scaffold"] == 1]
    print(f"gated models: {len(gated)}/{len(rows)}")
    if not gated:
        raise SystemExit("no gated models — check scaffold gate / pool.")

    clusters = greedy_cluster(gated, D, args.guest_clust, plddt)
    # cluster stats
    cinfo = []
    for s, members in clusters.items():
        pl = [plddt[i] for i in members]
        cinfo.append(dict(seed=s, pop=len(members), members=members,
                          mean_plddt=float(np.mean(pl)), max_plddt=float(np.max(pl)),
                          medoid=max(members, key=lambda i: plddt[i])))
    cinfo.sort(key=lambda c: (-c["pop"], -c["mean_plddt"]))
    total = len(gated)

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "clusters.tsv"), "w") as f:
        f.write("cluster_rank\tpop\tpop_frac\tmean_plddt\tmax_plddt\tmedoid_idx\tmedoid_cell\n")
        for k, c in enumerate(cinfo):
            m = by_idx[c["medoid"]]
            f.write(f"{k}\t{c['pop']}\t{c['pop']/total:.3f}\t{c['mean_plddt']:.1f}\t"
                    f"{c['max_plddt']:.1f}\t{c['medoid']}\t{m['cell']}\n")

    print(f"\n{len(cinfo)} guest-conformation clusters (thresh {args.guest_clust} A):")
    for k, c in enumerate(cinfo[:15]):
        print(f"  C{k:2d}: pop={c['pop']:3d} ({c['pop']/total*100:4.1f}%)  "
              f"mean_pLDDT={c['mean_plddt']:5.1f}  max={c['max_plddt']:5.1f}  cell={by_idx[c['medoid']]['cell']}")

    if args.report_only:
        print("\n--report-only: not selecting. Inspect clusters.tsv, then set params.")
        return

    # ---- allocate N slots across clusters proportional to population (coverage-guaranteed) ----
    N = min(args.n_models, total)
    # base 1 slot to every cluster with pop>=min_cluster_pop (coverage), plus 1 to a few singletons
    alloc = {}
    for k, c in enumerate(cinfo):
        alloc[k] = 1 if c["pop"] >= 1 else 0
    used = sum(alloc.values())
    # distribute remaining by population share
    remaining = max(0, N - used)
    weights = np.array([c["pop"] for c in cinfo], float)
    weights = weights / weights.sum()
    extra = np.floor(weights * remaining).astype(int)
    for k in range(len(cinfo)):
        alloc[k] = min(alloc[k] + int(extra[k]), args.max_per_cluster, cinfo[k]["pop"])
    # top up to N by giving to the biggest clusters
    while sum(alloc.values()) < N:
        for k in range(len(cinfo)):
            if alloc[k] < min(args.max_per_cluster, cinfo[k]["pop"]):
                alloc[k] += 1
                if sum(alloc.values()) >= N:
                    break
        if all(alloc[k] >= min(args.max_per_cluster, cinfo[k]["pop"]) for k in range(len(cinfo))):
            break

    # ---- pick representatives within each cluster (spread by pLDDT, medoid first) ----
    selected = []
    max_popfrac = max(c["pop"] for c in cinfo) / total
    for k, c in enumerate(cinfo):
        n = alloc[k]
        if n <= 0:
            continue
        members = sorted(c["members"], key=lambda i: -plddt[i])
        reps = members[:n]
        popfrac = c["pop"] / total
        for i in reps:
            pl = plddt[i]
            selected.append(dict(idx=i, cluster=k, pop=c["pop"], pop_frac=popfrac,
                                 plddt=pl, cell=by_idx[i]["cell"], path=by_idx[i]["path"]))

    # ---- confidence = blend(pop share, pLDDT), mapped to [floor, ceil] ----
    pls = np.array([s["plddt"] for s in selected])
    p5, p95 = np.percentile(pls, 5), np.percentile(pls, 95)
    for s in selected:
        pl_norm = np.clip((s["plddt"] - p5) / max(p95 - p5, 1e-6), 0, 1)
        pop_scaled = (s["pop_frac"] / max_popfrac)
        raw = 0.55 * pop_scaled + 0.45 * pl_norm       # in [0,1]
        s["confidence"] = round(args.conf_floor + (args.conf_ceil - args.conf_floor) * raw, 3)

    selected.sort(key=lambda s: -s["confidence"])
    with open(os.path.join(args.out_dir, "selected.tsv"), "w") as f:
        f.write("rank\tidx\tcluster\tpop\tpop_frac\tplddt\tconfidence\tcell\tpath\n")
        for r, s in enumerate(selected, 1):
            f.write(f"{r}\t{s['idx']}\t{s['cluster']}\t{s['pop']}\t{s['pop_frac']:.3f}\t"
                    f"{s['plddt']:.1f}\t{s['confidence']:.3f}\t{s['cell']}\t{s['path']}\n")

    print(f"\nSELECTED {len(selected)} models across {sum(1 for k in alloc if alloc[k]>0)} clusters "
          f"-> {os.path.join(args.out_dir,'selected.tsv')}")
    print(f"  confidence range: {min(s['confidence'] for s in selected):.2f} .. "
          f"{max(s['confidence'] for s in selected):.2f}")
    print(f"  clusters covered: {[alloc[k] for k in range(min(10,len(cinfo)))]} (first 10 alloc)")


if __name__ == "__main__":
    main()
