"""Union the 150 existing fleet predictions with the 60 new 4-fresh-tpl
predictions and apply the same pool ranker semantics as fleet_predict.py:
rank-by pLDDT, max_per_ckpt=1, top_n=5. Reports the provenance of each pick
(ckpt cell + seed + sample) plus a per-cell summary of the pool.

Output:
  - pool_all.tsv         (210 rows: every prediction with its pLDDT/gPDE/etc.)
  - pool_topN.tsv        (the top-N picks with cap)
  - per_cell_summary.tsv (count, plddt mean/median/max per ckpt cell)
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path

PROJ = Path("$NUCLEO_REPO/projects/CAMPAIGN")
POOLS = {
    "existing_8UO6": PROJ / "fleet_outputs_0424_msa_both" / "R2341",
    "new_4fresh":    PROJ / "output_4fresh_tpl",
}
# The existing-pool top-level dir contains 10 ckpt cells PLUS an "_inputs" and
# an "R2341" sibling (the fleet_predict top-N picks). Skip the latter two.
EXCLUDE_CELL_NAMES = {"_inputs", "R2341"}


def iter_predictions(pool_root: Path):
    for cell in sorted(pool_root.iterdir()):
        if not cell.is_dir() or cell.name in EXCLUDE_CELL_NAMES:
            continue
        for seed_dir in sorted(cell.glob("R2341/seed_*")):
            preds = seed_dir / "predictions"
            if not preds.is_dir():
                continue
            for pdb in sorted(preds.glob("R2341_seed_*_sample_*.pdb")):
                # JSON sidecar: same dir, name "*_summary_confidence_sample_<N>.json"
                base = pdb.stem  # R2341_seed_101_sample_0
                parts = base.split("_")
                seed = parts[2]
                sample = parts[4]
                jpath = preds / f"R2341_seed_{seed}_summary_confidence_sample_{sample}.json"
                if not jpath.exists():
                    print(f"WARN: missing confidence JSON for {pdb}")
                    continue
                conf = json.loads(jpath.read_text())
                yield {
                    "cell": cell.name,
                    "seed": seed,
                    "sample": sample,
                    "pdb_path": str(pdb),
                    "plddt": conf["plddt"],
                    "gpde": conf["gpde"],
                    "ranking_score": conf.get("ranking_score"),
                    "has_clash": conf.get("has_clash"),
                    "disorder": conf.get("disorder"),
                }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--top_n", type=int, default=5)
    ap.add_argument("--max_per_ckpt", type=int, default=1)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Gather all predictions from both pools. Disambiguate ckpt cells across
    # pools so the same underlying model + MSA condition fed with different
    # template sets is treated as TWO effective ckpts under max_per_ckpt — this
    # answers "did the new templates produce a top-5-worthy prediction
    # distinct from the existing pool" instead of "which template set won the
    # head-to-head for this ckpt".
    all_preds = []
    for pool_name, root in POOLS.items():
        n_before = len(all_preds)
        for p in iter_predictions(root):
            p["pool"] = pool_name
            p["effective_ckpt"] = f"{p['cell']}__{pool_name}"
            all_preds.append(p)
        print(f"[pool {pool_name}] {len(all_preds) - n_before} predictions from {root}")
    print(f"[total] {len(all_preds)} predictions across {len(POOLS)} pools")

    # Per-cell summary (keyed by effective_ckpt to keep pools separate)
    by_cell: dict[str, list[dict]] = {}
    for p in all_preds:
        by_cell.setdefault(p["effective_ckpt"], []).append(p)

    with (args.out_dir / "per_cell_summary.tsv").open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["effective_ckpt", "pool", "cell", "n", "plddt_mean", "plddt_median",
                    "plddt_max", "plddt_min", "gpde_mean", "gpde_max"])
        for cell in sorted(by_cell):
            xs = by_cell[cell]
            plddts = [p["plddt"] for p in xs]
            gpdes = [p["gpde"] for p in xs]
            plddts.sort()
            gpdes.sort()
            n = len(plddts)
            mean_p = sum(plddts) / n
            med_p = plddts[n // 2] if n % 2 else 0.5 * (plddts[n // 2 - 1] + plddts[n // 2])
            mean_g = sum(gpdes) / n
            pool = xs[0]["pool"]
            inner_cell = xs[0]["cell"]
            w.writerow([cell, pool, inner_cell, n,
                        f"{mean_p:.3f}", f"{med_p:.3f}",
                        f"{plddts[-1]:.3f}", f"{plddts[0]:.3f}",
                        f"{mean_g:.4f}", f"{gpdes[-1]:.4f}"])

    # Write full pool table sorted by pLDDT desc
    all_preds_sorted = sorted(all_preds, key=lambda p: -p["plddt"])
    with (args.out_dir / "pool_all.tsv").open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["rank_in_pool", "pool", "cell", "seed", "sample",
                    "plddt", "gpde", "ranking_score", "has_clash", "disorder", "pdb_path"])
        for i, p in enumerate(all_preds_sorted, start=1):
            w.writerow([i, p["pool"], p["cell"], p["seed"], p["sample"],
                        f"{p['plddt']:.3f}", f"{p['gpde']:.4f}",
                        f"{p['ranking_score']:.4f}" if p.get("ranking_score") is not None else "",
                        p["has_clash"], f"{p['disorder']:.4f}" if p.get("disorder") is not None else "",
                        p["pdb_path"]])

    # Apply max_per_ckpt cap → top-N. Cap is by effective_ckpt (pool-disambig)
    cap_count: dict[str, int] = {}
    picks = []
    for p in all_preds_sorted:
        if cap_count.get(p["effective_ckpt"], 0) >= args.max_per_ckpt:
            continue
        picks.append(p)
        cap_count[p["effective_ckpt"]] = cap_count.get(p["effective_ckpt"], 0) + 1
        if len(picks) >= args.top_n:
            break

    with (args.out_dir / "pool_topN.tsv").open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["rank", "pool", "cell", "seed", "sample",
                    "plddt", "gpde", "ranking_score", "has_clash", "pdb_path"])
        for i, p in enumerate(picks, start=1):
            w.writerow([i, p["pool"], p["cell"], p["seed"], p["sample"],
                        f"{p['plddt']:.3f}", f"{p['gpde']:.4f}",
                        f"{p['ranking_score']:.4f}" if p.get("ranking_score") is not None else "",
                        p["has_clash"], p["pdb_path"]])

    # Print pretty top-N
    print()
    print(f"=== Top-{args.top_n} picks (cap max_per_ckpt={args.max_per_ckpt}, rank_by pLDDT) ===")
    print(f"{'rk':>2}  {'pool':<14}  {'cell':<38}  {'seed':>4}  {'samp':>4}  {'pLDDT':>6}  {'gPDE':>6}  {'clash':>5}")
    for i, p in enumerate(picks, start=1):
        print(f"{i:>2}  {p['pool']:<14}  {p['cell']:<38}  {p['seed']:>4}  {p['sample']:>4}  "
              f"{p['plddt']:>6.2f}  {p['gpde']:>6.3f}  {str(p['has_clash']):>5}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
