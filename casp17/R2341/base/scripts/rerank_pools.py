"""Build BASE + AI_HHMI_SRV top-5 selections from one fleet_outputs_0424_msa_both run.

- BASE bundle = filter pool to MSA-on cells only, top-5 by plddt, cap 1/underlying-ckpt.
- AI_HHMI_SRV bundle = full pool, top-5 by plddt, cap 1/effective-ckpt. (This already exists
  as fleet_predict.py's `fleet_top_5_by_plddt/` output; we re-emit it under a CASP-named dir.)

Writes per-bundle:
  <out>/manifest.tsv
  <out>/rank_NN_cif.cif, rank_NN_pdb.pdb, rank_NN_summary.json (symlinks to source)
"""
from __future__ import annotations
import argparse
import json
import shutil
import sys
from pathlib import Path


def gather_pool(fleet_root: Path, target: str) -> list[dict]:
    """Walk every ckpt × seed × sample summary JSON; return one dict per prediction."""
    rows: list[dict] = []
    for ckpt_dir in sorted(fleet_root.iterdir()):
        if not ckpt_dir.is_dir() or ckpt_dir.name.startswith("_") or ckpt_dir.name == target:
            continue
        ckpt_id = ckpt_dir.name
        target_dir = ckpt_dir / target
        if not target_dir.is_dir():
            continue
        for seed_dir in sorted(target_dir.iterdir()):
            if not seed_dir.is_dir() or not seed_dir.name.startswith("seed_"):
                continue
            seed = seed_dir.name.removeprefix("seed_")
            preds = seed_dir / "predictions"
            if not preds.is_dir():
                continue
            for summary in sorted(preds.glob(f"{target}_seed_{seed}_summary_confidence_sample_*.json")):
                d = json.loads(summary.read_text())
                # sample idx from filename: <target>_seed_<S>_summary_confidence_sample_<N>.json
                sample = int(summary.stem.rsplit("_", 1)[-1])
                cif = preds / f"{target}_seed_{seed}_sample_{sample}.cif"
                pdb = preds / f"{target}_seed_{seed}_sample_{sample}.pdb"
                rows.append({
                    "ckpt_id": ckpt_id,
                    "seed": int(seed),
                    "sample_idx": sample,
                    "plddt": float(d.get("plddt", 0.0)),
                    "summary": summary, "cif": cif, "pdb": pdb,
                })
    return rows


def underlying_ckpt(ckpt_id: str) -> str:
    """Strip the _msaon/_msaoff suffix."""
    for suf in ("_msaon", "_msaoff"):
        if ckpt_id.endswith(suf):
            return ckpt_id[:-len(suf)]
    return ckpt_id


def top_n_capped(rows: list[dict], cap_key, n: int) -> list[dict]:
    """Sort by plddt desc, take greedily with at most `cap` samples per cap_key."""
    rows = sorted(rows, key=lambda r: r["plddt"], reverse=True)
    cap_used: dict[str, int] = {}
    out = []
    for r in rows:
        k = cap_key(r)
        if cap_used.get(k, 0) >= 1:
            continue
        cap_used[k] = 1
        out.append(r)
        if len(out) >= n:
            break
    return out


def emit_bundle(out_dir: Path, picks: list[dict]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "manifest.tsv").open("w") as f:
        f.write("rank\tckpt_id\tseed\tsample_idx\tplddt\tcif\tpdb\tsummary\n")
        for i, p in enumerate(picks, start=1):
            f.write(f"{i}\t{p['ckpt_id']}\t{p['seed']}\t{p['sample_idx']}\t{p['plddt']:.6f}\t"
                    f"{p['cif']}\t{p['pdb']}\t{p['summary']}\n")
            for kind, src in (("cif", p["cif"]), ("pdb", p["pdb"]), ("summary", p["summary"])):
                dst = out_dir / f"rank_{i:02d}_{kind}{src.suffix}"
                if dst.exists() or dst.is_symlink():
                    dst.unlink()
                dst.symlink_to(src.resolve())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fleet_root", required=True, type=Path,
                    help="e.g. projects/.../fleet_outputs_0424_msa_both/R2341")
    ap.add_argument("--target", default="R2341")
    ap.add_argument("--out_base", required=True, type=Path,
                    help="e.g. projects/.../submissions")
    args = ap.parse_args()

    rows = gather_pool(args.fleet_root, args.target)
    if not rows:
        print(f"[fatal] no predictions under {args.fleet_root}", file=sys.stderr); return 2
    print(f"[info] total predictions: {len(rows)}")

    by_id = {}
    for r in rows:
        by_id.setdefault(r["ckpt_id"], 0)
        by_id[r["ckpt_id"]] += 1
    for k, v in sorted(by_id.items()):
        print(f"   {k}: {v} preds")

    # BASE: filter MSA-on rows, cap 1 per UNDERLYING ckpt
    msa_on_rows = [r for r in rows if r["ckpt_id"].endswith("_msaon")]
    base_picks = top_n_capped(msa_on_rows, lambda r: underlying_ckpt(r["ckpt_id"]), n=5)
    base_dir = args.out_base / "fleet0424" / "strategy_1_one_per_ckpt_plddt" / args.target
    emit_bundle(base_dir, base_picks)
    print(f"\n[BASE] {len(base_picks)} picks → {base_dir}")
    for i, p in enumerate(base_picks, 1):
        print(f"  rank {i}: {p['ckpt_id']} seed={p['seed']} sample={p['sample_idx']} plddt={p['plddt']:.3f}")

    # AI_HHMI_SRV: full pool, cap 1 per EFFECTIVE ckpt (= ckpt_id itself)
    srv_picks = top_n_capped(rows, lambda r: r["ckpt_id"], n=5)
    srv_dir = args.out_base / "fleet0424_msa_both" / "strategy_S1cap_combined_plddt" / args.target
    emit_bundle(srv_dir, srv_picks)
    print(f"\n[AI_HHMI_SRV] {len(srv_picks)} picks → {srv_dir}")
    for i, p in enumerate(srv_picks, 1):
        print(f"  rank {i}: {p['ckpt_id']} seed={p['seed']} sample={p['sample_idx']} plddt={p['plddt']:.3f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
