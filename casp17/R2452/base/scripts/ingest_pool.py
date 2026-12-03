#!/usr/bin/env python3
"""Ingest the R2452 fleet arms into one pool.tsv for score_pool.py / select_picks.py.

Layout written by fleet_predict.py:
  pool/<arm_tag>/<ckpt_id>/<target>/seed_<S>/predictions/<target>_seed_<S>_sample_<R>.pdb
  ...                                               /<target>_seed_<S>_summary_confidence_sample_<R>.json

Emits one row per prediction with every confidence channel plus the provenance columns the
selection wrapper needs: `member` (canonical cell id), `arm` (free|template), `msa` (on|off),
`tplmap` (none|core|ext), `fleet`.

Usage: python3 ingest_pool.py <pool_dir> <out_tsv>
"""
import csv
import json
import os
import re
import sys

CONF = ("plddt", "ptm", "gpde", "ranking_score", "has_clash", "disorder", "iptm")
EXACT_BALANCED = ("distill_c5", "crop768_m4", "shape_m2", "scgrid_complex", "scgrid_rna")


def classify(ckpt_id, arm_tag):
    """(member, fleet, msa, uses_template, tplmap) from the fleet-spec ckpt id."""
    cid = ckpt_id
    tplmap = "ext" if cid.endswith("_ext") else None
    if tplmap:
        cid = cid[: -len("_ext")]
    cid = cid[len("re0512_"):] if cid.startswith("re0512_") else cid

    msa = "on" if "_msaon" in cid else ("off" if "_msaoff" in cid else "on")
    base = re.sub(r"_msa(on|off)", "", cid)

    if base.startswith("A"):                      # calibrated re0512 cells
        fleet = "re0512"
        member = base                             # A1_complex_no_tpl / A2_complex_tpl / ...
        # "A1_complex_no_tpl".endswith("_tpl") is True — exclude the _no_tpl cells explicitly.
        uses_tpl = member.endswith("_tpl") and not member.endswith("_no_tpl")
    else:                                         # exact_balanced cells: <short>_<tpl|notpl>
        fleet = "exact_balanced"
        uses_tpl = not base.endswith("_notpl")
        short = base[: -len("_notpl")] if base.endswith("_notpl") else base[: -len("_tpl")]
        assert short in EXACT_BALANCED, f"unrecognised exact_balanced member {short!r} from {ckpt_id!r}"
        member = f"{short}_{'tpl' if uses_tpl else 'notpl'}"

    if tplmap is None:
        tplmap = "core" if uses_tpl else "none"
    if tplmap == "ext":
        # give the ext-map hypothesis its own selection cell so both template maps can be
        # represented in the bundle (selection keeps at most one pick per cell).
        member += "_ext"
    return member, fleet, msa, uses_tpl, tplmap


def main():
    pool_dir, out_tsv = sys.argv[1], sys.argv[2]
    rows, skipped = [], []
    for arm_tag in sorted(os.listdir(pool_dir)):
        arm = os.path.join(pool_dir, arm_tag)
        if not os.path.isdir(arm):
            continue
        for ckpt_id in sorted(os.listdir(arm)):
            cdir = os.path.join(arm, ckpt_id)
            if not os.path.isdir(cdir) or ckpt_id.startswith("_") or ckpt_id.startswith("R2452"):
                continue
            member, fleet, msa, uses_tpl, tplmap = classify(ckpt_id, arm_tag)
            for tgt in sorted(os.listdir(cdir)):
                tdir = os.path.join(cdir, tgt)
                if not os.path.isdir(tdir):
                    continue
                for sd in sorted(os.listdir(tdir)):
                    if not sd.startswith("seed_"):
                        continue
                    pdir = os.path.join(tdir, sd, "predictions")
                    if not os.path.isdir(pdir):
                        continue
                    seed = int(sd.split("_")[1])
                    for f in sorted(os.listdir(pdir)):
                        m = re.match(rf"{re.escape(tgt)}_seed_{seed}_sample_(\d+)\.pdb$", f)
                        if not m:
                            continue
                        samp = int(m.group(1))
                        cj = os.path.join(
                            pdir, f"{tgt}_seed_{seed}_summary_confidence_sample_{samp}.json")
                        if not os.path.exists(cj):
                            skipped.append(os.path.join(pdir, f))
                            continue
                        c = json.load(open(cj))
                        rows.append({
                            "pred_id": f"{arm_tag}|{ckpt_id}|s{seed}|n{samp}",
                            "target": "R2452",
                            "arm_tag": arm_tag, "ckpt_id": ckpt_id,
                            "member": member, "fleet": fleet, "msa": msa,
                            "uses_template": int(uses_tpl), "tplmap": tplmap,
                            "seed": seed, "sample": samp,
                            **{k: c.get(k) for k in CONF},
                            "pdb_path": os.path.abspath(os.path.join(pdir, f)),
                        })
    cols = ["pred_id", "target", "arm_tag", "ckpt_id", "member", "fleet", "msa",
            "uses_template", "tplmap", "seed", "sample", *CONF, "pdb_path"]
    os.makedirs(os.path.dirname(os.path.abspath(out_tsv)) or ".", exist_ok=True)
    with open(out_tsv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"pool.tsv: {len(rows)} predictions -> {out_tsv}")
    if skipped:
        print(f"  !! {len(skipped)} PDBs had no summary_confidence json (dropped); e.g. {skipped[0]}")
    per = {}
    for r in rows:
        per[(r["arm_tag"], r["ckpt_id"])] = per.get((r["arm_tag"], r["ckpt_id"]), 0) + 1
    print(f"  {len(per)} cells; per-cell counts: min={min(per.values())} max={max(per.values())}")
    for k in sorted(per):
        print(f"    {k[0]:6s} {k[1]:34s} {per[k]}")


if __name__ == "__main__":
    main()
