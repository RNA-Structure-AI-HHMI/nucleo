#!/usr/bin/env python3
"""Re-emit a fleet A.templates.csv with a chosen subset of template slots in a
chosen order (slot 1 = primary, lowest noise). Source = the kamitbm v341 output
(already in fleet per-chain CSV format with adapted C1' coords).

Usage:
  python stage_templates.py --src kamitbm_outputs/R2387/A.templates.csv \
      --templates 8hba_A,8hb8_A --out fleet_inputs/R2387/A.templates.csv
  python stage_templates.py --src ... --templates 8hba_A \
      --out fleet_inputs/R2387/A.templates_1tpl.csv
"""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--templates", required=True, help="comma list of template_ids, slot order")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    want = [t.strip() for t in args.templates.split(",")]

    df = pd.read_csv(args.src)
    # find the source slot index (1..N) for each requested template_id
    n_src = sum(1 for c in df.columns if c.startswith("template_id_"))
    id_cols = {df[f"template_id_{k}"].iloc[0]: k for k in range(1, n_src + 1)}
    for t in want:
        if t not in id_cols:
            raise SystemExit(f"template_id {t!r} not in source (have {sorted(id_cols)})")

    out = df[["ID", "resname", "resid"]].copy()
    for new_slot, t in enumerate(want, start=1):
        k = id_cols[t]
        for ax in ("x", "y", "z"):
            out[f"{ax}_{new_slot}"] = df[f"{ax}_{k}"]
    for new_slot, t in enumerate(want, start=1):
        k = id_cols[t]
        sim = float(df[f"similarity_{k}"].iloc[0])
        out[f"template_id_{new_slot}"] = t
        out[f"similarity_{new_slot}"] = sim
        out[f"noise_scale_{new_slot}"] = 0.05 if new_slot == 1 else max(0.05, (1 - sim) * 0.5)
        out[f"source_{new_slot}"] = df[f"source_{k}"]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"wrote {args.out}: slots {want} ({len(out)} residues)")


if __name__ == "__main__":
    main()
