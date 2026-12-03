#!/usr/bin/env python3
"""Diverse-cover top-5 from the thousands-scale v2 pool + docking-mode clustering.

Selection policy (the blind-docking-appropriate one):
  * GATE first (RNA core + no-catalytic-pose), as always.
  * The confidence channel is chain_pair_iptm (protein<->RNA), only from cells whose
    iptm head is non-degenerate (auto-detected). Global pLDDT is blind to docking.
  * FREE-CORE PROTECTED: 2 slots go to the highest-iptm predictions from the
    unsteered CORE arm (the model's own prior -- unbiased by our contact steering).
  * DIVERSE COVER: the remaining 3 slots go to the highest-iptm predictions that
    sit in docking MODES not yet represented, so the bundle spans the landscape the
    blind target leaves open instead of committing to one pose.

Population is deliberately NOT a ranking signal -- a mode's size is confounded by how
many samples/seeds we threw at the arm that populates it. Confidence + geometric
distinctness are the signals; population is reported for context only.

Usage:
  python3 select_diverse_v2.py --scored scored.tsv --modes research/modes/file2mode.tsv \
      --pool-root <dir> --out picks_v2/expert [--n 5] [--free 2]
"""
from __future__ import annotations

import argparse
import csv
import re
import shutil
from collections import defaultdict
from pathlib import Path

import gemmi


def arm_of(f: str) -> str:
    a = f.split("/")[0]
    a = re.sub(r"^prod_M1435_", "", a)
    a = re.sub(r"^M1435_(v2_|grid_)?", "", a)
    a = re.sub(r"_s(g)?\d+$", "", a)
    return a


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", type=Path, required=True)
    ap.add_argument("--modes", type=Path, required=True)
    ap.add_argument("--pool-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--free", type=int, default=2)
    ap.add_argument("--channel", default="ipde", choices=["ipde", "iface_iptm"],
                    help="confidence channel. ipde (interface PDE, lower=better) is non-degenerate "
                         "on ALL ckpts and agrees with iptm (-0.69); iface_iptm is degenerate on the "
                         "0424/specialist ckpts. Used WITHIN arm/mode (cross-arm PDE is confounded "
                         "by contact-obedience on the specialist).")
    args = ap.parse_args()

    rows = {r["file"]: r for r in csv.DictReader(args.scored.open(), delimiter="\t")}
    mode = {r["file"]: int(r["mode"]) for r in csv.DictReader(args.modes.open(), delimiter="\t")}

    # Confidence channel. ipde (interface PDE) is non-degenerate on all ckpts and is the
    # validated best docking-confidence proxy (agrees with iptm -0.69, 3.7x more mode-
    # discriminating). iface_iptm needs a per-cell trustworthiness check (degenerate on 0424/spec).
    trusted = set()
    if args.channel == "iface_iptm":
        per_cell = defaultdict(list)
        for f, r in rows.items():
            if r.get("iface_iptm"):
                per_cell[r["cell"]].append(round(float(r["iface_iptm"]), 6))
        trusted = {c for c, v in per_cell.items() if len(set(v)) / len(v) >= 0.5}
        print("trustworthy iptm cells:", sorted(trusted) or "(none)")
    else:
        print("confidence channel: interface PDE (ipde, lower=better; non-degenerate on all ckpts)")

    def is_core(f):
        return arm_of(f) in ("core", "rnapin", "v2_core")

    def clean(f):
        """Not domain-distorted: obedience shows the templated folds survived (if computed)."""
        return not rows[f].get("obey_flag")

    def has_conf(f):
        r = rows[f]
        if args.channel == "ipde":
            return bool(r.get("ipde"))
        return r["cell"] in trusted and bool(r.get("iface_iptm"))

    def conf(f):
        """Higher = better, WITHIN an arm/mode. ipde is negated (lower error is better)."""
        r = rows[f]
        if args.channel == "ipde":
            return -float(r["ipde"]) if r.get("ipde") else -1e9
        if r["cell"] in trusted and r.get("iface_iptm"):
            return float(r["iface_iptm"])
        return float(r["plddt"] or 0) / 100.0

    gated = [f for f in rows if rows[f]["gate_pass"] == "1" and f in mode and mode[f] >= 0]
    has_obey = any(rows[f].get("MTD_TM") for f in gated)
    if has_obey:
        n_dist = sum(1 for f in gated if rows[f].get("obey_flag"))
        print(f"obedience available; {n_dist}/{len(gated)} gated preds are domain-distorted "
              f"(excluded from picks unless a bin has no clean pred)")
    print(f"{len(gated)} gate-passing, mode-assigned candidates ({sum(is_core(f) for f in gated)} core)")
    if not gated:
        print("!! no candidates; check the gate / clustering")
        return 1

    picks, used_bins = [], set()
    # (1) FREE-CORE slots: the model's OWN most-confident docking among the unsteered core.
    #     ipde has a per-CELL calibration offset (re0512 core median 11.96 vs 0424 core 9.99)
    #     and a contact-obedience confound on the specialist, so it is only comparable WITHIN a
    #     cell. Restrict the free-core ranking to the re0512 cell -- the recalibrated one where
    #     ipde is validated against iptm (agreement -0.69). (iface_iptm restricts to its own
    #     trusted cells, which is also re0512.)
    free_cell = "A2_complex_tpl_msaon_re0512"
    core_all = [f for f in gated if is_core(f) and rows[f]["cell"] == free_cell and has_conf(f)]
    core = sorted([f for f in core_all if clean(f)] or core_all, key=lambda f: -conf(f))
    for f in core[:args.free]:
        picks.append(("free-core", f)); used_bins.add(mode[f])
    # (2) DIVERSE-COVER: best pred in each uncovered spatial bin. Prefer obedience-clean
    #     preds -- a docking hypothesis that only works by distorting a protein domain is
    #     down-ranked -- falling back to distorted only if a bin has nothing clean.
    for bins_left in range(args.n - len(picks)):
        rem = [f for f in gated if mode[f] not in used_bins and f not in [p[1] for p in picks]]
        if not rem:
            break
        rem_clean = [f for f in rem if clean(f)] or rem
        best = max(rem_clean, key=conf)
        picks.append(("diverse", best)); used_bins.add(mode[best])
    # (3) top-up if fewer bins than n
    for f in sorted(gated, key=lambda f: -conf(f)):
        if len(picks) >= args.n:
            break
        if f not in [p[1] for p in picks]:
            picks.append(("confidence", f))

    args.out.mkdir(parents=True, exist_ok=True)
    hdr = ["rank", "role", "arm", "mode", "ipde", "iface_iptm", "plddt", "duplex_frac", "triple_frac",
           "RNA_TM", "MTD_TM", "KA1_TM", "obey_flag", "n_rrr", "n_mtd", "z_centre", "file"]
    lines = ["\t".join(hdr)]
    for i, (role, f) in enumerate(picks, 1):
        r = rows[f]
        lines.append("\t".join(str(r.get(k, "")) if k not in ("rank", "role", "arm", "mode", "file")
                     else str({"rank": i, "role": role, "arm": arm_of(f), "mode": mode[f], "file": f}[k])
                     for k in hdr))
    (args.out / "manifest.tsv").write_text("\n".join(lines) + "\n")
    for i, (role, f) in enumerate(picks, 1):
        src = args.pool_root / f
        st = gemmi.read_structure(str(src)); st.setup_entities()
        st.write_pdb(str(args.out / f"rank_{i:02d}.pdb"))
        shutil.copy(src, args.out / f"rank_{i:02d}.cif")
    print(f"\nDIVERSE-COVER top-{len(picks)} -> {args.out}  (modes covered: {sorted(used_bins)})")
    for i, (role, f) in enumerate(picks, 1):
        r = rows[f]
        ob = f"RNA={r.get('RNA_TM','?')} MTD={r.get('MTD_TM','?')} KA1={r.get('KA1_TM','?')}"
        fl = f" FLAG[{r['obey_flag']}]" if r.get("obey_flag") else ""
        print(f"  {i}. [{role:10s}] {arm_of(f):16s} mode={mode[f]:2d} ipde={r.get('ipde','?')} "
              f"iptm={r['iface_iptm']} tri={r['triple_frac']} | obey: {ob}{fl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
