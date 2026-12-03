#!/usr/bin/env python3
"""BASE v2 = the FROZEN policy: global-pLDDT top-5 over the 0424 template core only.

BASE is the "what you'd ship without expert reasoning" baseline / cross-check. Policy:
  * rank by GLOBAL pLDDT (the model's own per-atom confidence, mean), top-5;
  * eligible pool = the frozen-policy checkpoints ONLY -- the original
    `calibrated_20260424` (0424) A2 template core. The re0512 recalibration is a LATER
    improvement available to EXPERT, NOT to the frozen BASE policy; the contactspecialist/
    steered arms are also EXCLUDED (they are the expert intervention);
  * no gate, no interface channel, no diversity -- pure pLDDT ranking.

Gate status / triplex / domain obedience are REPORTED per pick (not applied), so BASE
stays a clean pLDDT baseline while still being auditable against EXPERT.

Usage:
  python3 select_base_v2.py --scored research/v2_full/scored_all_conf.tsv --pool-root pool_v2_all \
      --out picks_v2/base [--n 5]
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import gemmi

# The frozen BASE policy picks ONLY from the original 0424 checkpoints (re0512 is a later
# recalibration reserved for EXPERT; contactspecialist is the expert steering arm).
CORE_CELLS = {"A2_complex_tpl_msaon_0424"}


def arm_of(f: str) -> str:
    a = f.split("/")[0]
    a = re.sub(r"^prod_M1435_", "", a)
    a = re.sub(r"^M1435_(v2_|grid_)?", "", a)
    a = re.sub(r"_s(g)?\d+$", "", a)
    return a


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", type=Path, required=True)
    ap.add_argument("--pool-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=5)
    args = ap.parse_args()

    rows = list(csv.DictReader(args.scored.open(), delimiter="\t"))
    # eligible = unsteered template core (exclude contactspecialist); must have global pLDDT
    elig = [r for r in rows if r["cell"] in CORE_CELLS and r.get("plddt")]
    print(f"eligible (frozen BASE policy: 0424 template core only): {len(elig)} predictions")
    assert all(r["cell"] == "A2_complex_tpl_msaon_0424" for r in elig), "non-0424 leaked into BASE"

    picks = sorted(elig, key=lambda r: -float(r["plddt"]))[:args.n]

    args.out.mkdir(parents=True, exist_ok=True)
    hdr = ["rank", "arm", "cell", "plddt", "gate_pass", "gate_fail", "duplex_frac", "triple_frac",
           "MTD_TM", "KA1_TM", "ipde", "file"]
    lines = ["\t".join(hdr)]
    for i, r in enumerate(picks, 1):
        r = dict(r); r["rank"] = i; r["arm"] = arm_of(r["file"])
        lines.append("\t".join(str(r.get(c, "")) for c in hdr))
    (args.out / "manifest.tsv").write_text("\n".join(lines) + "\n")
    for i, r in enumerate(picks, 1):
        src = args.pool_root / r["file"]
        st = gemmi.read_structure(str(src)); st.setup_entities()
        st.write_pdb(str(args.out / f"rank_{i:02d}.pdb"))
        gemmi.read_structure(str(src)).make_mmcif_document().write_file(str(args.out / f"rank_{i:02d}.cif"))

    n_pass = sum(int(r["gate_pass"]) for r in picks)
    print(f"\nBASE v2 (global-pLDDT top-{len(picks)}) -> {args.out}")
    print(f"{'rank':4s} {'cell':14s} {'plddt':>6s} {'gate':>5s} {'dup':>4s} {'tri':>4s} {'MTD_TM':>7s} {'KA1_TM':>7s}")
    for i, r in enumerate(picks, 1):
        cell = "re0512" if "re0512" in r["cell"] else "0424"
        print(f"{i:4d} {cell:14s} {float(r['plddt']):6.1f} {'PASS' if r['gate_pass']=='1' else r['gate_fail']:>5s} "
              f"{float(r['duplex_frac']):4.0%} {float(r['triple_frac']):4.0%} "
              f"{r.get('MTD_TM','?'):>7s} {r.get('KA1_TM','?'):>7s}")
    print(f"\ngate-passing: {n_pass}/{len(picks)}")

    (args.out / "rationale.md").write_text(
        "# M1435 v2 — BASE top-5 (frozen policy)\n\n"
        "Global-pLDDT top-5 over the **frozen-policy 0424 template core only** "
        "(`A2_complex_tpl_msaon_0424`). The re0512 recalibration is a later improvement reserved for\n"
        "EXPERT; the contactspecialist/steered arms are the expert intervention. No gate, no interface\n"
        "channel, no diversity — pure pLDDT ranking. This is the cross-check for what EXPERT adds.\n\n"
        "Unlike v1's BASE (where the no-template cell won on pLDDT and 4/5 lacked the triplex), the v2\n"
        "0424 core is entirely template-conditioned, so BASE now forms the RNA triplex on all 5. The\n"
        "remaining EXPERT gain is therefore purely the **docking hedge**: BASE is pLDDT-ranked, so its 5\n"
        "cluster in the single highest-pLDDT docking mode rather than spanning the landscape. All picks\n"
        "come from 0424 by definition of the frozen policy. Gate/triplex/obedience are reported in\n"
        "`manifest.tsv` for the audit.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
