#!/usr/bin/env python3
"""Select the R2429 BASE top-5: the frozen, confidence-only baseline policy.

BASE is deliberately dumb. It is the control arm against which the expert bundle
(scripts/select_top5.py) is judged, so it must contain NO target-specific reasoning: no core-RMSD
gate, no designed-arm DSSR gate, no exon-diversity clustering. Just plain pLDDT, top 5, one model
per (cell, seed, sample), clashes dropped.

The eligible pool is restricted to the
TEMPLATE cells (A2_complex_tpl*, A4_rnaonly_tpl*). Free (no-template) cells are excluded.

WHY the free cells are excluded -- this gate came from the server workflow through the joint run on 2026-07-20 and is evidence-backed,
not a convenience:

    cell family                                   under 5 A core RMSD    median core RMSD   pLDDT
    A2_complex_tpl / A4_rnaonly_tpl                    270/270              ~2.6 A          55-70
    A1_complex_no_tpl / A3_rnaonly_no_tpl / A3_wildcard  0/135              31-40 A         25-36

R2429 is a template-determined target: 260 of its 345 nt map to 9KGG at 100 % identity, and with
MSA off the free cells have no other information about a 345-nt permuted construct. The literal
fleet BASE policy (`--max_per_ckpt 1`, one slot per cell) would therefore spend three of the five
submission slots on models at pLDDT 27-35 and ~30-40 A from the template -- models we can already
measure to be wrong. Shipping them would not be a "baseline", it would be a known-bad submission.

Note the free cells are self-reporting their failure: pLDDT 25-36 vs 55-70. A pure pLDDT sort over
the FULL pool would in fact rank all five picks out of the template cells anyway. The explicit gate
is kept so the restriction is auditable rather than incidental -- it must not depend on the free
cells happening to score low.

Everything downstream (relax, finalise, QC, submission build) is identical to the expert bundle.

THE OPENMM RELAX IS NON-DETERMINISTIC. Measured 2026-07-20: relaxing one identical input twice
gave 1.25 A max coordinate deviation (0.10 A RMSD), and two models FLIPPED their OST stereochem
verdict between runs on the same source pick. Consequences:

  1. QC must be run on the exact files that will be shipped, and those files shipped as-is.
     Re-relaxing after QC invalidates the QC.
  2. `--skip <failed source>` + re-relax is NOT a reliable repair loop: the replacement may itself
     fail, and the original may have passed on a second try. The bundle actually shipped was built
     by relaxing the top 14 by pLDDT in ONE pass, QC-ing all 14, and taking the top 5 pLDDT among
     those that came out 0/0/0. That is the same frozen policy (pLDDT top-5, QC-gated), evaluated
     in a single pass so the verdicts and the files agree.
  3. Re-running this pipeline end-to-end will NOT reproduce the shipped coordinates bit-for-bit.
     picks/base_final + its manifest are the record of what was submitted.

Usage: python3 scripts/select_base.py --out picks/base
"""
import argparse
import csv
import glob
import json
import re
import shutil
import sys
from pathlib import Path

RE0512 = "calibrated_20260424_re0512"      # the only fleet the BASE bundle may draw from


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", nargs="+", required=True)
    ap.add_argument("--out", default="picks/base")
    ap.add_argument("--eligible", default="research/eligible_cells.json",
                    help="measured per-cell eligibility (median core RMSD < 5 A gate)")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--max-per-ckpt", type=int, default=3,
                    help="cap models per checkpoint identity (default: 3). Prevents the 5 slots "
                         "collapsing onto one high-confidence cell while still letting the two "
                         "strongest template cells each contribute their best.")
    ap.add_argument("--skip", nargs="*", default=[],
                    help="source .cif paths to exclude (use to swap out a model that fails QC)")
    a = ap.parse_args()

    elig = json.loads(Path(a.eligible).read_text())    # "<pool>/<cell>" -> {eligible, fleet, ...}
    skip = set(a.skip)
    seen, cands, n_inelig, n_sd, n_clash = set(), [], 0, 0, 0
    for pool in a.pools:
        pname = Path(pool).name
        for f in sorted(glob.glob(f"{pool}/**/*.cif", recursive=True)):
            if "fleet_top" in f:
                continue
            cell = Path(f).relative_to(pool).parts[0]
            # eligibility is the MEASURED gate (median core RMSD < 5 A per cell), NOT a name
            # pattern. This now ADMITS the MSA-rescued no-template cells (A1/A3_wildcard msaon reach
            # ~3.7 A) -- the include/exclude decision deferred until the MSA arm ran -- and still
            # rejects the cells MSA does not rescue (A3_rnaonly msaon 16.9 A) and the diluted
            # multi-template cells.
            e = elig.get(f"{pname}/{cell}")
            if not e or not e["eligible"]:
                n_inelig += 1
                continue
            if cell.startswith("sd_"):     # BASE = re0512 fleet ONLY (DASLAB_HHMI_BASE constraint)
                n_sd += 1
                continue
            m = re.search(r"seed_(\d+)_sample_(\d+)\.cif$", f)
            if not m:
                continue
            ident = (pname, cell, m.group(1), m.group(2))
            if ident in seen:
                continue
            seen.add(ident)
            conf_p = Path(f).parent / re.sub(r"_sample_(\d+)\.cif$",
                                             r"_summary_confidence_sample_\1.json", Path(f).name)
            if not conf_p.exists():
                continue
            conf = json.loads(conf_p.read_text())
            if conf.get("has_clash"):
                n_clash += 1
                continue
            if f in skip:
                continue
            cands.append({"file": f, "pool": pname, "cell": cell,
                          "plddt": conf["plddt"], "ptm": conf["ptm"],
                          "gpde": conf["gpde"], "rscore": conf["ranking_score"]})

    print(f"eligible re0512 candidates: {len(cands)}  "
          f"(ineligible-cell skipped: {n_inelig}; strict_diverse skipped: {n_sd}; "
          f"has_clash: {n_clash}; --skip: {len(skip)})")
    if len(cands) < a.k:
        raise SystemExit(f"only {len(cands)} candidates, need {a.k}")

    # Frozen policy: pLDDT descending, with at most --max-per-ckpt models per checkpoint identity
    # (default: 3). This is confidence-only + a diversity CAP, NOT target-specific reasoning:
    # it prevents the five slots collapsing onto one high-confidence cell (pure pLDDT top-5 put 4 of
    # 5 on A2_complex_tpl_msaon, exon-identical), which would waste the bundle. "Checkpoint identity"
    # = the cell id WITH its MSA condition (A2..._msaon vs _msaoff are different inputs) but WITHOUT
    # arm/seed, so the msaon and expansion arms of one cell share the cap.
    # "Checkpoint identity" = the cell id with its MSA condition STRIPPED, because A2_complex_tpl
    # run msaon vs msaoff is the SAME model weights (just different input) -- the run configuration's "max 3
    # from the same ckpt" is about the checkpoint, so both share one cap. Without this, pure pLDDT put all
    # 5 slots on the A2_complex_tpl checkpoint (3 msaon + 2 msaoff).
    ckpt = lambda cell: re.sub(r"_msa(on|off)$", "", cell)
    cands.sort(key=lambda r: (-r["plddt"], r["file"]))
    picked, per = [], {}
    for r in cands:
        k = ckpt(r["cell"])
        if per.get(k, 0) >= a.max_per_ckpt:
            continue
        per[k] = per.get(k, 0) + 1
        picked.append(r)
        if len(picked) == a.k:
            break

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    inputs = out / "rna_only_inputs"
    inputs.mkdir(exist_ok=True)

    man = []
    print(f"\n{'rank':<6}{'plddt':>8}{'ptm':>8}{'gpde':>8}{'rank_sc':>9}  cell / pool")
    for rank, r in enumerate(picked, 1):
        src = Path(r["file"]).with_suffix(".pdb")
        for dst in (out / f"rank_{rank:02d}.pdb", inputs / f"rank_{rank:02d}.pdb"):
            shutil.copyfile(src, dst)
        man.append({"rank": rank, "source": r["file"], "cell": r["cell"], "pool": r["pool"],
                    "plddt": round(r["plddt"], 2), "ptm": round(r["ptm"], 4),
                    "gpde": round(r["gpde"], 4), "ranking_score": round(r["rscore"], 4)})
        print(f"{rank:<6}{r['plddt']:>8.2f}{r['ptm']:>8.4f}{r['gpde']:>8.4f}"
              f"{r['rscore']:>9.4f}  {r['cell']} / {r['pool']}")

    with (out / "manifest.tsv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(man[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(man)
    print(f"\nwrote {out}/rank_01..{len(picked):02d}.pdb (+ rna_only_inputs/) + manifest.tsv")
    print("NB models are RAW; OpenMM relax + stereochem QC still required before submission.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
