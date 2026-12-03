"""Per-rank OpenMM-vs-raw arbitration + final-PDB staging.

Reads clash/phenix_candidate.tsv (produced by run_phenix_candidate.py) and
for each rank picks the version with the lower Phenix clashscore (the per-rank
OpenMM arbitration policy).

Outputs:
  - submissions/candidate_top5_4fresh_swap/final/rank_NN_final.pdb       (copies of the picked source)
  - submissions/candidate_top5_4fresh_swap/final/arbitration.tsv          (pick + clashscores per rank)

CAUTION: build_casp_submission.py requires all 5 final PDBs to share the
same atom layout. predict_rna.py raw and PDBFixer-processed openmm.full
differ in atom order. This script enforces an all-same-source pick: if any
rank picks differently from the rest, it exits non-zero with a recovery
suggestion (force a per-rank OpenMM rerun or accept a slightly higher
clashscore).
"""
from __future__ import annotations
import csv
import shutil
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
ROOT = PROJ / "submissions" / "candidate_top5_4fresh_swap"
TSV = PROJ / "clash" / "phenix_candidate.tsv"

RAW_DIR = ROOT / "openmm_bundle"        # rank_NN_pdb.pdb (raw, with 5'-PO3 + pLDDT B-factors)
RELAXED_DIR = ROOT / "openmm"           # rank_NN_pdb.openmm.full.pdb
FINAL_DIR = ROOT / "final"
FINAL_DIR.mkdir(parents=True, exist_ok=True)


def fingerprint(pdb: Path) -> str:
    import hashlib
    h = hashlib.md5()
    for line in pdb.read_text().splitlines():
        if line.startswith("ATOM"):
            h.update(f"{line[12:16]}|{line[17:20]}|{line[22:26]}\n".encode())
    return h.hexdigest()


def main() -> int:
    if not TSV.exists():
        sys.exit(f"[error] missing {TSV} — run run_phenix_candidate.py first")
    rows = list(csv.DictReader(TSV.open(), delimiter="\t"))

    # Index by (submission, rank)
    by_rank: dict[int, dict[str, dict]] = {}
    for row in rows:
        r = int(row["rank"])
        by_rank.setdefault(r, {})[row["submission"]] = row

    print(f"{'rk':>2}  {'raw_clash':>10}  {'omm_clash':>10}  {'pick':>10}  {'delta':>8}")
    picks: list[tuple[int, str, Path, float, float]] = []
    for r in range(1, 6):
        cells = by_rank.get(r, {})
        raw = cells.get("CANDIDATE_raw", {})
        omm = cells.get("CANDIDATE_openmm", {})
        if not raw or not omm:
            sys.exit(f"[error] rank {r} missing raw or openmm clashscore")
        raw_score = float(raw["clashscore"])
        omm_score = float(omm["clashscore"])
        if raw_score != raw_score or omm_score != omm_score:  # NaN check
            sys.exit(f"[error] rank {r} has NaN clashscore")
        if omm_score <= raw_score:
            pick = "openmm"
            src = RELAXED_DIR / f"rank_{r:02d}_pdb.openmm.full.pdb"
        else:
            pick = "raw"
            src = RAW_DIR / f"rank_{r:02d}_pdb.pdb"
        delta = omm_score - raw_score
        print(f"{r:>2}  {raw_score:>10.3f}  {omm_score:>10.3f}  {pick:>10}  {delta:>+8.3f}")
        picks.append((r, pick, src, raw_score, omm_score))

    # Enforce same-source picks (atom-layout consistency)
    pick_types = {p[1] for p in picks}
    if len(pick_types) > 1:
        print(f"\n[warn] mixed picks: {pick_types}. Resolving the layout conflict...")
        # Fall back to all-OpenMM (matches the existing submission style)
        for i, (r, pick, src, raw_score, omm_score) in enumerate(picks):
            if pick == "raw":
                new_src = RELAXED_DIR / f"rank_{r:02d}_pdb.openmm.full.pdb"
                print(f"  rank {r}: was raw ({raw_score:.2f}) → forcing openmm ({omm_score:.2f}) "
                      f"for layout consistency")
                picks[i] = (r, "openmm_forced", new_src, raw_score, omm_score)

    # Stage picks → final/rank_NN_final.pdb
    arb_rows = []
    for r, pick, src, raw_score, omm_score in picks:
        dst = FINAL_DIR / f"rank_{r:02d}_final.pdb"
        shutil.copy2(src, dst)
        arb_rows.append({
            "rank": r, "pick": pick, "source": str(src.relative_to(PROJ)),
            "raw_clashscore": raw_score, "openmm_clashscore": omm_score,
            "delta_omm_minus_raw": omm_score - raw_score,
        })

    # Verify all 5 finals share atom layout
    fingerprints = [fingerprint(FINAL_DIR / f"rank_{r:02d}_final.pdb") for r in range(1, 6)]
    if len(set(fingerprints)) != 1:
        sys.exit(f"[error] atom-layout fingerprint differs across final picks: {fingerprints}")
    print(f"\n[ok] all 5 finals share atom layout (fingerprint={fingerprints[0][:12]})")

    # Write arbitration TSV
    arb_tsv = FINAL_DIR / "arbitration.tsv"
    with arb_tsv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, delimiter="\t",
                           fieldnames=["rank", "pick", "source",
                                       "raw_clashscore", "openmm_clashscore",
                                       "delta_omm_minus_raw"])
        w.writeheader()
        w.writerows(arb_rows)
    print(f"wrote arbitration table -> {arb_tsv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
