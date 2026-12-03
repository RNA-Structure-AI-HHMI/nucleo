#!/usr/bin/env python3
"""OpenMM relax the M1435 picks WITHOUT destroying the C+*G-C Hoogsteen triple.

Same recipe as projects/CAMPAIGN/scripts/relax_picks.py (RNP-safe
`_run_openmm` direct call, bypassing `_strip_to_rna` which would silently delete the
562-aa protein) plus one change: the two canonical C+*G Hoogsteen H-bonds get a
FLAT-BOTTOM restraint keeping them inside 2.7-3.2 A.

WHY (measured 2026-07-29, 5 expert + 5 base picks, raw vs relaxed):
    9 U*A-U Hoogsteen triples : mean -0.16 A  (relax TIGHTENS them toward ideal)
    1 C+*G-C   Hoogsteen      : mean +0.60 A  (relax OPENS it, 10/10 models worse)
amber14 has no protonated cytosine, so the pair the real structure holds together with
C:N3-H+...G:N7 has no H-bond term at all and settles at the bare Lennard-Jones minimum
(N-N sigma 3.25 A -> r_min 3.65 A; observed 3.73-3.82 A). In U*A-U the equivalent donor
U:N3-H is real, which is why only the C+ pair degrades -- that asymmetry is the
fingerprint. NOT an electrostatics problem: zeroing both atoms' charges, or all of the
third-strand cytosine's base charges, changes nothing; only removing the pair's LJ as
well fixes it. So a charge fix cannot work and a distance restraint is the remedy.

🚨 k MATTERS IN BOTH DIRECTIONS. Too stiff and the restraint stops being a correction and
starts fighting the force field, dumping the strain into the neighbouring backbone. Two
sweeps, on two different models:

 round-1 expert rank_04 -- a model whose triple the relax BREAKS (raw 2.77 / 3.01):
   k_pair -> N3..N7 / N4..O6 / Phenix clashscore
        0    3.72 / 3.37 / 0.92   the old recipe: triple lost
   10,000    3.05 / 2.93 / 1.10
  100,000    2.83 / 3.00 / 1.29
 1,000,000    2.79 / 3.00 / 3.40   clashscore starts to pay

 shortlist2 rank_16 -- a model whose triple survives on its own (raw 2.38 / 3.18), where
 the cost of over-restraining shows up as an OST bad angle 3 residues away
 (O3'(U9)-P(U10)-O5'(U10), ideal 104.0 +- 1.5 deg):
   k_pair -> angle / N3..N7 / N4..O6
        0    102.3 / 2.94 / 3.15   (this model never needed the restraint)
    5,000    107.1 / 3.22 / 3.69   too weak: N4..O6 now fails the 3.3 gate
   20,000    104.0 / 3.07 / 3.22   <- ADOPTED: clean angle AND formed triple
  100,000     85.2 / 3.08 / 3.18   12.6 sigma angle violation, caused BY the restraint

Whole-structure heavy-atom RMSD vs the unrestrained relax: ~0.15 A.

Restrain ONLY the C+*G pair. Restraining all 10 Hoogsteen triples was tested and is
worse on both clashscore and base-triple coplanarity -- it stops the force field doing
the nine it gets right.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path("$NUCLEO_REPO")
sys.path.insert(0, str(REPO))
from runner.postprocess import _run_openmm  # noqa: E402

# C12(chain B)+ . G37(chain C). The first two are the canonical protonated-C Hoogsteen
# H-bonds. The third is NOT an H-bond -- it sits on the far side of that axis and exists
# only to pin the base's ORIENTATION: with the two H-bonds alone a longer minimization
# satisfies both distances while tilting the cytosine ~39 deg out of the triple's plane.
# 4PLX reference values: 2.74 / 2.92 / 3.40 A.
# THE WATSON-CRICK LAYER MUST BE RESTRAINED TOO (added 2026-08-01 after external review).
# The original list restrained ONLY the Hoogsteen pair, and OpenMM then satisfied exactly that and
# tore the unrestrained layer: candidate 8 went from a healthy C.G37-C.C8 pair in the raw prediction
# (N1-N3 3.00, O6-N4 3.07, N2-O2 2.85 A) to 5.36 / 5.56 / 4.75 A after relax, i.e. NO triple at all,
# under BOTH recipes. Goodhart's law acting on the restrained quantity. Crystal 4PLX reads
# 2.72 / 2.73 / 2.60, so the window is 2.6-3.3 A -- the same flat-bottom logic as the Hoogsteen pair,
# wide enough that the force field can still correct in both directions.
CGC_PAIRS = ["B:12:N3-C:37:N7", "B:12:N4-C:37:O6", "B:12:O2-C:37:N7:3.10:3.70",
             "C:8:N3-C:37:N1:2.60:3.30", "C:8:N4-C:37:O6:2.60:3.30", "C:8:O2-C:37:N2:2.60:3.30"]


def drift(a: Path, b: Path) -> float | None:
    """All-heavy-atom RMSD between two files, matched on (chain, resnum, atom name)."""
    import numpy as np

    def load(p):
        out = {}
        for ln in open(p):
            if ln.startswith("ATOM"):
                out[(ln[21], int(ln[22:26]), ln[12:16].strip())] = (
                    float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
        return out

    x, y = load(a), load(b)
    keys = sorted(set(x) & set(y))
    if not keys:
        return None
    A = np.array([x[k] for k in keys])
    B = np.array([y[k] for k in keys])
    return float(np.sqrt(((A - B) ** 2).sum(axis=1).mean()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--picks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-iter", type=int, default=100,
                    help="🚨 KEEP THIS LOW. 1000 does clear restraint-induced backbone strain "
                         "that OST flags, but it moves the model ~2x further from the "
                         "prediction (all-heavy 0.70-0.83 A vs 0.35-0.46 A) -- that is "
                         "re-folding, not declashing, and the prediction is what is scored. "
                         "Prefer a gentler --k-pair over more iterations.")
    ap.add_argument("--k-pair", type=float, default=20000.0)
    ap.add_argument("--pairs", nargs="*", default=CGC_PAIRS,
                    help="CH:RES:ATOM-CH:RES:ATOM restraints; empty to disable")
    ap.add_argument("--min-drift", type=float, default=0.25,
                    help="heavy-atom RMSD below which the relax is treated as a no-op. A "
                         "successful minimization of a raw pick moves 0.35-0.52 A; the "
                         "partial ones that leave the clashscore at 40-66 move 0.11-0.13 A.")
    ap.add_argument("--retries", type=int, default=2)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    report = []
    for raw in sorted(args.picks.glob("rank_*.pdb")):
        out = args.out / raw.name
        print(f"relaxing {raw.name} ...", flush=True)
        # The worker is not deterministic about whether it actually minimizes, so retry
        # while the structure has plainly not moved. A raw prediction arrives with a
        # clashscore of ~50-70; a real minimization moves it 0.37-0.51 A all-heavy-atom.
        for attempt in range(1, args.retries + 2):
            ok, err = _run_openmm(raw, out, model_family="v1", k_rest=0.0,
                                  max_iter=args.max_iter, timeout=3600,
                                  restrain_pairs=args.pairs or None, k_pair=args.k_pair)
            moved = drift(raw, out) if ok and out.exists() else None
            if not ok or moved is None or moved >= args.min_drift:
                break
            print(f"   attempt {attempt}: NO-OP (rmsd {moved:.3f} A), retrying", flush=True)
        n_before = n_after = -1
        try:
            import gemmi
            a = gemmi.read_structure(str(raw)); a.setup_entities()
            n_before = sum(len(c) for c in a[0])
            if ok and out.exists():
                b = gemmi.read_structure(str(out)); b.setup_entities()
                n_after = sum(len(c) for c in b[0])
        except Exception as e:  # noqa: BLE001
            err = f"{err or ''} chain-check failed: {e}"
        # the whole point of the RNP bypass: the 562-aa protein must survive
        if ok and n_after != n_before:
            ok, err = False, f"residue count changed {n_before} -> {n_after}"
        # the worker can exit 0 having done nothing (observed in 3 of 6 repeat runs
        # on identical input): rc=0, a full-size output file, and coordinates essentially
        # identical to the input. "ok" alone does not mean the structure was minimized.
        if ok and moved is not None and moved < args.min_drift:
            ok, err = False, f"NO-OP after {args.retries + 1} attempts (RMSD {moved:.3f} A)"
        print(f"   ok={ok} residues {n_before} -> {n_after} rmsd={moved if moved is None else round(moved,3)}"
              f" {err or ''}")
        report.append({"file": raw.name, "ok": bool(ok), "err": err,
                       "n_before": n_before, "n_after": n_after, "rmsd_vs_raw": moved,
                       "k_pair": args.k_pair, "pairs": args.pairs})
    (args.out / "relax_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0 if all(r["ok"] for r in report) else 1


if __name__ == "__main__":
    raise SystemExit(main())
