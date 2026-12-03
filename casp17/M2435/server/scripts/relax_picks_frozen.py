#!/usr/bin/env python3
"""Relax with the identity element's heavy atoms held POSITIONALLY, not by distance restraints.

WHY (measured on this campaign, 58 candidates each):

| restraint                                  | DSSR still annotates the triple |
|--------------------------------------------|--------------------------------|
| none (raw prediction)                       | 58/58  (100%)                  |
| 2 Hoogsteen distances                       |  9/58  ( 16%)                  |
| + 3 Watson-Crick distances                  | 12/58  ( 21%)                  |

A flat-bottom DISTANCE restraint fixes |a-b| but leaves the pair free to rotate and translate as a
rigid unit. DSSR's annotation depends on the whole relative geometry at once -- coplanarity,
glycosidic orientation, every H-bond simultaneously -- so pinning distances is not the same as
pinning the base pair, and the minimiser satisfies the letter of the restraint while destroying what
it was meant to protect. Holding the atoms in place is the remedy INV-65 prescribes.

k = 200 kcal/mol/A^2 (83,680 kJ/mol/nm^2) is INV-65's "stiff but yielding" value: firm enough to keep
the geometry, soft enough that the force field can still relieve strain rather than locking a clash in.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path("$NUCLEO_REPO")
sys.path.insert(0, str(REPO))
from runner.postprocess import _run_openmm  # noqa: E402

# the identity element itself
TRIPLE = ["B:12", "C:37", "C:8"]
# the adjacent helical-reset doublet: its layer is what a drifting C12 pairs with instead
DOUBLET = ["C:7", "C:38"]
KCAL = 418.4  # kJ/mol/nm^2 per kcal/mol/A^2


def drift(a: Path, b: Path):
    import numpy as np

    def load(p):
        o = {}
        for ln in open(p):
            if ln.startswith("ATOM"):
                o[(ln[21], int(ln[22:26]), ln[12:16].strip())] = (
                    float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
        return o
    x, y = load(a), load(b)
    k = sorted(set(x) & set(y))
    if not k:
        return None
    import numpy as np
    A = np.array([x[i] for i in k]); B = np.array([y[i] for i in k])
    return float(np.sqrt(((A - B) ** 2).sum(axis=1).mean()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--picks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-iter", type=int, default=100)
    ap.add_argument("--k-kcal", type=float, default=200.0,
                    help="positional force constant in kcal/mol/A^2 (INV-65 uses 200)")
    ap.add_argument("--scope", choices=["triple", "triple+doublet"], default="triple")
    ap.add_argument("--min-drift", type=float, default=0.15,
                    help="below this the relax did nothing; retry. Lower than the distance-restraint "
                         "driver's 0.25 because pinning 60+ atoms legitimately reduces total motion.")
    ap.add_argument("--retries", type=int, default=2)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    atoms = TRIPLE + (DOUBLET if a.scope == "triple+doublet" else [])
    report = []
    for raw in sorted(a.picks.glob("rank_*.pdb")):
        out = a.out / raw.name
        print(f"relaxing {raw.name} (positional, {a.scope}, k={a.k_kcal} kcal/mol/A^2) ...", flush=True)
        ok, err, moved = False, None, None
        for _ in range(a.retries + 1):
            ok, err = _run_openmm(raw, out, model_family="v1", k_rest=0.0,
                                  max_iter=a.max_iter, timeout=3600,
                                  restrain_atoms=atoms, k_atoms=a.k_kcal * KCAL)
            moved = drift(raw, out) if ok and out.exists() else None
            if not ok or moved is None or moved >= a.min_drift:
                break
            print(f"   NO-OP (rmsd {moved:.3f} A), retrying", flush=True)
        n_b = n_a = -1
        try:
            import gemmi
            s1 = gemmi.read_structure(str(raw)); s1.setup_entities()
            n_b = sum(len(c) for c in s1[0])
            if ok and out.exists():
                s2 = gemmi.read_structure(str(out)); s2.setup_entities()
                n_a = sum(len(c) for c in s2[0])
        except Exception as e:  # noqa: BLE001
            err = f"{err or ''} chain-check failed: {e}"
        if ok and n_a != n_b:
            ok, err = False, f"residue count changed {n_b} -> {n_a}"
        if ok and moved is not None and moved < a.min_drift:
            ok, err = False, f"NO-OP after retries (RMSD {moved:.3f} A)"
        print(f"   ok={ok} residues {n_b} -> {n_a} rmsd={None if moved is None else round(moved,3)} {err or ''}")
        report.append({"file": raw.name, "ok": bool(ok), "err": err, "rmsd_vs_raw": moved,
                       "k_kcal": a.k_kcal, "scope": a.scope, "atoms": atoms})
    (a.out / "relax_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0 if all(r["ok"] for r in report) else 1


if __name__ == "__main__":
    raise SystemExit(main())
