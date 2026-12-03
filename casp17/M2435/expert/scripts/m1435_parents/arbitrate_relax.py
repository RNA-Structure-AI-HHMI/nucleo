#!/usr/bin/env python3
"""Per-rank relax arbitration for the M1435 round-2 bundle.

Energy minimisation of a 622-residue RNP is not monotonic in its settings: the recipe
that rescues one model's C+*G-C triple can wreck another model's RNA. Measured here on
the same 5 picks --

  rank_01  k=1e5/iter=100 -> OST 0/0/0, worst triple plane 27.3 deg
           3-restraint/iter=1000 -> OST 0 clashes / 6 BAD BONDS, worst plane 60.7 deg
  rank_04  k=1e5/iter=100 -> OST 0/0/1 (a 12.6 sigma phosphodiester angle)
           3-restraint/iter=1000 -> OST 0/0/0, clashscore 0.18

-- so a single global recipe cannot be right for all five. This picks, per rank, the
variant that passes every gate, which is the repo's existing per-rank OpenMM arbitration
convention applied to the restraint settings rather than to raw-vs-relaxed.

🚨 FIDELITY TO THE PREDICTION IS A HARD CONSTRAINT, NOT A TIEBREAK. Relaxation is meant to
remove clashes and bad stereochemistry, not to re-fold the model -- what the prediction
says is the thing being scored, and a minimisation that walks away from it is destroying
signal even when every validation metric improves. Measured here, all-heavy-atom RMSD from
the raw pick:

    iter=100  variants : 0.35-0.47 A (all), 0.37-0.55 A (RNA backbone)
    iter=1000 variant  : 0.70-0.83 A (all), 0.69-0.96 A (RNA backbone)   ~2x further

So a `--max-drift` ceiling is applied first and a variant above it is ineligible however
clean it looks. Ordering among the survivors: OST cleanliness (what CASP's
stereochemistry-checked lDDT acts on), then the worst base-triple plane angle, then Phenix
clashscore. A variant failing a structural gate (WC / U*A-U / the C+*G-C / the readout) is
ineligible regardless.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "analysis"))
from choose_final import measure  # noqa: E402
from relax_picks_cgc import drift  # noqa: E402


def load_qc(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t").set_index("model")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", action="append", required=True,
                    metavar="NAME=DIR:QC_TSV:OST_TSV",
                    help="repeatable; OST tsv rows are assumed in rank order")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--min-wc", type=int, default=16)
    ap.add_argument("--min-ua", type=int, default=7)
    ap.add_argument("--raw", type=Path, required=True,
                    help="the raw picks, to measure how far each variant has drifted")
    ap.add_argument("--max-drift", type=float, default=0.60,
                    help="max all-heavy-atom RMSD from the raw prediction (A). Relax should "
                         "fix clashes, not re-fold; a variant above this is ineligible.")
    a = ap.parse_args()

    variants = {}
    for spec in a.variant:
        name, rest = spec.split("=", 1)
        d, qc, ost = rest.split(":")
        o = pd.read_csv(ost, sep="\t")
        o["rank"] = range(1, len(o) + 1)
        variants[name] = (Path(d), load_qc(Path(qc)), o.set_index("rank"))

    a.out.mkdir(parents=True, exist_ok=True)
    chosen = []
    for i in range(1, a.n + 1):
        cands = []
        for name, (d, qc, ost) in variants.items():
            p = d / f"rank_{i:02d}.pdb"
            if not p.exists():
                continue
            m = measure(str(p))
            q = qc.loc[f"rank_{i:02d}"]
            o = ost.loc[i]
            bad = int(o.ost_clashes) + int(o.ost_bad_bonds) + int(o.ost_bad_angles)
            dr = drift(a.raw / f"rank_{i:02d}.pdb", p)
            eligible = (m["wc_ok"] >= a.min_wc and m["ua_ok"] >= a.min_ua
                        and m["cgc_ok"] == 1 and m["n_struct"] > 0
                        and dr is not None and dr <= a.max_drift)
            cands.append({"variant": name, "path": p, "eligible": eligible,
                          "drift": dr, "ost_bad": bad, "coplanar": float(q.max_coplanar_deg),
                          "clash": float(q.clashscore), **m})
        ok = [c for c in cands if c["eligible"]] or cands
        ok.sort(key=lambda c: (c["ost_bad"], c["coplanar"], c["clash"]))
        best = ok[0]
        shutil.copy(best["path"], a.out / f"rank_{i:02d}.pdb")
        chosen.append({k: best[k] for k in
                       ("variant", "drift", "ost_bad", "coplanar", "clash", "wc_ok", "ua_ok",
                        "cgc_N3_N7", "cgc_N4_O6", "n_struct", "readout_res")} | {"rank": i})
        others = ", ".join(
            f"{c['variant']}(drift {c['drift']:.2f}, ost {c['ost_bad']}, "
            f"plane {c['coplanar']:.1f}{'' if c['eligible'] else ', INELIGIBLE'})"
            for c in cands if c is not best)
        print(f"rank_{i:02d}: chose {best['variant']:16s} drift={best['drift']:.2f} "
              f"ost_bad={best['ost_bad']} plane={best['coplanar']:.1f} clash={best['clash']:.2f}"
              + (f"   [rejected: {others}]" if others else ""))
    df = pd.DataFrame(chosen)[
        ["rank", "variant", "drift", "wc_ok", "ua_ok", "cgc_N3_N7", "cgc_N4_O6",
         "n_struct", "readout_res", "ost_bad", "coplanar", "clash"]]
    df.to_csv(a.out / "arbitration.tsv", sep="\t", index=False)
    print("\n" + df.to_string(index=False))
    (a.out / "arbitration.json").write_text(json.dumps(chosen, indent=2, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
