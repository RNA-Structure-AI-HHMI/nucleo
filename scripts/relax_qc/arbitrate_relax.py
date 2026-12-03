#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Stanford University and Howard Hughes Medical Institute. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""arbitrate_relax: per rank, ship raw or one relaxed variant, among those that pass every gate (PLAYBOOK RLX-07).

OpenMM can NaN, stall, do nothing, inflate a base ring or invert a ribose, and no single iteration count is best for
every model. So for each `<raw>/<name>` the raw file and every `<relaxed_dir>/<name>` are candidates, and each is
gated by:

  - bundle_qc.py hard checks: OST 0/0/0, Phenix clashscore < --clashscore-max, ribose chirality, 5'-phosphate
    clearance where the phosphate is present (casp_format_check.py checks its presence in a CASP file), ligand-site
    clashes (on ligand models);
  - drift (relaxed variants only): C1' RMSD to the raw file, no superposition, matched by chain and residue;
    below --min-drift is a no-op relax, above --max-drift the relax moved the fold.

The eligible candidate with the lowest clashscore ships to `<out>/shipped/<name>`. A rank with no eligible candidate
is listed as NONE and the script exits 1: swap in the next candidate and re-run every gate; never fall back to raw
silently. Arbitrate the finished files (B-factors restored, 5'-phosphate rebuilt), since those are what ship.

Run in an env with gemmi and numpy after `set -a; . ./.env; set +a` (needs $NUCLEO_OST, $NUCLEO_PHENIX_ENV):
  python scripts/relax_qc/arbitrate_relax.py --raw relax/raw --relaxed relax/iter100 relax/iter2000 \
      --out relax/arbitrated [--glob 'rank_*.pdb']
Writes `<out>/arbitration.tsv` (one row per candidate) and `<out>/shipped/`.
"""

from __future__ import annotations

import argparse
import math
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bundle_qc as Q  # noqa: E402


def c1_coords(path):
    """-> {(chain, resid): xyz} of C1' atoms, or None if unreadable or non-finite."""
    import gemmi

    try:
        st = gemmi.read_structure(str(path))
    except Exception:
        return None
    out = {}
    for ch in st[0]:
        for r in ch:
            a = r.find_atom("C1'", "*")
            if a is not None:
                xyz = (a.pos.x, a.pos.y, a.pos.z)
                if not all(math.isfinite(v) for v in xyz):
                    return None
                out[(ch.name, str(r.seqid))] = xyz
    return out


def drift(raw, rel):
    common = [k for k in raw if k in rel]
    if not common or len(common) != len(raw):
        return None
    return math.sqrt(sum(sum((a - b) ** 2 for a, b in zip(raw[k], rel[k])) for k in common) / len(common))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, help="dir of raw (unrelaxed) models")
    ap.add_argument("--relaxed", required=True, nargs="+", help="one or more dirs of relaxed variants, same file names")
    ap.add_argument("--out", required=True)
    ap.add_argument("--glob", default="rank_*.pdb")
    ap.add_argument("--ligand", nargs="*", default=None, help="ligand residue names (default: all non-polymer)")
    ap.add_argument("--clashscore-max", type=float, default=30.0)
    ap.add_argument("--p5-min", type=float, default=3.0)
    ap.add_argument("--min-drift", type=float, default=0.01, help="C1' RMSD below this = no-op relax (A)")
    ap.add_argument("--max-drift", type=float, default=1.0, help="C1' RMSD above this = fold moved (A)")
    a = ap.parse_args()

    raws = sorted(Path(a.raw).glob(a.glob))
    if not raws:
        sys.exit(f"no {a.glob} in {a.raw}")
    cands = []  # (name, variant, path)
    for rp in raws:
        cands.append((rp.name, "raw", rp))
        for d in a.relaxed:
            p = Path(d) / rp.name
            if p.is_file() and p.stat().st_size:
                cands.append((rp.name, Path(d).name, p))
            else:
                print(f"{rp.name}: no {Path(d).name} variant (missing or empty)")

    readable = [c for c in cands if c1_coords(c[2]) is not None]
    qc = {r["model"]: r for r in Q.qc_models([c[2] for c in readable], a.ligand, a.clashscore_max, a.p5_min)}

    out = Path(a.out)
    (out / "shipped").mkdir(parents=True, exist_ok=True)
    cols = [
        "name",
        "variant",
        "path",
        "clashscore",
        "ost",
        "chir_inverted",
        "p5_clearance",
        "lig_clashes",
        "c1_drift",
        "eligible",
        "reason",
        "shipped",
    ]
    rows, unresolved = [], []
    for rp in raws:
        raw_c1 = c1_coords(rp)
        mine = []
        for name, var, p in cands:
            if name != rp.name:
                continue
            r = qc.get(str(p))
            if r is None:
                mine.append(
                    {
                        "name": name,
                        "variant": var,
                        "path": str(p),
                        "clashscore": "NA",
                        "ost": "NA",
                        "chir_inverted": "NA",
                        "p5_clearance": "NA",
                        "lig_clashes": "NA",
                        "c1_drift": "NA",
                        "eligible": False,
                        "reason": "unreadable or non-finite coordinates",
                        "cs": math.inf,
                    }
                )
                continue
            reasons = [] if r["fail"] == "-" else [f"qc:{r['fail']}"]
            dr = 0.0 if var == "raw" else drift(raw_c1, c1_coords(p)) if raw_c1 else None
            if var != "raw":
                if dr is None:
                    reasons.append("C1' set differs from raw")
                elif dr < a.min_drift:
                    reasons.append(f"no-op (drift {dr:.3f})")
                elif dr > a.max_drift:
                    reasons.append(f"drift {dr:.2f} > {a.max_drift}")
            cs = float(r["clashscore"]) if r["clashscore"] != "NA" else math.inf
            mine.append(
                {
                    "name": name,
                    "variant": var,
                    "path": str(p),
                    "clashscore": r["clashscore"],
                    "ost": f"{r['ost_bad_bonds']}/{r['ost_bad_angles']}/{r['ost_clashes']}",
                    "chir_inverted": r["chir_inverted"],
                    "p5_clearance": r["p5_clearance"],
                    "lig_clashes": r["lig_clashes"],
                    "c1_drift": "NA" if dr is None else f"{dr:.3f}",
                    "eligible": not reasons,
                    "reason": "; ".join(reasons) or "-",
                    "cs": cs,
                }
            )
        ok = [m for m in mine if m["eligible"]]
        best = min(ok, key=lambda m: m["cs"]) if ok else None
        for m in mine:
            m["shipped"] = "yes" if m is best else "-"
        rows += mine
        if best:
            shutil.copyfile(best["path"], out / "shipped" / rp.name)
            print(
                f"{rp.name:<16} ship {best['variant']:<12} clashscore {best['clashscore']:>6}  drift {best['c1_drift']}"
            )
        else:
            unresolved.append(rp.name)
            print(f"{rp.name:<16} NONE eligible: " + " | ".join(f"{m['variant']}: {m['reason']}" for m in mine))

    tsv = out / "arbitration.tsv"
    tsv.write_text("\t".join(cols) + "\n" + "".join("\t".join(str(m[c]) for c in cols) + "\n" for m in rows))
    print(f"wrote {tsv} and {out / 'shipped'}/")
    if unresolved:
        sys.exit(f"no eligible variant for {', '.join(unresolved)}: swap in the next candidate and re-run all gates")


if __name__ == "__main__":
    main()
