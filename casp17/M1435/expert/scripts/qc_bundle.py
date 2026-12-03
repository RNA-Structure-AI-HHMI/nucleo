#!/usr/bin/env python3
"""M1435 bundle QC — Phenix clashscore + OST stereochemistry + EXACT base-triple coplanarity.

The three numbers quoted throughout RESULT_v2.md / RESULT_v3.md / PROVENANCE_*.md for every shipped
or candidate bundle. They were computed ad hoc per bundle; this is the single staged implementation
so they are re-derivable and cannot drift between v2, v3 and any later iteration.

Input is either a directory of single-model PDBs (`picks_v3/base_relaxed/`) or one multi-MODEL CASP
bundle (`submissions/casp_upload/M1435_DASLAB_AI_HHMI_BASE.pdb`). Every model is written to its own
temporary single-model PDB and all three checks run on that, so directory input and bundle input give
identical numbers for identical coordinates.

--------------------------------------------------------------------------------------------------
🚨 WHY THE COPLANARITY METRIC IS THE EXACT FULL-BASE ONE (do not "simplify" it)
--------------------------------------------------------------------------------------------------
A base triple is coplanar or it is not, and the answer depends on which atoms you call "the base".
In June 2026 a ring-only / 0.08 A out-of-plane proxy was used on a different target and produced an
overstated "v2 fixed planarity on 4/5" claim that the exact full-base metric REVERSED (v2 ~= v1).
Per the repo CLAUDE.md exact-metric rule, a coarser proxy is acceptable ONLY for triaging a large
pool and ONLY if labelled as a proxy out loud; before any CLAIM or SHIP DECISION the exact metric
must be re-run. So this script implements only the exact one:

  * each base plane is fit (SVD, least-squares) over the FULL base — ring atoms AND the exocyclic
    substituents that carry the H-bonding edges:
        A: N9 C8 N7 C5 C6 N1 C2 N3 C4 + N6
        G: N9 C8 N7 C5 C6 N1 C2 N3 C4 + O6 N2
        C: N1 C2 N3 C4 C5 C6         + N4 O2
        U: N1 C2 N3 C4 C5 C6         + O4 O2
    Dropping the exocyclic atoms is exactly the shortcut that reversed the earlier conclusion: the
    exocyclic N6/O6/N2/N4/O2 are the Hoogsteen and WC donors/acceptors, so a base whose ring is flat
    but whose amino group is rotated out of plane is NOT a valid triple, and a ring-only fit cannot
    see it.
  * the reported angle is between the third-strand base plane and the plane fit jointly over BOTH
    bases of the Watson-Crick pair (the WC pair is the reference plane the third strand docks onto),
    folded into [0, 90] deg. Flagged at > --coplanar-deg (default 30).

Triples come from `scorer_spec.json`, clause `"triples"` — never hard-coded here. Each entry is
[third_strand, wc_a, wc_b]; at startup every {wc_a, wc_b} is checked to actually be a pair in the
`"duplex"` clause, so a mis-ordered spec fails loudly instead of silently measuring the wrong angle.

--------------------------------------------------------------------------------------------------
🚨 ENVIRONMENTS — the checks do NOT all run in one env
--------------------------------------------------------------------------------------------------
  clashscore   : any env. Shells out to the Phenix binary directly (--phenix, default
                 $PHENIX_HOME/bin/phenix.clashscore).
  coplanarity  : any env. stdlib + numpy only (deliberately no gemmi — gemmi is absent from
                 nucleo_ost and ost is absent from nucleo, so a gemmi dependency would make the
                 script unrunnable as a whole).
  stereochem   : `nucleo_ost` ONLY (`from ost.mol.alg import stereochemistry`). In any other env the
                 import fails and this script SKIPS the check with a loud note and writes empty
                 columns — it never silently reports 0 bad bonds for "ost not installed".

So the full table normally needs two passes:
    mamba activate nucleo  && python3 scripts/qc_bundle.py --models picks_v3/base_relaxed --checks phenix,coplanar --out qc_a.tsv
    mamba activate nucleo_ost && python3 scripts/qc_bundle.py --models picks_v3/base_relaxed --checks ost            --out qc_b.tsv

--------------------------------------------------------------------------------------------------
CHAIN IDS
--------------------------------------------------------------------------------------------------
`scorer_spec.json` uses the PREDICTION chain letters (protein A, RNA B + C). The CASP TS bundles
relabel the RNA numerically (protein A, RNA B->0, C->1). There is NO auto-remap — pass it explicitly
so the mapping is in the command line and therefore in the log:
    --chain-map B=0,C=1
If a spec chain is missing from a model the script errors and prints the chains it did find.

Usage:
  python3 qc_bundle.py --models picks_v3/base_relaxed --spec scorer_spec.json --out research/v3_core/qc.tsv
  python3 qc_bundle.py --models submissions/casp_upload/M1435_DASLAB_AI_HHMI_BASE.pdb \
      --spec scorer_spec.json --chain-map B=0,C=1 --checks phenix,coplanar
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

PHENIX_DEFAULT = "$PHENIX_HOME/bin/phenix.clashscore"

# FULL base = ring + exocyclic H-bonding substituents. See the module docstring for why the
# exocyclic atoms are mandatory and a ring-only fit is a rejected shortcut.
_PUR = ["N9", "C8", "N7", "C5", "C6", "N1", "C2", "N3", "C4"]
_PYR = ["N1", "C2", "N3", "C4", "C5", "C6"]
BASE_ATOMS = {
    "A": _PUR + ["N6"],
    "G": _PUR + ["O6", "N2"],
    "C": _PYR + ["N4", "O2"],
    "U": _PYR + ["O4", "O2"],
}


def base_key(resname: str) -> str | None:
    """Map a PDB residue name onto A/G/C/U, or None if it is not a standard RNA base."""
    r = resname.strip().upper()
    if r in BASE_ATOMS:
        return r
    if r in ("ADE", "GUA", "CYT", "URI", "URA"):
        return {"ADE": "A", "GUA": "G", "CYT": "C", "URI": "U", "URA": "U"}[r]
    return None


# ---------------------------------------------------------------- PDB reading / model splitting
def split_models(pdb: Path) -> list[tuple[str, list[str]]]:
    """-> [(model_label, [pdb lines])]. A file with no MODEL records is one model."""
    lines = pdb.read_text().splitlines()
    models, cur, label = [], [], None
    for ln in lines:
        if ln.startswith("MODEL"):
            cur, label = [], (ln.split()[1] if len(ln.split()) > 1 else str(len(models) + 1))
        elif ln.startswith("ENDMDL"):
            models.append((f"{pdb.stem}:model_{label}", cur))
            cur, label = [], None
        elif ln.startswith(("ATOM", "HETATM", "TER")):
            cur.append(ln)
    if not models:
        models = [(pdb.stem, [ln for ln in lines if ln.startswith(("ATOM", "HETATM", "TER"))])]
    return models


def parse_atoms(lines: list[str]) -> tuple[dict, set]:
    """-> ({(chain, resnum): {'name': resname, 'atoms': {atomname: xyz}}}, {chains})."""
    res, chains = {}, set()
    for ln in lines:
        if not ln.startswith(("ATOM", "HETATM")) or len(ln) < 54:
            continue
        if ln[16] not in (" ", "A"):  # altloc: keep blank / A only
            continue
        atom, rname, chain = ln[12:16].strip(), ln[17:20].strip(), ln[21]
        try:
            rnum = int(ln[22:26])
        except ValueError:
            continue
        chains.add(chain)
        key = (chain, rnum)
        r = res.setdefault(key, {"name": rname, "atoms": {}})
        r["atoms"].setdefault(atom, np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])]))
    return res, chains


# ---------------------------------------------------------------- coplanarity (exact, full base)
def plane_normal(pts: np.ndarray) -> np.ndarray:
    """Least-squares plane through >=3 points; returns the unit normal (smallest-variance axis)."""
    c = pts - pts.mean(axis=0)
    return np.linalg.svd(c)[2][-1]


def base_points(res: dict, key: tuple) -> tuple[np.ndarray | None, str]:
    """FULL-base atom coordinates for one residue. Returns (pts, note); pts is None if unusable."""
    r = res.get(key)
    if r is None:
        return None, f"{key[0]}{key[1]} absent"
    bk = base_key(r["name"])
    if bk is None:
        return None, f"{key[0]}{key[1]} resname {r['name']} not a standard RNA base"
    want = BASE_ATOMS[bk]
    have = [r["atoms"][a] for a in want if a in r["atoms"]]
    missing = [a for a in want if a not in r["atoms"]]
    if len(have) < 3:
        return None, f"{key[0]}{key[1]} only {len(have)} base atoms"
    note = "" if not missing else f"{key[0]}{key[1]}({bk}) missing {'+'.join(missing)}"
    return np.array(have), note


def coplanarity(res: dict, triples: list, cmap: dict, chains: set) -> tuple[list, list]:
    """Angle (deg, 0-90) between the third-strand base plane and the joint WC-pair base plane."""
    out, notes = [], []
    for tri in triples:
        (c0, n0), (c1, n1), (c2, n2) = tri
        k0, k1, k2 = (cmap.get(c0, c0), n0), (cmap.get(c1, c1), n1), (cmap.get(c2, c2), n2)
        for ch, _ in (k0, k1, k2):
            if ch not in chains:
                sys.exit(f"ERROR: chain '{ch}' not in this model (found: {sorted(chains)}). "
                         f"Pass --chain-map (CASP bundles need 'B=0,C=1').")
        p0, nt0 = base_points(res, k0)
        p1, nt1 = base_points(res, k1)
        p2, nt2 = base_points(res, k2)
        notes += [x for x in (nt0, nt1, nt2) if x]
        label = f"{k0[0]}{k0[1]}.{k1[0]}{k1[1]}-{k2[0]}{k2[1]}"
        if p0 is None or p1 is None or p2 is None:
            out.append((label, None))
            continue
        # WC pair reference plane = joint fit over BOTH WC bases (the plane the third strand docks on)
        ang = math.degrees(math.acos(min(1.0, abs(float(np.dot(plane_normal(p0),
                                                               plane_normal(np.vstack([p1, p2]))))))))
        out.append((label, ang))
    return out, notes


# ---------------------------------------------------------------- phenix + ost
def clashscore(pdb: Path, phenix: str) -> float | None:
    try:
        r = subprocess.run([phenix, str(pdb)], capture_output=True, text=True, timeout=1800)
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f"  [phenix] FAILED: {e}")
        return None
    m = re.search(r"clashscore\s*[=:]\s*([\d.]+)", r.stdout, re.I)
    if not m:
        print(f"  [phenix] no clashscore in output ({r.stdout.strip().splitlines()[-1:] or r.stderr[:200]})")
        return None
    return float(m.group(1))


def ost_stereo(pdb: Path, select: str, tolerance: int):
    """(clashes, bad_bonds, bad_angles, worst_bond_sigma). Requires env nucleo_ost."""
    from ost import io
    from ost.mol.alg import stereochemistry as stc
    sd, sld = stc.GetDefaultStereoData(), stc.GetDefaultStereoLinkData()
    ent = io.LoadPDB(str(pdb))
    if select:
        ent = ent.Select(select)
    cl = stc.GetClashes(ent)
    bb = stc.GetBadBonds(ent, stereo_data=sd, stereo_link_data=sld, tolerance=tolerance)
    ba = stc.GetBadAngles(ent, stereo_data=sd, stereo_link_data=sld, tolerance=tolerance)
    worst = max([abs(b.length - b.exp_length) / b.std for b in bb if b.std > 0] + [0.0])
    return len(cl), len(bb), len(ba), worst


# ---------------------------------------------------------------- driver
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", type=Path, required=True,
                    help="directory of PDBs, or one multi-MODEL CASP bundle PDB")
    ap.add_argument("--spec", type=Path, default=Path(__file__).resolve().parents[1] / "scorer_spec.json",
                    help="scorer_spec.json (the 'triples' clause is the source of the triple list)")
    ap.add_argument("--out", type=Path, help="write the per-model table as TSV")
    ap.add_argument("--checks", default="phenix,ost,coplanar",
                    help="comma list of phenix,ost,coplanar (default all; ost needs env nucleo_ost)")
    ap.add_argument("--chain-map", default="",
                    help="spec->model chain remap, e.g. 'B=0,C=1' for a CASP TS bundle")
    ap.add_argument("--coplanar-deg", type=float, default=30.0,
                    help="flag a triple whose interplane angle exceeds this (default 30)")
    ap.add_argument("--phenix", default=PHENIX_DEFAULT)
    ap.add_argument("--ost-select", default="",
                    help="optional OST selection, e.g. 'rname=A,U,G,C' to stereo-check RNA only")
    ap.add_argument("--ost-tolerance", type=int, default=12, help="OST sigma tolerance (default 12)")
    args = ap.parse_args()

    checks = {c.strip() for c in args.checks.split(",") if c.strip()}
    bad = checks - {"phenix", "ost", "coplanar"}
    if bad:
        sys.exit(f"unknown check(s): {sorted(bad)}")
    cmap = dict(kv.split("=", 1) for kv in args.chain_map.split(",") if kv)

    triples = []
    if "coplanar" in checks:
        spec = json.loads(args.spec.read_text())
        cl = {c["name"]: c for c in spec["clauses"]}
        triples = cl["triples"]["positions"]
        # guard the [third, wc_a, wc_b] ordering assumption against a spec edit
        duplex = {frozenset((tuple(a), tuple(b))) for a, b in cl["duplex"]["positions"]}
        for t in triples:
            if frozenset((tuple(t[1]), tuple(t[2]))) not in duplex:
                sys.exit(f"ERROR: triple {t} — entries [1],[2] are not a duplex pair in the spec. "
                         f"The clause ordering is [third_strand, wc_a, wc_b]; refusing to guess.")
        print(f"triples: {len(triples)} from {args.spec} (ordering validated against the duplex clause)")

    if "ost" in checks:
        try:
            from ost.mol.alg import stereochemistry  # noqa: F401
        except ImportError:
            print("🚨 [ost] `import ost` FAILED — stereochem check SKIPPED (columns left empty, NOT 0).\n"
                  "   Re-run those columns under env nucleo_ost:\n"
                  "     mamba activate nucleo_ost && python3 scripts/qc_bundle.py --checks ost ...")
            checks.discard("ost")

    src = sorted(args.models.glob("*.pdb")) if args.models.is_dir() else [args.models]
    if not src:
        sys.exit(f"no PDBs under {args.models}")
    models = [m for f in src for m in split_models(f)]
    print(f"{len(models)} model(s) from {len(src)} file(s)\n")

    cols = ["model", "clashscore", "ost_clashes", "ost_bad_bonds", "ost_bad_angles",
            "ost_worst_bond_sigma", "n_triples", "max_coplanar_deg", f"n_gt{args.coplanar_deg:g}deg",
            "worst_triples"]
    rows = []
    with tempfile.TemporaryDirectory(prefix="qc_bundle_") as td:
        for label, lines in models:
            r = {c: "" for c in cols}
            r["model"] = label
            tmp = Path(td) / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', label)}.pdb"
            tmp.write_text("\n".join(lines) + "\nEND\n")
            if "phenix" in checks:
                cs = clashscore(tmp, args.phenix)
                r["clashscore"] = "" if cs is None else f"{cs:.2f}"
            if "ost" in checks:
                c, bb, ba, w = ost_stereo(tmp, args.ost_select, args.ost_tolerance)
                r.update({"ost_clashes": c, "ost_bad_bonds": bb, "ost_bad_angles": ba,
                          "ost_worst_bond_sigma": f"{w:.1f}"})
            if "coplanar" in checks:
                res, chains = parse_atoms(lines)
                angs, notes = coplanarity(res, triples, cmap, chains)
                ok = [(l, a) for l, a in angs if a is not None]
                over = [(l, a) for l, a in ok if a > args.coplanar_deg]
                r["n_triples"] = len(ok)
                r["max_coplanar_deg"] = f"{max((a for _, a in ok), default=float('nan')):.1f}"
                r[f"n_gt{args.coplanar_deg:g}deg"] = len(over)
                r["worst_triples"] = ";".join(f"{l}={a:.1f}" for l, a in
                                              sorted(over, key=lambda x: -x[1])[:5])
                for n in dict.fromkeys(notes):
                    print(f"  [coplanar] {label}: {n}")
                if len(ok) < len(angs):
                    print(f"  [coplanar] {label}: {len(angs)-len(ok)} triple(s) unscorable")
            rows.append(r)
            print(f"  {label:34} clash={r['clashscore'] or '-':>6}  "
                  f"ost(c/b/a)={r['ost_clashes']}/{r['ost_bad_bonds']}/{r['ost_bad_angles']}  "
                  f"maxCoplanar={r['max_coplanar_deg'] or '-'}deg "
                  f"n>{args.coplanar_deg:g}={r[f'n_gt{args.coplanar_deg:g}deg']}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w") as f:
            f.write("\t".join(cols) + "\n")
            for r in rows:
                f.write("\t".join(str(r[c]) for c in cols) + "\n")
        print(f"\n[wrote] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
