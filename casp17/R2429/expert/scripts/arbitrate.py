#!/usr/bin/env python3
"""Per-rank OpenMM-vs-raw arbitration for the R2429 AI_HHMI candidate set.

Repo policy: ship whichever variant has the
lower Phenix clashscore, per rank, not per bundle. Three additions this target needs:

  1. FEATURE guard. The selected feature must survive on the coordinates that ship
     (measure_filters_on_shipped_coords_20260729). For the omega-G slots the G-site DSSR clause
     must still fire; amber14 broke it on 2 of 8 candidates, and iter=100 vs iter=2000 disagree
     per model -- which is exactly why this is arbitrated and not assumed.
  2. NO-OP guard. The relax worker can exit 0 having done nothing
     (openmm_breaks_protonated_cgc_triple_20260729). Require heavy-atom drift > 0.1 A.
  3. FIDELITY guard. Reject a variant that moved the core more than --max-drift, so a
     clashscore win cannot be bought with a corrupted fold.

Inputs are the finalised (B-factor-restored, 5'-phosphate-rebuilt) variants, because those are
the actual candidate coordinates -- scoring the bare .openmm.pdb would measure a file we do not ship.
"""
import argparse
import csv
import json
import subprocess
from pathlib import Path

import gemmi
import numpy as np

PHENIX = "$PHENIX_HOME/bin/phenix.clashscore"


def heavy(path):
    st = gemmi.read_structure(str(path)); st.remove_hydrogens()
    ch = max(st[0], key=lambda c: sum(1 for r in c if r.name.strip() in "ACGU"))
    return {(r.seqid.num, a.name): np.array([a.pos.x, a.pos.y, a.pos.z]) for r in ch for a in r}


def drift(a, b):
    A, B = heavy(a), heavy(b)
    k = sorted(set(A) & set(B))
    if not k:
        return float("nan")
    return float(np.sqrt(np.mean([np.sum((A[i] - B[i]) ** 2) for i in k])))


def clashscore(path):
    try:
        p = subprocess.run([PHENIX, str(path)], capture_output=True, text=True, timeout=900)
        for line in reversed(p.stdout.splitlines()):
            if "clashscore" in line:
                for tok in line.replace("=", " ").split():
                    try:
                        return float(tok)
                    except ValueError:
                        pass
    except Exception as e:
        print(f"    phenix failed on {path}: {e}")
    return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--variants", nargs="+", required=True, help="label=dir")
    ap.add_argument("--scores", nargs="+", required=True, help="label=scores.tsv (finalised coords)")
    ap.add_argument("--picks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-drift", type=float, default=1.5)
    ap.add_argument("--ost", help="TSV from ost_qc_tsv.py; OST 0/0/0 becomes a HARD gate")
    a = ap.parse_args()

    # 🚨 OST gate. On this target the UNRESTRAINED minimiser resolved clashes by deforming a base
    # ring (A231 ring bonds 1.58-1.68 A vs 1.41 expected; U222 1.94-2.10 vs 1.38), identically at
    # iter=100 and iter=2000 -- a clashscore win bought with broken covalent geometry. Phenix
    # clashscore is blind to it. So OST 0/0/0 is a hard eligibility requirement, not a report.
    ostmap = {}
    if a.ost:
        for r in csv.DictReader(open(a.ost), delimiter="\t"):
            ostmap[(r["variant"], int(r["rank"]))] = r

    variants = dict(v.split("=", 1) for v in a.variants)
    scmap = {}
    for s in a.scores:
        lab, p = s.split("=", 1)
        scmap[lab] = {Path(r["file"]).name.split("_pdb")[0]: r
                      for r in csv.DictReader(open(p), delimiter="\t")}
    picks = {p["slot"]: p for p in json.loads(Path(a.picks).read_text())["picks"]}

    rows = []
    for slot in sorted(picks):
        rank = f"rank_{slot:02d}"
        rawf = Path(a.raw) / f"{rank}_pdb.pdb"
        needs_gsite = bool(picks[slot].get("gsite_exact"))
        cand = [("raw", rawf, 0.0)]
        for lab, d in variants.items():
            f = Path(d) / f"{rank}_pdb.pdb"
            if not f.exists():
                f = Path(d) / f"{rank}_pdb.openmm.pdb"
            if f.exists():
                cand.append((lab, f, drift(rawf, f)))
        print(f"\n{rank}  (slot {slot}: {picks[slot]['reason']})")
        best, info = None, []
        for lab, f, dr in cand:
            cs = clashscore(f)
            sc = scmap.get(lab, {}).get(rank)
            gs = (sc.get("gsite_exact") == "1") if sc else None
            core = float(sc["core_rmsd"]) if sc and sc.get("core_rmsd") else float("nan")
            noop = (lab != "raw" and dr <= 0.1)
            fid = (dr <= a.max_drift)
            feat = (not needs_gsite) or (lab == "raw") or bool(gs)
            o = ostmap.get((lab, slot))
            ost_clean = (o["ost_clean"] == "1") if o else None
            ostr = f"{o['bad_bonds']}/{o['bad_angles']}/{o['clashes']}" if o else "?"
            cs_ok = (cs == cs and cs < 30.0)      # repo bundle gate
            ok = (not noop and fid and feat and cs_ok and (ost_clean is not False))
            info.append(dict(variant=lab, file=str(f), clashscore=cs, drift=round(dr, 3),
                             core_rmsd=core, gsite=gs, noop=noop, fidelity_ok=fid,
                             feature_ok=feat, ost=ostr, ost_clean=ost_clean,
                             clashscore_ok=cs_ok, eligible=ok))
            flags = "".join(["N" if noop else "-", "F" if not fid else "-",
                             "G" if not feat else "-", "O" if ost_clean is False else "-",
                             "C" if not cs_ok else "-"])
            print(f"    {lab:<8s} clash={cs:7.2f} drift={dr:5.2f} core={core:5.2f} "
                  f"gsite={'Y' if gs else ('n' if gs is not None else '?')} "
                  f"ost={ostr:<8s} flags={flags} {'ELIGIBLE' if ok else 'rejected'}")
            if ok and (best is None or (cs == cs and cs < best["clashscore"])):
                best = info[-1]
        if best is None:
            print("    !! NO ELIGIBLE VARIANT for this slot -- the candidate must be REPLACED, "
                  "not shipped. Flags: N=no-op F=fidelity G=feature-lost O=OST-dirty C=clashscore")
            best = dict(info[0], variant="NONE-ELIGIBLE")
        print(f"    -> SHIP {best['variant']}  clashscore {best['clashscore']:.2f}")
        rows.append(dict(slot=slot, reason=picks[slot]["reason"], shipped=best["variant"],
                         shipped_file=best["file"], clashscore=best["clashscore"],
                         drift=best["drift"], core_rmsd=best["core_rmsd"],
                         gsite=best["gsite"], needs_gsite=needs_gsite, variants=info))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=2))
    print(f"\nwrote {a.out}")
    cs = [r["clashscore"] for r in rows if r["clashscore"] == r["clashscore"]]
    print(f"clashscore across the shipped set: min {min(cs):.2f} max {max(cs):.2f} "
          f"(gate < 30)  |  G-site preserved on {sum(1 for r in rows if r['gsite'])} slots")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
