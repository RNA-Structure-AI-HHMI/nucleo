#!/usr/bin/env python3
"""Re-inject the 5'-terminal phosphate (P/OP1/OP2) onto residue 1 of every relaxed ensemble model,
rebuilt cleanly on the RELAXED sugar via NeRF (scripts/rebuild_5p_phosphate.rebuild_phosphate) so
the P-O5' bond/angle stay valid (OST-clean) — unlike a raw-coord transplant.

WHY: the CASP RNA model check compares atoms POSITIONALLY against the official template, whose res 1
starts P/OP1/OP2/O5'/... A model whose res 1 starts at O5' (bare 5'-OH) mis-registers every atom ->
"not found in the template" -> the whole file is rejected. Accepted RNA submissions (earlier CASP17 targets) carry
P/OP1/OP2 on res 1. (OP3 omitted — optional, an earlier CASP17 submission was accepted without it.)

Source of the raw phosphate geometry: each rank's RAW prediction CIF (from selected.tsv, so swaps are
respected). Modifies ensemble/final/model_NN.pdb in place (inserts P/OP1/OP2 just before res-1 O5').

Usage: reinject_5p_phosphate.py [--selected ensemble/selected.tsv]
"""
import os, sys, csv, argparse
import numpy as np, gemmi
HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE); ENS = os.path.join(PROJ, "ensemble")
sys.path.insert(0, os.path.join(PROJ, "..", ".."))  # repo root for scripts.rebuild_5p_phosphate
from scripts.rebuild_5p_phosphate import rebuild_phosphate


def raw_res1(cif):
    """Return ({O5',C5',C4'}:xyz, {P,OP1,OP2}:xyz, bfac_of_P) for res 1 of the RAW prediction."""
    st = gemmi.read_structure(cif); ch = max(st[0], key=lambda c: sum(1 for r in c))
    r1 = next(r for r in ch if r.seqid.num == 1)
    frame, phos, bf = {}, {}, 80.0
    for a in r1:
        nm = a.name.strip()
        if nm in ("O5'", "C5'", "C4'"):
            frame[nm] = (a.pos.x, a.pos.y, a.pos.z)
        if nm in ("P", "OP1", "OP2"):
            phos[nm] = (a.pos.x, a.pos.y, a.pos.z)
            if nm == "P": bf = a.b_iso
    return frame, phos, bf


def pdb_atoms(path):
    return [l for l in open(path) if l.startswith("ATOM")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ens-dir", default=ENS, help="working dir holding selected.tsv + final/")
    ap.add_argument("--selected", default=None)
    args = ap.parse_args()
    ens = args.ens_dir
    if args.selected is None:
        args.selected = os.path.join(ens, "selected.tsv")
    rows = {int(r["rank"]): r for r in csv.DictReader(open(args.selected), delimiter="\t")}
    done = 0
    for rk, r in rows.items():
        nn = f"model_{rk:02d}"; pdb = os.path.join(ens, "final", nn + ".pdb")
        if not os.path.exists(pdb):
            # a rank whose relax failed outright (e.g. OpenMM NaN) has no final/ model; skip it rather
            # than aborting the batch and leaving every later rank un-injected
            print(f"  {nn}: no final/ model (relax failed?) — SKIP"); continue
        raw_frame, raw_phos, bf = raw_res1(os.path.join(PROJ, r["path"]))
        if not (len(raw_phos) == 3 and len(raw_frame) == 3):
            print(f"  {nn}: raw phosphate/frame incomplete — SKIP"); continue
        # idempotent: strip any existing 5'-phosphate atoms from res 1 first
        lines = [l for l in open(pdb).read().splitlines()
                 if not (l.startswith("ATOM") and int(l[22:26]) == 1
                         and l[12:16].strip() in ("P", "OP1", "OP2", "OP3"))]
        # relaxed res-1 frame + all heavy atoms
        rel_frame = {}; heavy = []
        for l in lines:
            if not l.startswith("ATOM"): continue
            nm = l[12:16].strip(); xyz = (float(l[30:38]), float(l[38:46]), float(l[46:54]))
            heavy.append(xyz)
            if int(l[22:26]) == 1 and nm in ("O5'", "C5'", "C4'"):
                rel_frame[nm] = xyz
        if len(rel_frame) != 3:
            print(f"  {nn}: relaxed res-1 frame incomplete — SKIP"); continue
        newp = rebuild_phosphate(raw_frame, raw_phos, rel_frame, heavy)
        # build P/OP1/OP2 ATOM lines using the res-1 O5' line as a formatting template
        o5 = next(l for l in lines if l.startswith("ATOM") and int(l[22:26]) == 1 and l[12:16].strip() == "O5'")
        def mk(name, xyz, elem):
            nm = f" {name:<3s}" if len(name) < 4 else name
            return (o5[:12] + nm + o5[16:30] + f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}" +
                    f"{1.00:6.2f}{bf:6.2f}" + o5[66:76] + f"{elem:>2s}" + o5[78:])
        ins = [mk("P", newp["P"], "P"), mk("OP1", newp["OP1"], "O"), mk("OP2", newp["OP2"], "O")]
        # insert before the first res-1 ATOM line; renumber serials
        out, inserted = [], False
        for l in lines:
            if (not inserted) and l.startswith("ATOM") and int(l[22:26]) == 1:
                out.extend(ins); inserted = True
            out.append(l)
        # renumber ATOM serials 1..N
        n = 0; final = []
        for l in out:
            if l.startswith("ATOM"):
                n += 1; l = l[:6] + f"{n:>5}" + l[11:]
            final.append(l)
        open(pdb, "w").write("\n".join(final) + "\n")
        done += 1
    print(f"re-injected P/OP1/OP2 on res 1 of {done}/{len(rows)} models -> {os.path.join(ens,'final')}")


if __name__ == "__main__":
    main()
