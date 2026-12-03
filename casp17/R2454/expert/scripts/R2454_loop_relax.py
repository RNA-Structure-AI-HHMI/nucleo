#!/usr/bin/env python3
"""Core-frozen loop relax: fix what is broken, keep what is already right.

The raw pool contains models whose CORE is reference-exact (taper 10.33 vs 10.63,
diagonals 4.88/4.48/3.53 vs 4.89/4.41/3.53) but which clash at 12-61. Localising those
clashes with Phenix shows they are overwhelmingly a LOOP residue (A6, A11, U7, C5) driven
into core backbone -- not core-core. Whole-molecule relax therefore trades away the one
thing we cannot otherwise generate in order to fix something local.

This freezes the 12 core guanines and minimises only the loops.
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import R2454_g4 as G
import R2454_relax as R
import R2454_score as S

CORE = set(G.CORE)

def geom(path):
    ch, _ = G.load_chain(path)
    st = G.stack_geometry(ch)
    dg = []
    for t in G.REGISTER:
        n, cyc, _ = G.count_hoogsteen(ch, t)
        o6 = [G._atom(G._res(ch, r), "O6") for r in cyc]
        dg.append(float((np.linalg.norm(o6[0]-o6[2]) + np.linalg.norm(o6[1]-o6[3]))/2))
    rep = G.report(path)
    return dict(hb=rep["hoogsteen_total"], areas=[round(a,1) for a in st["areas"]],
                taper=round(st["taper_L1_L3"],2), diag=[round(d,2) for d in dg],
                nC2=rep["n_core_c2endo"], inv=len(rep["inverted_stereocentres"]),
                brk=len(rep["chain_breaks"]),
                A16z=round(float(np.hypot((rep["A16"]["height"]-0.12)/0.83,
                                          (rep["A16"]["lateral"]-11.06)/0.49)),1))

def show(tag, path, cs=None):
    g = geom(path)
    print(f"  {tag:22s} HB {g['hb']}/24  areas {'/'.join(map(str,g['areas'])):>18s}  "
          f"taper {g['taper']:6.2f}  diag {'/'.join(map(str,g['diag'])):>18s}  "
          f"nC2 {g['nC2']}  A16z {g['A16z']:4.1f}  clash {'--' if cs is None else f'{cs:.2f}'}")
    return g

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--no-whole", action="store_true",
                    help="skip the whole-molecule contrast relax (already established "
                         "over 27 models: mean taper 3.58, 4/26 passing)")
    ap.add_argument("--no-raw-clash", action="store_true",
                    help="skip Phenix on the raw input (already in the pool scan)")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    print("REFERENCE   areas 52.9/50.2/42.3   taper 10.63+-0.80   diag 4.89/4.41/3.53   nC2 1\n")
    def unique_stem(path, i):
        """Output stem that cannot collide.

        Pool arms emit IDENTICAL basenames -- `R2454_seed_303_sample_7.pdb` exists in six
        different arms. Naming outputs by basename alone silently overwrote 5 of 28 models
        in the slot1 stage and would have lost 116 of 179 here. The arm directory is what
        distinguishes them, so it goes in the name, plus a zero-padded index so the mapping
        back to the input list is exact.
        """
        parts = path.split(os.sep)
        arm = "unk"
        for j, p in enumerate(parts):
            if p == "pool" and j + 1 < len(parts):
                arm = parts[j + 1]
                if j + 2 < len(parts):
                    arm = f"{arm}__{parts[j + 2]}"
                break
        arm = arm.replace("R2454_regA", "").replace("calibrated_20260424_re0512_msa_both", "cal")
        arm = arm.replace("exact_balanced_20260723", "exb").replace("atomtpl", "atpl").strip("_")
        return f"m{i:03d}_{arm}_{os.path.splitext(os.path.basename(path))[0]}"[:120]

    out, failed = [], []
    for i, inp in enumerate(a.inputs, 1):
        base = unique_stem(inp, i)
        print(f"{base}", flush=True)
        try:
            r0 = show("raw", inp, None if a.no_raw_clash else S.clashscore(inp))
            stripped = os.path.join(a.outdir, f"{base}.nop.pdb")
            kept = R.strip_5p(inp, stripped)

            # Core-frozen loop relax, with a RETRY LADDER.
            # These inputs are raw predictions carrying severe loop overlaps -- initial
            # potential energies up to 3.7e6 kJ/mol -- and the minimiser can produce NaN
            # coordinates from such a start, especially with a stiff chiral guard on top.
            # Soften the guard rather than abandon the model; only drop it as a last
            # resort, and flag any model that needed that so its chirality is re-checked.
            o1 = os.path.join(a.outdir, f"{base}.loopfix.pdb")
            note = ""
            for kchi in (1.0e9, 1.0e7, 0.0):
                try:
                    R.minimise(stripped, o1, specs=None, iters=a.iters, freeze_res=CORE,
                               chiral_guard=(kchi > 0), chiral_k=kchi or 1.0)
                    note = "" if kchi == 1.0e9 else f" [chiral_k={kchi:g}]"
                    break
                except Exception as e:
                    if kchi == 0.0:
                        raise
                    print(f"    retry: {type(e).__name__} at chiral_k={kchi:g}", flush=True)
            R.restore_5p(o1, kept, inp)
            r1 = show("core-frozen loop" + note, o1, S.clashscore(o1))

            if a.no_whole:
                r2 = {"skipped": True}
            else:
             o2 = os.path.join(a.outdir, f"{base}.wholerelax.pdb")
             try:
                R.minimise(stripped, o2, specs=None, iters=a.iters)
                R.restore_5p(o2, kept, inp)
                r2 = show("whole-molecule", o2, S.clashscore(o2))
             except Exception as e:
                r2 = {"error": f"{type(e).__name__}: {e}"}
                print(f"  whole-molecule          FAILED: {type(e).__name__}", flush=True)

            out.append(dict(input=inp, raw=r0, loopfix=r1, whole=r2, note=note.strip()))
        except Exception as e:                      # one bad model must not kill the batch
            failed.append(dict(input=inp, error=f"{type(e).__name__}: {str(e)[:200]}"))
            print(f"  !! SKIPPED: {type(e).__name__}: {str(e)[:120]}", flush=True)
        print(flush=True)
        json.dump(dict(rows=out, failed=failed),
                  open(os.path.join(a.outdir, "loop_relax.json"), "w"), indent=1)
    print(f"completed {len(out)}, failed {len(failed)}")
