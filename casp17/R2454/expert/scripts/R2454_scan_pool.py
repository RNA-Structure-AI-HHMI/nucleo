#!/usr/bin/env python3
"""Scan the whole R2454 pool with the validated detectors (no DSSR/Phenix -- pure geometry).

Purpose: establish what the EXISTING pool can already supply, before spending any GPU.
The R2453 campaign's v7 bundle came from mining the pool, not from new modelling, and
every ITT arm it ran was beaten by a model that already existed.
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import R2454_g4 as G
import R2454_score as S

files = [l.strip() for l in open(sys.argv[1]) if l.strip()]
env = S.load_envelope()
out, errs = [], []
t0 = time.time()
for i, f in enumerate(files, 1):
    try:
        gates, ranks, rep = S.score(f, env, run_phenix=False)
    except Exception as e:
        errs.append((f, str(e).replace("\n", " ")[:150])); continue
    out.append(dict(file=f, passed_nonclash=all(gates.values()), gates=gates,
                    taper=rep["taper_L1_L3"], areas=rep["areas"], hb=rep["hoogsteen_total"],
                    n_c2=rep["n_core_c2endo"], c2=rep["core_c2endo"],
                    n_syn=rep["n_core_syn"], syn=rep["core_syn"], syn_layers=rep["syn_layers"],
                    n_ambig=rep["n_core_chi_ambiguous"],
                    plan_rms=rep["planarity_rms"], tilt=rep["max_tilt"],
                    inv=rep["inverted_stereocentres"], brk=rep["chain_breaks"],
                    A16h=round(rep["A16"]["height"],2), A16l=round(rep["A16"]["lateral"],2),
                    r_A16_z=ranks["r_A16_z"]))
    if i % 400 == 0:
        print(f"  {i}/{len(files)}  ({time.time()-t0:.0f}s)", flush=True)
json.dump(dict(rows=out, errors=errs), open(sys.argv[2], "w"))
print(f"scored {len(out)}, unmeasurable {len(errs)}, {time.time()-t0:.0f}s")
