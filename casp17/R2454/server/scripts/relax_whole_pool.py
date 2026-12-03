#!/usr/bin/env python3
"""Relax the ENTIRE prediction pool, so the gate and the selection see the coordinates that ship.

Why this exists. The first pass scored and gated 3,090 RAW predictions, picked 5, and relaxed only
those 5. Measured consequence (scripts/gate_prerelax_bias.py): of the 24 highest-confidence R2453
near-miss models -- 3 tetrads but 22-23 of 24 Hoogsteen bonds -- **14 (58%) close the missing bonds
under exactly the relax recipe the picks got**. Those models had pLDDT 89.3-92.4, HIGHER than four of
the five models actually shipped. Extrapolated over the 387 near-miss models, ~226 further candidates
were eligible and never considered: an ~84% expansion of the R2453 candidate set.

These are 22-nt RNAs, so relaxing everything is cheap (~3 s/model, embarrassingly parallel). This
script relaxes every prediction at each requested iteration count and writes the results next to the
originals, so score_g4_pool.py can then be pointed at the relaxed pool and selection re-run on the
coordinates that will actually be delivered.

Usage:
  python3 relax_whole_pool.py --iters 100,500 --jobs 24 [--target R2453] [--limit N]
"""
from __future__ import annotations
import argparse, os, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
REPO = Path("$NUCLEO_REPO")
WORKER = REPO / "runner" / "_postprocess_openmm_worker.py"


def relax_one(args):
    src, iters = args
    src = Path(src)
    out = src.parent / f"{src.stem}.relax{iters}.pdb"
    if out.exists() and out.stat().st_size > 1000:
        return (str(out), "cached")
    cmd = ('eval "$(mamba shell hook --shell bash)" && mamba activate nucleo_openmm && '
           f'python3 "{WORKER}" --input "{src}" --output "{out}" --k 0.0 --iter {iters}')
    try:
        subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        return (str(out), "timeout")
    return (str(out), "ok" if out.exists() and out.stat().st_size > 1000 else "failed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", default="100,500")
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--target", default=None)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    pdbs = [p for p in (PROJ / "pool").rglob("*_sample_*.pdb")
            if ".relax" not in p.name and ".openmm" not in p.name]
    if a.target:
        pdbs = [p for p in pdbs if a.target in str(p)]
    pdbs.sort()
    if a.limit:
        pdbs = pdbs[:a.limit]

    iters = [int(x) for x in a.iters.split(",")]
    jobs = [(str(p), it) for it in iters for p in pdbs]
    print(f"[relax-pool] {len(pdbs)} predictions x {len(iters)} iteration counts "
          f"= {len(jobs)} OpenMM runs, {a.jobs} workers")

    t0 = time.time()
    counts = {"ok": 0, "cached": 0, "failed": 0, "timeout": 0}
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        futs = [ex.submit(relax_one, j) for j in jobs]
        for n, f in enumerate(as_completed(futs), 1):
            _, st = f.result()
            counts[st] = counts.get(st, 0) + 1
            if n % 250 == 0:
                el = time.time() - t0
                print(f"  {n}/{len(jobs)}  {el/60:.1f} min elapsed, "
                      f"~{el/n*(len(jobs)-n)/60:.1f} min left   {counts}")
    print(f"\n[relax-pool] done in {(time.time()-t0)/60:.1f} min: {counts}")


if __name__ == "__main__":
    main()
