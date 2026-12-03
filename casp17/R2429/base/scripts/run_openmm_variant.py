"""Run OpenMM-only OR Arena→OpenMM variants on a 5-rank PDB bundle.

Usage:
    python run_openmm_variant.py \
        --input-dir /path/to/source_or_arena_with_op3 \
        --input-glob 'rank_*.pdb' \
        --out-dir /path/to/openmm_out \
        --variant {arena_openmm | openmm_only} \
        --model-family v1

Writes one OpenMM-relaxed PDB per input rank under `out-dir`. Uses
`runner/postprocess._run_openmm` which subprocess-calls the
nucleo_openmm env worker.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

REPO = Path("$NUCLEO_REPO")
sys.path.insert(0, str(REPO))
from runner.postprocess import _run_openmm, OPENMM_ITER_BY_FAMILY

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--input-glob", default="rank_*.pdb")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--variant", choices=["arena_openmm","openmm_only"], required=True)
    ap.add_argument("--model-family", default="v1")
    ap.add_argument("--openmm-iter", type=int, default=None)
    ap.add_argument("--openmm-k", type=float, default=0.0)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    inputs = sorted(args.input_dir.glob(args.input_glob))
    if not inputs:
        sys.exit(f"[error] no inputs under {args.input_dir}/{args.input_glob}")
    print(f"[run_openmm_variant] {args.variant}: {len(inputs)} inputs from {args.input_dir}")
    iter_n = args.openmm_iter or OPENMM_ITER_BY_FAMILY.get(args.model_family, 100)

    results = []
    for inp in inputs:
        # Output preserves the rank name (rank_NN_pdb.pdb stays rank_NN_pdb.pdb)
        out = args.out_dir / inp.name.replace(".refined.with_op3", "").replace(".pdb", ".openmm.pdb")
        t0 = time.time()
        ok, err = _run_openmm(inp, out,
                              model_family=args.model_family,
                              k_rest=args.openmm_k,
                              max_iter=iter_n,
                              timeout=3600)
        dt = time.time() - t0
        size = out.stat().st_size if out.exists() else 0
        results.append({
            "input": str(inp), "output": str(out),
            "ok": ok, "err": err, "wall_s": round(dt, 1), "size": size,
        })
        print(f"  {inp.name} -> {out.name}: ok={ok} wall={dt:.0f}s size={size}")
    (args.out_dir / "openmm_variant_results.json").write_text(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
