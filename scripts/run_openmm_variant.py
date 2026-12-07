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

"""Run OpenMM relaxation on a 5-rank PDB bundle.

Usage:
    python run_openmm_variant.py \
        --input-dir /path/to/source \
        --input-glob 'rank_*.pdb' \
        --out-dir /path/to/openmm_out \
        --model-family v1

Writes one OpenMM-relaxed PDB per input rank under `out-dir`. Uses
`runner/postprocess._run_openmm`, which runs the OpenMM worker with the
current Python interpreter (run it in an env that has OpenMM).
"""

from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from runner.postprocess import _run_openmm, OPENMM_ITER_BY_FAMILY


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--input-glob", default="rank_*.pdb")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model-family", default="v1", choices=["v1", "auto"])
    ap.add_argument("--openmm-iter", type=int, default=None)
    ap.add_argument("--openmm-k", type=float, default=0.0)
    # Pin named residues to their INPUT positions during minimisation. The minimiser compacts an
    # UNCONSTRAINED dangling segment (a free 5' tag can travel tens of A and thread through a loop of
    # the core); a threading is topological, so no amount of further minimisation undoes it.
    ap.add_argument(
        "--restrain-atoms",
        nargs="*",
        default=None,
        help="residues to pin, as CH:RES or CH:RES:ATOM (e.g. A:1 A:2 ... A:10)",
    )
    ap.add_argument(
        "--flat-radius",
        type=float,
        default=0.0,
        help="if > 0, the restraint is FLAT-BOTTOM: free within this radius (A). A hard pin "
        "(radius 0) freezes the pinned/free boundary and can leave OST bad bonds there; a "
        "flat bottom lets local geometry relax.",
    )
    ap.add_argument(
        "--k-atoms",
        type=float,
        default=83680.0,
        help="positional restraint stiffness kJ/mol/nm^2 (default 83680 = 200 kcal/mol/A^2)",
    )
    ap.add_argument(
        "--chirality-guard",
        action="store_true",
        help="penalise C3' chiral-volume inversion during minimization. OFF by default so "
        "results stay comparable with relaxes run without the guard.",
    )
    ap.add_argument(
        "--ribose-chirality-guard",
        action="store_true",
        help="guard all four ribose centres (C1', C2', C3', C4'; PLAYBOOK RLX-09). OFF by default.",
    )
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    inputs = sorted(args.input_dir.glob(args.input_glob))
    if not inputs:
        sys.exit(f"[error] no inputs under {args.input_dir}/{args.input_glob}")
    print(f"[run_openmm_variant] openmm: {len(inputs)} inputs from {args.input_dir}")
    iter_n = args.openmm_iter or OPENMM_ITER_BY_FAMILY[args.model_family]

    results = []
    for inp in inputs:
        # Output preserves the rank name (rank_NN_pdb.pdb stays rank_NN_pdb.pdb)
        out = args.out_dir / inp.name.replace(".refined.with_op3", "").replace(".pdb", ".openmm.pdb")
        t0 = time.time()
        ok, err = _run_openmm(
            inp,
            out,
            model_family=args.model_family,
            k_rest=args.openmm_k,
            max_iter=iter_n,
            restrain_atoms=args.restrain_atoms,
            k_atoms=args.k_atoms,
            restrain_atoms_flat_radius_A=args.flat_radius,
            chirality_guard=args.chirality_guard,
            ribose_chirality_guard=args.ribose_chirality_guard,
            timeout=3600,
        )
        dt = time.time() - t0
        size = out.stat().st_size if out.exists() else 0
        results.append(
            {
                "input": str(inp),
                "output": str(out),
                "ok": ok,
                "err": err,
                "wall_s": round(dt, 1),
                "size": size,
            }
        )
        print(f"  {inp.name} -> {out.name}: ok={ok} wall={dt:.0f}s size={size}")
    (args.out_dir / "openmm_variant_results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
