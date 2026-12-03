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

"""score_pool: evaluate a declarative per-target clause SPEC over a prediction pool.

The generic engine behind a per-target SPEC (a JSON file of clauses: positions + gate/rank/flag + weights),
so a target needs no scorer of its own. The engine runs the reusable detectors in `rna_detectors.py` and
emits one scored row per prediction: per-clause values + `valid` + `gate_pass` + `composite`. `select_picks.py` then turns that into
the BASE + EXPERT top-5.

SPEC schema (JSON):
{
  "target": "9OBM",
  "sequence": "GGUG...",                       # optional, for sanity logging
  "ligand": {"resname":"NMN","ring_atoms":[...],"amide_atoms":[...]},   # optional (holo)
  "diversity_tm": 0.85,
  "clauses": [
    {"name":"pk",     "type":"pairs",     "kind":"rank","weight":2.0,"positions":[[7,34],[8,33],...],"threshold":4},
    {"name":"triplex","type":"a_minor",   "kind":"rank","weight":1.0,"positions":[24,25,26,27,28]},
    {"name":"tetrad", "type":"multiplet", "kind":"gate","positions":[8,38,19,15],"coplanar":true},
    {"name":"p1",     "type":"pairs",     "kind":"flag","positions":[[1,13],[2,14],...]},
    {"name":"nad",    "type":"ligand_pocket","kind":"flag"}
  ]
}

Clause types -> detector:
  pairs            count_pairs  (helix / pseudoknot / kissing loop). value = n_formed/total.
  a_minor          a_minor      (A-minor / triplex). value = n_engaged/len(positions).
  multiplet        multiplet    (base triple / quartet). value = 1 if formed else n_hb_pairs/(k-1).
  stacking         stacked_pair over a list of [i,j] pairs. value = fraction stacked.
  ligand_pocket    ligand_pocket(ring,amide). value = clip(0.5*min(1,n_hb/2)+0.5*stacked).
  ligand_sandwich  ligand_sandwich(ring). value = 1 sandwich / 0.5 one-sided / 0 none.

clause kind:
  gate   hard necessary condition. value must pass `threshold` (pairs/a_minor: n>=threshold,
         default=all; multiplet: formed; ligand_*: value>0). A pred failing ANY gate -> gate_pass=0.
  rank   continuous; contributes weight*value to the composite (the ranker).
  flag   advisory; recorded, never gates, never in composite (use as a tiebreak by hand if wanted).

validity is ALWAYS evaluated (chain breaks / missing) -> `valid`. The composite ranks; selection
(select_picks.py --expert composite) applies gate_pass -> composite -> pLDDT, then valid as tiebreaks -> TM
diversity.

Usage:
  python score_pool.py --spec spec.json --pool pool.tsv --out scored.tsv [--no-dssr] [--workers N]
"""

from __future__ import annotations
import argparse, csv, json, os, sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"  # always 1: the pool is the parallel layer (one worker per slot); never slots x slots
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rna_detectors as D

_SPEC = None  # per-worker global (set in initializer)


def _job_slots():
    """CPU slots of this LSF job (LSB_DJOB_NUMPROC), else this process's CPU affinity: never the node's core count
    (a job spawning a thread per node core thrashes a shared node)."""
    n = os.environ.get("LSB_DJOB_NUMPROC", "")
    return int(n) if n.isdigit() and int(n) > 0 else max(1, len(os.sched_getaffinity(0)))


def _init(spec):
    global _SPEC
    _SPEC = spec


def _clause_value(clause, rna, lig, dz):
    """Return (value in [0,1], passed_gate_bool, detail_str)."""
    typ = clause["type"]
    pos = clause.get("positions", [])
    if typ == "pairs":
        n, tot, detail = D.count_pairs(rna, [tuple(p) for p in pos], dz["pairs"])
        val = n / tot if tot else 0.0
        thr = clause.get("threshold", tot)
        return val, (n >= thr), f"{n}/{tot}"
    if typ == "a_minor":
        n, detail = D.a_minor(rna, pos, dz["multiplets_resids"])
        val = n / len(pos) if pos else 0.0
        thr = clause.get("threshold", len(pos))
        return val, (n >= thr), f"{n}/{len(pos)}"
    if typ == "multiplet":
        mp = D.multiplet(rna, pos, dz["multiplets"], want_coplanar=clause.get("coplanar", False))
        val = 1.0 if mp["formed"] else (mp["n_hb_pairs"] / max(1, len(pos) - 1))
        return val, mp["formed"], f"hbp{mp['n_hb_pairs']}/cop{mp['coplanarity_rmsd']}/dssr{int(mp['dssr_hit'])}"
    if typ == "stacking":
        pairs = [tuple(p) for p in pos]
        n = sum(1 for i, j in pairs if D.stacked_pair(rna, i, j))
        val = n / len(pairs) if pairs else 0.0
        thr = clause.get("threshold", len(pairs))
        return val, (n >= thr), f"{n}/{len(pairs)}"
    if typ == "ligand_pocket":
        lg = _SPEC.get("ligand", {})
        npk, nhb, stk, ids = D.ligand_pocket(rna, lig, lg.get("ring_atoms", ()), lg.get("amide_atoms", ()))
        val = min(1.0, 0.5 * min(1.0, nhb / 2.0) + 0.5 * stk)
        return val, (val > 0), f"pk{npk}/hb{nhb}/stk{stk}"
    if typ == "ligand_sandwich":
        # needs the raw pdb; score_one handles it through the clause flag (placeholder here)
        return 0.0, True, "see_score_one"
    return 0.0, True, "unknown_type"


def score_one(pred):
    """The clause values, composite score and mean pLDDT of one pool row under the loaded SPEC; None when the
    structure has fewer than 5 nucleotides.
    """
    pdb = pred["pdb_path"]
    lig_res = (_SPEC.get("ligand") or {}).get("resname")
    rna, lig, rna_b, lig_b = D.parse_pdb(pdb, lig_resnames=[lig_res] if lig_res else None)
    if len(rna) < 5:
        return None
    do_dssr = not _SPEC.get("_no_dssr")
    if do_dssr:
        da = D.dssr_all(pdb)
        multi_resids = set().union(*da["multiplets"]) if da["multiplets"] else set()
        dz = {
            "pairs": da["pairs"],
            "multiplets": da["multiplets"],
            "multiplets_resids": multi_resids,
            "stacks": da["stacks"],
        }
    else:
        dz = {"pairs": set(), "multiplets": [], "multiplets_resids": set(), "stacks": []}

    out = dict(pred)  # carry pred_id/member/msa/plddt/...
    breaks, missing = D.validity(rna)
    out["breaks"], out["missing"] = breaks, missing
    out["valid"] = int(breaks == 0 and missing == 0)

    composite, gate_pass = 0.0, 1
    for c in _SPEC["clauses"]:
        # ligand_sandwich needs the pdb + dssr text directly
        if c["type"] == "ligand_sandwich":
            lg = _SPEC.get("ligand", {})
            r = D.ligand_sandwich(
                pdb, lg.get("resname", ""), lg.get("ring_atoms", ()), dssr_txt=da["raw"] if do_dssr else ""
            )
            val = 1.0 if r["sandwich"] else (0.5 if r["n_stack"] else 0.0)
            passed, detail = (val > 0), f"sand{int(r['sandwich'])}/n{r['n_stack']}"
        else:
            val, passed, detail = _clause_value(c, rna, lig, dz)
        out[f"cl_{c['name']}"] = round(val, 3)
        out[f"cl_{c['name']}_d"] = detail
        kind = c.get("kind", "rank")
        if kind == "gate" and not passed:
            gate_pass = 0
        if kind == "rank":
            composite += float(c.get("weight", 1.0)) * val
    out["gate_pass"] = gate_pass
    out["composite"] = round(composite, 4)
    out["plddt_bfac"] = round(sum(rna_b) / len(rna_b), 1) if rna_b else 0.0
    return out


def ranker_gaps(preds, pool_cols):
    """Problems that would leave a selector without its ranking field: a missing pool column, or a row with an empty
    plddt or an empty value for its cell's RANKBY field (gpde for ITT_contact, ptm for PDB-2)."""
    import selection as S

    bad = [f"pool has no {c!r} column" for c in ("pdb_path", "member", "plddt") if c not in pool_cols]
    if bad:
        return bad
    need = {}
    for r in preds:
        for fld in {"plddt", S.RANKBY.get(S._cell_of(r), "plddt")}:
            if str(r.get(fld) or "").strip() == "":
                need.setdefault(fld, []).append(r.get("pred_id") or r["pdb_path"])
    return [f"{len(ids)} rows have no {fld!r} value (first: {ids[0]})" for fld, ids in sorted(need.items())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--pool", required=True, help="pool TSV from build_pool.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-dssr", action="store_true")
    ap.add_argument(
        "--workers",
        type=int,
        default=_job_slots(),
        help="worker processes (default: this LSF job's slots, never the node's core count)",
    )
    args = ap.parse_args()

    spec = json.load(open(args.spec))
    spec["_no_dssr"] = args.no_dssr
    with open(args.pool) as f:
        rd = csv.DictReader(f, delimiter="\t")
        pool_cols = list(rd.fieldnames or [])
        preds = list(rd)
    bad = ranker_gaps(preds, pool_cols)
    if bad:
        sys.exit(f"ERROR {args.pool}: " + "; ".join(bad))
    print(
        f"scoring {len(preds)} preds against spec '{spec.get('target')}' "
        f"({len(spec['clauses'])} clauses, DSSR={'off' if args.no_dssr else 'on'})",
        flush=True,
    )

    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init, initargs=(spec,)) as ex:
        futs = {ex.submit(score_one, p): p for p in preds}
        for i, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            if r is not None:
                rows.append(r)
            if i % 50 == 0:
                print(f"  {i}/{len(preds)}", flush=True)
    if len(rows) < len(preds):
        print(f"  {len(preds) - len(rows)} preds not scored (fewer than 5 RNA residues parsed)", flush=True)

    rows.sort(key=lambda r: (-r["valid"], -r["gate_pass"], -r["composite"], -float(r.get("plddt") or 0)))
    base_cols = [
        "pred_id",
        "target",
        "msa",
        "member",
        "seed",
        "sample",
        "valid",
        "gate_pass",
        "composite",
        "plddt",
        "plddt_bfac",
        "breaks",
        "missing",
    ]
    clause_cols = []
    for c in spec["clauses"]:
        clause_cols += [f"cl_{c['name']}", f"cl_{c['name']}_d"]
    # Every pool column is carried through (gpde, ptm, chain_pair_gpde, ...): selection falls back to them when the
    # summary JSON is not beside pdb_path.
    extra = [c for c in pool_cols if c not in base_cols and c not in clause_cols and c != "pdb_path"]
    cols = base_cols + extra + clause_cols + ["pdb_path"]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    n_valid = sum(r["valid"] for r in rows)
    n_gate = sum(r["gate_pass"] for r in rows)
    print(f"wrote {args.out}: {len(rows)} scored | {n_valid} valid | {n_gate} pass gate", flush=True)


if __name__ == "__main__":
    main()
