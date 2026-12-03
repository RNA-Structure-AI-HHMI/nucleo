#!/usr/bin/env python3
"""Parallel scorer for the thousands-scale v2 pool.

Reuses the exact per-CIF logic from score_pool_m1435 (imported as a module, so the
metric definitions cannot drift) but multiprocesses over CIFs -- serial scoring of
~2,200 structures (DSSR + USalign + parse each) is ~2-3 h; this is ~10-15 min on a
multi-core node. Output TSV is byte-identical in schema to the serial scorer and is
sorted by file for determinism (order-independent, since selection re-sorts).

Usage:
  python3 score_parallel.py --pool <dir> --spec scorer_spec.json --out-dir <dir> [--jobs N]
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import score_pool_m1435 as S  # the single source of truth for the metrics


def score_one(args_tuple):
    cif_str, pool_str, spec = args_tuple
    from pathlib import Path as P
    cif = P(cif_str); pool = P(pool_str)
    cl = {c["name"]: c for c in spec["clauses"]}
    tmp = S.ROOT / "research" / "score_tmp" / f"w{abs(hash(cif_str)) % 9999}"
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        st, prot, rna, hets = S.load(cif)
    except Exception:
        return None
    if not prot:
        return None
    rp = tmp / "r.pdb"; S.write_rna_pdb(cif, rp)
    pr = S.dssr_pairs(rp)
    d_hit, d_tot = S.frac_pairs(pr, cl["duplex"]["positions"], "cWW")
    t_hit, t_tot = S.frac_triples(pr, cl["triples"]["positions"])
    ct = S.contacts(prot, rna)
    c = S.conf_for(cif)
    row = {
        "file": str(cif.relative_to(pool)),
        "cell": next((p for p in cif.parts if p.startswith(("A1_", "A2_", "contactspec"))), "?"),
        "seed": (re.search(r"seed_(\d+)", str(cif)) or [None, "?"])[1],
        "duplex_hit": d_hit, "triple_hit": t_hit,
        "duplex_frac": round(d_hit / d_tot, 3), "triple_frac": round(t_hit / t_tot, 3),
        "nppf_ade": S.nppf_flip(cif), "has_sam": int(bool(hets)), "n_contact": len(ct),
        "n_rrr": sum(1 for r in ct if 382 <= r <= 388),
        "n_mtd": sum(1 for r in ct if 1 <= r <= 291),
        "n_ka1": sum(1 for r in ct if 310 <= r <= 410 or 509 <= r <= 562),
        "n_idr": sum(1 for r in ct if 411 <= r <= 508),
        "z_centre": S.zone_contact(prot, rna, cl["reads_triplex_centre"]["rna_positions"]),
        "plddt": c.get("plddt"), "gpde": c.get("gpde"), "ptm": c.get("ptm"),
        "iptm": c.get("iptm"), "iface_iptm": S.iface_iptm(c),
    }
    g = []
    if d_hit < cl["duplex"]["threshold"]:
        g.append(f"duplex<{cl['duplex']['threshold']}")
    if t_hit < cl["triples"]["threshold"]:
        g.append(f"triples<{cl['triples']['threshold']}")
    if row["nppf_ade"] > 0:
        g.append("catalytic_pose")
    if row["has_sam"]:
        g.append("SAM_present")
    row["gate_fail"] = ",".join(g)
    row["gate_pass"] = int(not g)
    row["mode"] = ("MTD_contact" if row["n_mtd"] >= 10 else "KA1_only")
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--spec", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=16)
    args = ap.parse_args()
    spec = json.loads(args.spec.read_text())
    cifs = [str(c) for c in sorted(args.pool.rglob("*.cif"))
            if "fleet_top" not in str(c) and "_inputs" not in str(c)]
    print(f"scoring {len(cifs)} CIFs with {args.jobs} workers ...")
    work = [(c, str(args.pool), spec) for c in cifs]
    rows = []
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for i, r in enumerate(ex.map(score_one, work, chunksize=4)):
            if r is not None:
                rows.append(r)
            if (i + 1) % 200 == 0:
                print(f"  {i+1}/{len(cifs)} ...", flush=True)
    rows.sort(key=lambda r: r["file"])
    if not rows:
        print("NO PREDICTIONS SCORED"); return 1
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0])
    scored = args.out_dir / "scored.tsv"
    with scored.open("w") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + "\n")
    n_pass = sum(r["gate_pass"] for r in rows)
    print(f"\nscored {len(rows)} -> {scored}")
    print(f"gate PASS: {n_pass}/{len(rows)} ({n_pass/len(rows):.0%})")
    print("gate failures:", Counter(x for r in rows for x in r["gate_fail"].split(",") if x))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
