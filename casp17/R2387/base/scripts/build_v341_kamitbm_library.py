#!/usr/bin/env python3
"""Build a kamitbm-format template library (train_sequences.csv + train_labels.csv)
from the v341 complex dataset, so scripts/kamitbm_search.py can search v341 as an
alternative template source to JohnTBM.

kamitbm_search.py expects, under --kaggle2_dir:
  train_sequences.csv : columns target_id, sequence, temporal_cutoff
  train_labels.csv    : columns ID (=<target_id>_<resid>), resname, resid, x_1, y_1, z_1

Source: release_data/rna_v341_complex/
  - v341_metadata.csv      -> per-chain RNA sequences + temporal_cutoff (candidate pool)
  - train_processed/<pdb_id>.pkl.gz -> AtomArray with C1' coords

We derive BOTH sequence and C1' coords from the AtomArray (C1'-resolved residues
only), guaranteeing len(sequence) == len(coords) per target — the invariant
kamitbm's find_similar_sequences requires.

Length-filter the pool to within the kamitbm length_ratio (default 0.3) of the
query length so we only open the pkls that can plausibly be picked.
"""
from __future__ import annotations
import argparse, gzip, pickle, sys
from pathlib import Path
from multiprocessing import Pool

import numpy as np
import pandas as pd

# nucleo must be importable to unpickle the AtomArray
import nucleo  # noqa: F401

# modified-RNA residue -> canonical base. Unknown 3-letter codes -> 'N'.
MOD_MAP = {
    "A": "A", "C": "C", "G": "G", "U": "U",
    "PSU": "U", "5MU": "U", "4SU": "U", "H2U": "U", "2MU": "U", "OMU": "U",
    "70U": "U", "UR3": "U", "5BU": "U", "DHU": "U",
    "1MA": "A", "2MA": "A", "MA6": "A", "6MZ": "A", "A2M": "A", "OMA": "A",
    "T6A": "A", "RIA": "A", "MIA": "A",
    "5MC": "C", "OMC": "C", "4OC": "C", "5IC": "C", "M5C": "C",
    "1MG": "G", "2MG": "G", "7MG": "G", "M2G": "G", "OMG": "G", "G7M": "G",
    "YYG": "G", "YG": "G", "GAO": "G",
}
DNA = {"DA", "DC", "DG", "DT", "DU", "DI"}


def extract_pdb(args):
    """Return list of (target_id, sequence, temporal_cutoff, coords[N,3]) for one pdb."""
    pdb_id, pkl_path, temporal = args
    try:
        with gzip.open(pkl_path, "rb") as f:
            obj = pickle.load(f)
        aa = obj["atom_array"]
    except Exception as e:
        return []
    mask = aa.atom_name == "C1'"
    if mask.sum() == 0:
        return []
    sub = aa[mask]
    out = []
    for ch in np.unique(sub.chain_id):
        cmask = sub.chain_id == ch
        cs = sub[cmask]
        order = np.argsort(cs.res_id, kind="stable")
        resn = cs.res_name[order]
        coord = cs.coord[order]
        seq_chars, dna_n, n_count = [], 0, 0
        for r in resn:
            if r in DNA:
                dna_n += 1
                seq_chars.append("N")
            else:
                c = MOD_MAP.get(str(r), "N")
                if c == "N":
                    n_count += 1
                seq_chars.append(c)
        L = len(seq_chars)
        if L < 1:
            continue
        if dna_n / L > 0.5:           # skip DNA chains
            continue
        if (L - n_count) / L < 0.5:   # skip if mostly-unmapped
            continue
        seq = "".join(seq_chars)
        tid = f"{pdb_id}_{ch}"
        out.append((tid, seq, temporal, np.asarray(coord, dtype=float)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v341_dir", type=Path,
                    default=Path("release_data/rna_v341_complex"))
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--query_len", type=int, required=True,
                    help="query length; pool is filtered to within --length_ratio")
    ap.add_argument("--length_ratio", type=float, default=0.3)
    ap.add_argument("--temporal_cutoff", default="2026-06-15",
                    help="drop library chains whose temporal_cutoff is after this")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    meta = pd.read_csv(args.v341_dir / "v341_metadata.csv", low_memory=False)
    rna = meta[meta["entity_type"].astype(str).str.lower().str.contains("rna", na=False)].copy()
    rna["seq"] = (rna["canonical_sequence"].astype(str)
                  .str.replace(":", "", regex=False)
                  .str.replace("T", "U", regex=False).str.upper())
    rna["L"] = rna["seq"].str.len()
    lo = args.query_len * (1 - args.length_ratio)
    hi = args.query_len / (1 - args.length_ratio)  # symmetric-ish; covers kamitbm filter
    cand = rna[(rna["L"] >= lo) & (rna["L"] <= hi)]
    cutoff = pd.to_datetime(args.temporal_cutoff)
    cand = cand[pd.to_datetime(cand["temporal_cutoff"], errors="coerce") <= cutoff]

    # one job per pdb (its pkl), carrying the earliest temporal_cutoff for that pdb
    proc_dir = args.v341_dir / "train_processed"
    jobs = []
    for pdb_id, grp in cand.groupby(cand["pdb_id"].astype(str).str.lower()):
        pkl = proc_dir / f"{pdb_id}.pkl.gz"
        if not pkl.exists():
            continue
        temporal = str(grp["temporal_cutoff"].min())
        jobs.append((pdb_id, str(pkl), temporal))
    print(f"[build] candidate chains (len {lo:.0f}-{hi:.0f}): {len(cand)} | "
          f"pdbs with pkl: {len(jobs)}", flush=True)

    results = []
    with Pool(args.workers) as pool:
        for r in pool.imap_unordered(extract_pdb, jobs, chunksize=8):
            results.extend(r)
    print(f"[build] extracted chains: {len(results)}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    seq_rows, label_rows = [], []
    for tid, seq, temporal, coord in results:
        if coord.shape[0] != len(seq):
            continue
        seq_rows.append({"target_id": tid, "sequence": seq,
                         "temporal_cutoff": temporal})
        for i, (base, xyz) in enumerate(zip(seq, coord), start=1):
            label_rows.append({"ID": f"{tid}_{i}", "resname": base, "resid": i,
                               "x_1": xyz[0], "y_1": xyz[1], "z_1": xyz[2]})
    pd.DataFrame(seq_rows).to_csv(args.out_dir / "train_sequences.csv", index=False)
    pd.DataFrame(label_rows).to_csv(args.out_dir / "train_labels.csv", index=False)
    print(f"[build] wrote {len(seq_rows)} sequences, {len(label_rows)} label rows "
          f"to {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
