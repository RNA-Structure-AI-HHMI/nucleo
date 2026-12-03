"""Build a 4-slot fleet-input templates CSV for R2341 from 4 PDBs from the
research agent's brief.

The 4 PDBs (9C2K, 9E7G, 9E7D, 9E7E) are all BL3-6 Fab co-crystals of
HIV-1 RRE SL-IIB variants (9C75 was dropped as a near-duplicate of 9E7G).
Each has a 72-nt RNA chain (auth_asym_id 'R').
We align each PDB's RNA sequence to the R2341 query sequence and transfer
C1' coords to the aligned R2341 positions; unaligned positions remain empty
(MMseqs-style mask cells).

Matches the fleet-input CSV schema used by inference/dataloader_rna.py
(read_templates): for each template slot k (1..5), columns x_k, y_k, z_k
(C1' coords), template_id_k, similarity_k, noise_scale_k, source_k.

Usage:
  python3 projects/CAMPAIGN/scripts/build_5pdb_template_csv.py \\
      --bare projects/CAMPAIGN/fleet_inputs/R2341/bare_input.json \\
      --pdb_dir $PDB_RNA_DIR/all \\
      --out_csv projects/CAMPAIGN/fleet_inputs/R2341_5fresh/A.templates.csv \\
      --out_manifest projects/CAMPAIGN/fleet_inputs/R2341_5fresh/manifest.json
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.Align import PairwiseAligner


# Fixed candidate set + chain in each PDB (all use auth_asym_id 'R').
# 9C75 was dropped because its C1' RMSD vs 9E7G is only 1.5 A — structurally
# near-identical, and 9E7G already provides unique R2341[32..76] coverage.
CANDIDATES: list[tuple[str, str]] = [
    ("9C2K", "R"),
    ("9E7G", "R"),
    ("9E7D", "R"),
    ("9E7E", "R"),
]


def parse_chain_c1prime(pdb_path: Path, chain: str) -> tuple[str, np.ndarray]:
    """Parse a .pdb file and return (sequence, C1' coords[n_res,3]) for `chain`.

    Returns residues in ascending resid order. Sequence uses 1-letter codes
    (A/C/G/U). Skips non-ACGU residue names.
    """
    by_resid: dict[int, tuple[str, np.ndarray]] = {}
    with pdb_path.open() as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            if line[21] != chain:
                continue
            atom = line[12:16].strip()
            if atom != "C1'":
                continue
            resn = line[17:20].strip()
            if resn not in ("A", "C", "G", "U"):
                continue
            resid = int(line[22:26])
            x = float(line[30:38]); y = float(line[38:46]); z = float(line[46:54])
            by_resid[resid] = (resn, np.array([x, y, z], dtype=np.float32))
    if not by_resid:
        raise SystemExit(f"No C1' atoms parsed from {pdb_path} chain {chain}")
    ordered = sorted(by_resid.items())
    seq = "".join(r[1][0] for r in ordered)
    coords = np.stack([r[1][1] for r in ordered], axis=0)
    return seq, coords


def build_aligner() -> PairwiseAligner:
    """Local (Smith-Waterman) aligner.

    Returns the single highest-scoring contiguous block between the query
    (R2341, 186 nt) and the short template (72-nt PDB chain). R2341 contains
    a SL-IIB-equivalent region around the middle insert; local alignment finds
    that region while ignoring spurious sequence matches against the tRNA
    scaffold (R2341[1..30] and R2341[151..186]). All R2341 positions outside
    the best block remain unaligned → empty CSV cells.

    Asymmetric mismatch/gap penalties favour a tight, biologically meaningful
    block (cf. the ad-hoc penalties tested in the diagnostic alignment shown
    in target.md).
    """
    a = PairwiseAligner()
    a.mode = "local"
    a.match_score = 2
    a.mismatch_score = -1.5
    a.open_gap_score = -6
    a.extend_gap_score = -0.5
    return a


def adapt_template(query: str, tseq: str, tcoords: np.ndarray,
                   aligner: PairwiseAligner) -> tuple[np.ndarray, float, int]:
    """Project template C1' coords onto query positions via global alignment.

    Returns (coords[len(query),3] with NaN for unaligned positions,
             normalized similarity score,
             count of filled positions).
    """
    aln = next(iter(aligner.align(query, tseq)))
    new_coords = np.full((len(query), 3), np.nan, dtype=np.float32)
    for (q_start, q_end), (t_start, t_end) in zip(*aln.aligned):
        chunk = tcoords[t_start:t_end]
        if len(chunk) == (q_end - q_start):
            new_coords[q_start:q_end] = chunk
    norm = float(aln.score) / (2.0 * min(len(query), len(tseq)))
    n_filled = int(np.sum(~np.isnan(new_coords[:, 0])))
    return new_coords, norm, n_filled


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bare", required=True, type=Path,
                    help="bare_input.json — used to extract R2341 RNA query sequence.")
    ap.add_argument("--pdb_dir", required=True, type=Path,
                    help="Directory containing <PDB>.pdb files (PDB_RNA/all).")
    ap.add_argument("--out_csv", required=True, type=Path,
                    help="Output 5-slot templates CSV.")
    ap.add_argument("--out_manifest", required=True, type=Path,
                    help="Output manifest.json describing the picks.")
    args = ap.parse_args()

    bare = json.loads(args.bare.read_text())
    target = bare[0]["name"]
    # Single-chain RNA target (R2341): chain letter is "A"
    rna_block = bare[0]["sequences"][0]["rnaSequence"]
    query_seq = rna_block["sequence"]
    chain_letter = "A"
    print(f"[build_5pdb] target={target} query_len={len(query_seq)} chain={chain_letter}")

    aligner = build_aligner()
    picks: list[tuple[str, float, np.ndarray, int, int, list[tuple[int,int]]]] = []

    for pdb_id, pdb_chain in CANDIDATES:
        pdb_path = args.pdb_dir / f"{pdb_id}.pdb"
        if not pdb_path.exists():
            raise SystemExit(f"missing PDB: {pdb_path}")
        tseq, tcoords = parse_chain_c1prime(pdb_path, pdb_chain)
        coords, sim, n_filled = adapt_template(query_seq, tseq, tcoords, aligner)
        # extract contiguous filled runs in R2341 (1-indexed)
        filled = np.where(~np.isnan(coords[:, 0]))[0] + 1
        runs: list[tuple[int,int]] = []
        if len(filled):
            s = e = int(filled[0])
            for r in filled[1:]:
                r = int(r)
                if r == e + 1: e = r
                else: runs.append((s,e)); s = e = r
            runs.append((s,e))
        print(f"  {pdb_id} (chain {pdb_chain}, len={len(tseq)}): "
              f"sim={sim:.4f}, filled={n_filled}/{len(query_seq)}, runs={runs}")
        picks.append((pdb_id, sim, coords, n_filled, len(tseq), runs))

    # Build CSV
    n_templates = len(picks)
    cols = ["ID", "resname", "resid"]
    for k in range(1, n_templates + 1):
        cols += [f"x_{k}", f"y_{k}", f"z_{k}"]
    for k in range(1, n_templates + 1):
        cols += [f"template_id_{k}", f"similarity_{k}", f"noise_scale_{k}", f"source_{k}"]

    rows = []
    for i, base in enumerate(query_seq):
        resid = i + 1
        row = {"ID": f"{target}_{resid}", "resname": base, "resid": resid}
        for k, (pid, sim, coords, _, _, _) in enumerate(picks, start=1):
            x, y, z = coords[i]
            if np.isnan(x):
                row[f"x_{k}"] = ""; row[f"y_{k}"] = ""; row[f"z_{k}"] = ""
            else:
                row[f"x_{k}"] = float(x); row[f"y_{k}"] = float(y); row[f"z_{k}"] = float(z)
            row[f"template_id_{k}"] = pid
            row[f"similarity_{k}"] = float(sim)
            row[f"noise_scale_{k}"] = 0.05 if k == 1 else float(max(0.05, (1.0 - sim) * 0.5))
            row[f"source_{k}"] = "manual_RRE_SLII"
        rows.append(row)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=cols).to_csv(args.out_csv, index=False)
    print(f"\n[build_5pdb] CSV -> {args.out_csv}")

    manifest = {
        "target": target,
        "chain_letter": chain_letter,
        "query_len": len(query_seq),
        "n_templates": n_templates,
        "csv": str(args.out_csv.relative_to(args.out_csv.parent.parent)
                   if args.out_csv.parent.parent.exists() else args.out_csv),
        "templates": [
            {"slot": k, "pdb_id": pid, "pdb_chain": pchain,
             "template_len": tlen, "similarity_norm": float(sim),
             "n_filled_positions": nfill,
             "r2341_filled_runs": [[s, e] for s, e in runs]}
            for k, ((pid, sim, _, nfill, tlen, runs), (_, pchain))
            in enumerate(zip(picks, CANDIDATES), start=1)
        ],
        "source_note": "5 BL3-6 Fab co-crystals of HIV-1 RRE SL-IIB variants. "
                       "All 5 are in v341 train_pdb_ids.txt; provided as a "
                       "manual override of the 8UO6 single-template default.",
    }
    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.out_manifest.write_text(json.dumps(manifest, indent=2))
    print(f"[build_5pdb] manifest -> {args.out_manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
