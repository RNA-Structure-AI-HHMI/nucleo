#!/usr/bin/env python3
"""Build templates from listed CIF structures.

There is no existing CIF->template-CSV tool, so this adapts the alignment +
coord-mapping + CSV-writer machinery from scripts/kamitbm_search.py. Instead of
a Kaggle2 homology search, the template structures are specified directly: each
(cif, chain) becomes one template slot. The query (R2390) sequence is read from
bare_input.json; the target's C1' coords are mapped onto query positions via
Bio.Align global alignment (unaligned positions left empty/NaN, MMseqs-style,
for the model to mask).

Usage:
  python3 build_manual_templates.py \\
    --input_json fleet_inputs/R2390/bare_input.json \\
    --template 9CBU:N:manual_templates/cif/9CBU.cif \\
    --template 9CBW:N:manual_templates/cif/9CBW.cif \\
    --output fleet_inputs/R2390/A.templates.manual.csv
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import gemmi
import numpy as np

# Reuse the aligner / coord-adaptation / CSV-writer from the repo-level kamitbm tool.
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))
from kamitbm_search import build_aligner, adapt_template_to_query, write_chain_csv, parse_rna_chains  # noqa: E402

RNA_BASES = {"A", "U", "G", "C"}


def extract_chain_seq_coords(cif: Path, chain: str) -> tuple[str, np.ndarray]:
    """Return (sequence, C1' coords[N,3]) for the standard RNA residues of `chain`."""
    st = gemmi.read_structure(str(cif))
    st.setup_entities()
    model = st[0]
    chains = [c for c in model if c.name == chain]
    if not chains:
        raise SystemExit(f"chain {chain} not found in {cif}")
    seq, coords = [], []
    for r in chains[0]:
        a = r.find_atom("C1'", "*")
        if a is None:
            continue
        name = r.name.strip()
        if name not in RNA_BASES:
            # A modified base with C1' would desync seq/coords if silently dropped;
            # 9CB* have none, but guard loudly rather than corrupt the mapping.
            raise SystemExit(f"non-standard RNA residue {name!r} in {cif}:{chain} — handle explicitly")
        seq.append(name)
        coords.append([a.pos.x, a.pos.y, a.pos.z])
    return "".join(seq), np.asarray(coords, dtype=float)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_json", required=True, type=Path)
    ap.add_argument("--template", action="append", required=True,
                    help="LABEL:CHAIN:CIFPATH (repeatable; one slot per template). "
                         "Paths are relative to the project dir if not absolute.")
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--fill_gaps", action="store_true",
                    help="Interpolate unaligned positions (default OFF: empty cells).")
    args = ap.parse_args()

    proj = args.input_json.resolve().parents[2]  # fleet_inputs/<TARGET>/bare_input.json -> project dir
    input_json = json.loads(args.input_json.read_text())
    target_name = input_json[0]["name"]
    rna_chains = parse_rna_chains(input_json)
    if len(rna_chains) != 1:
        raise SystemExit(f"this builder handles single-chain targets; got {len(rna_chains)} RNA chains")
    fleet_letter, query_seq = rna_chains[0]

    aligner = build_aligner()
    picks = []
    for spec in args.template:
        label, chain, cifpath = spec.split(":", 2)
        cif = Path(cifpath)
        if not cif.is_absolute():
            cif = proj / cif
        tseq, tcoords = extract_chain_seq_coords(cif, chain)
        adapted = adapt_template_to_query(query_seq, tseq, tcoords, aligner, fill_gaps=args.fill_gaps)
        raw = aligner.score(query_seq, tseq)
        sim = raw / (2.0 * min(len(query_seq), len(tseq)))  # match_score=2 -> ~1.0 at full identity
        n_filled = int(np.sum(~np.isnan(adapted[:, 0])))
        print(f"  {label} (chain {chain}, len {len(tseq)}): sim={sim:.4f}, "
              f"filled {n_filled}/{len(query_seq)} query positions")
        picks.append((label, float(sim), adapted))

    write_chain_csv(args.output, target_name, fleet_letter, multi_chain=False,
                    sequence=query_seq, picks=picks, n_templates=len(picks))
    # source column comes out as "kamitbm" from write_chain_csv; rewrite to "manual_cif".
    import pandas as pd
    df = pd.read_csv(args.output, dtype=str)
    for k in range(1, len(picks) + 1):
        df[f"source_{k}"] = "manual_cif"
    df.to_csv(args.output, index=False)
    print(f"-> {args.output} ({len(picks)} template slots: {[p[0] for p in picks]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
