#!/usr/bin/env python3
"""Build the R2390 PK-conditioning specialist input JSON.

The unconditioned fleet does NOT form the H-type pseudoknot (62/75 of the BASE pool form
0 PK pairs, none reach the gate) -- the 3' RBS tail sits 13-20 A from the P1 loop. To give
the AHS server a mechanism-correct (RBS-sequestered, functional holo) arm, force the
secondary structure via conditioning.contact_pairs on the contact-aware ITT checkpoint.

Forced 2D (analysis.md, 1-indexed, chain A):
  P1 stem      1-6 :: 13-18   ([1,18][2,17][3,16][4,15][5,14][6,13])
  H-type PK    7-11 :: 30-34  ([7,34][8,33][9,32][10,31][11,30])  <- the missing feature

NMN (CCD_NMN) is kept so the complex ckpt predicts the holo pocket alongside the forced
fold. MUST be run MSA-OFF (INV-58: MSA overrides the forced contacts and washes them out)
-> use fleet_specs/specialist_contact_msaoff.yaml.
"""
import json
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
OUT_DIR = PROJ / "fleet_inputs" / "specialist"
SEQ = "GGUGGGUUCUUCCUCGCCACGGUAAAAACAAGGA"

P1 = [[1, 18], [2, 17], [3, 16], [4, 15], [5, 14], [6, 13]]
PK = [[7, 34], [8, 33], [9, 32], [10, 31], [11, 30]]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # 1) full 2D (P1 + PK) + NMN ligand
    doc = [{
        "name": "R2390",
        "sequences": [
            {"rnaSequence": {"sequence": SEQ, "count": 1}},
            {"ligand": {"ligand": "CCD_NMN", "count": 1}},
        ],
        "conditioning": {"contact_pairs": P1 + PK},
    }]
    out = OUT_DIR / "contact_pk_nmn.json"
    out.write_text(json.dumps(doc, indent=2))
    print(f"contact_pk_nmn: {len(P1 + PK)} pairs (P1 {len(P1)} + PK {len(PK)}) + NMN -> {out}")

    # 2) PK-only (no P1) variant, for diversity if the full-2D over-constrains
    doc2 = [{
        "name": "R2390",
        "sequences": [
            {"rnaSequence": {"sequence": SEQ, "count": 1}},
            {"ligand": {"ligand": "CCD_NMN", "count": 1}},
        ],
        "conditioning": {"contact_pairs": PK},
    }]
    out2 = OUT_DIR / "contact_pkonly_nmn.json"
    out2.write_text(json.dumps(doc2, indent=2))
    print(f"contact_pkonly_nmn: {len(PK)} pairs (PK only) + NMN -> {out2}")


if __name__ == "__main__":
    main()
