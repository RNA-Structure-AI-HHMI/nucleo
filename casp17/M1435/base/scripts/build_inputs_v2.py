#!/usr/bin/env python3
"""Build M1435 v2 fleet inputs.

v2 vs v1:
  * Protein DOMAINS templated from exact PDBs (6DU4 MTD + 6M1U KA-1) via the new
    per-chain/per-range `template_slot_groups`, so the protein fold is pinned
    (~0.94/0.89) WITHOUT imposing the unknown MTD<->KA-1 arrangement.
  * The 4PLX RNA triplex is co-slotted {B,C} in the SAME combined template CIF.
  * Protein MSA is KEPT (folds the RRR/IDR the template deliberately leaves free).
  * RNA MSA is DROPPED entirely -> query-only depth-1 a3m (rMSA measured redundant).

slot_groups = [ [B,C], [A 1-291], [A 310-562] ]  (3 slots, <= MAX_TEMPLATES=4)

Docking is still FREE in the core arms (the protein slots convey no protein<->RNA
geometry) and steered in the ctc_* hedge arms via contact_pairs.

Usage:
  python3 build_inputs_v2.py --out-root fleet_inputs_v2 --template templates/src/M1435_v2_template.cif \
      --protein-msa MSA/M1435_A_protein.a3m
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

PROT = ("MALSKSMHARNRYKDKPPDFAYLASKYPDFKQHVQINLNGRVSLNFKDPEAVRALTCTLLREDFGLSIDIPLERLIPTVP"
        "LRLNYIHWVEDLIGHQDSDKSTLRRGIDIGTGASCIYPLLGATLNGWYFLATEVDDMCFNYAKKNVEQNNLSDLIKVVKV"
        "PQKTLLMDALKEESEIIYDFCMCNPPFFANQLEAKGVNSRNPRRPPPSSVNTGGITEIMAEGGELEFVKRIIHDSLQLKK"
        "RLRWYSCMLGKKCSLAPLKEELRIQGVPKVTYTEFCQGRTMRWALAWSFYDDVTVPSPPSKRRKLEKPRKPITFVVLASV"
        "MKELSLKASPLRSETAEGIVVVTTWIEKILTDLKVQHKRVPCGKEEVSLFLTAIENSWIHLRRKKRERVRQLREVPRAPE"
        "DVIQALEEKKPTPKESGNSQELARGPQERTPCGPALREGEAAAVEGPCPSQESLSQEENPEPTEDERSEEKGGVEVLESC"
        "QGSSNGAQDQEASEQFGSPVAERGKRLPGVAGQYLFKCLINVKKEVDDALVEMHWVEGQNRDLMNQLCTYIRNQIFRLVA"
        "VN")
RNA_B = "GGAAGGUUUUUCUUUUCC"
RNA_C = "GGUUUUGCUUUUUGGCCUUUCUUAAAAAAAAAAAAAGCAAAA"

# docking-hedge contacts (target numbering); see scripts/build_contact_arms.py for the biology
RRR = [382, 383, 385, 386]
CENTRE = [("C", 37), ("C", 8), ("B", 12), ("C", 7)]
THIRD = [("B", 9), ("B", 10), ("B", 11), ("B", 12)]
MTD_GROOVE = [200, 251, 279, 282]
SS_ARICH = [("C", 22), ("C", 24), ("C", 26), ("C", 28)]
CTC = {
    "ctc_H1": [(r, c, 1.0) for r, c in zip(RRR, CENTRE)],
    "ctc_H2": ([(r, c, 1.0) for r, c in zip(RRR, CENTRE)]
               + [(r, c, 0.6) for r, c in zip(MTD_GROOVE, SS_ARICH)]),
    "ctc_H3": [(r, c, 1.0) for r, c in zip(RRR, THIRD)],
}


def block(template: Path, protein_msa: Path, contacts=None) -> dict:
    cond = {
        "template_cif": str(template.resolve()),
        "template_chain_mapping": {"A": "A", "B": "B", "C": "C"},
        "template_residue_offset": {"A": 0, "B": 0, "C": 0},
        # slot 0 = RNA triplex (inter-chain); slot 1 = MTD; slot 2 = KA-1.
        "template_slot_groups": [["B", "C"], [["A", [[1, 291]]]], [["A", [[310, 562]]]]],
    }
    if contacts:
        cond["contact_pairs"] = [
            {"chain_i": "A", "res_i": int(p), "chain_j": c[0], "res_j": int(c[1]), "weight": float(w)}
            for p, c, w in contacts
        ]
    return {
        "name": "M1435",
        "sequences": [
            {"proteinChain": {"sequence": PROT, "count": 1, "unpairedMsaPath": str(protein_msa.resolve())}},
            {"rnaSequence": {"sequence": RNA_B, "count": 1}},
            {"rnaSequence": {"sequence": RNA_C, "count": 1}},
        ],
        "conditioning": cond,
    }


def stage_aux(d: Path) -> None:
    """query-only RNA a3m (NO rMSA) + all-blank template CSVs (satisfy discover_rna_paths)."""
    for ch, s in (("B", RNA_B), ("C", RNA_C)):
        (d / f"{ch}.a3m").write_text(f">query\n{s}\n")
        hdr = "ID,resname,resid,x_1,y_1,z_1,x_2,y_2,z_2,x_3,y_3,z_3,x_4,y_4,z_4\n"
        rows = "".join(f"M1435_{ch}_{i},{c},{i},{',' * 11}\n" for i, c in enumerate(s, 1))
        (d / f"{ch}.templates.csv").write_text(hdr + rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--template", type=Path, required=True)
    ap.add_argument("--protein-msa", type=Path, required=True)
    args = ap.parse_args()

    arms = {"M1435_v2_core": None}
    arms.update({f"M1435_v2_{k}": v for k, v in CTC.items()})
    for name, contacts in arms.items():
        d = args.out_root / name
        d.mkdir(parents=True, exist_ok=True)
        blk = block(args.template, args.protein_msa, contacts)
        (d / "bare_input.json").write_text(json.dumps([blk], indent=2) + "\n")
        stage_aux(d)
        print(f"wrote {name}: {'core (free docking)' if contacts is None else str(len(contacts))+' contacts'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
