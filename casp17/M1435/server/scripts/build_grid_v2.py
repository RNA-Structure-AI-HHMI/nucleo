#!/usr/bin/env python3
"""Build the v2 EXPANDED docking-hypothesis grid (for a thousands-scale pool).

The only under-determined axis on this target is the protein->RNA DOCKING. RNA fold
(template) and protein fold (domain templates) are saturated. So the large pool
concentrates compute on spanning the docking landscape: a free-docking core (the
model's own prior, densely sampled) + a GRID of contact-steered hypotheses that
span the two real uncertainty axes from the brief --
  (1) WHERE along the triplex the KA-1/RRR engages (centre / 5' stack / 3' stack /
      blunt end / P1 junction), and
  (2) WHETHER and how the MTD / other basic elements engage.

Every arm sits on the SAME validated core: the v2 combined template (RNA triplex in
slot 0 via unified {B,C}; MTD + KA-1 in their own slots via slot_groups) + protein
MSA + no RNA MSA. Only the contact_pairs differ.

Contacts are LOW-confidence hypotheses -> they EXPAND the pool; they do not dictate
the bundle. Selection clusters the pool into docking modes and hedges across them.

Usage:
  python3 build_grid_v2.py --out-root fleet_inputs_v2 --template templates/src/M1435_v2_template.cif \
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

RRR = [382, 383, 385, 386]        # validated face core (RRKKRER)
LINKER = [301, 302, 303, 304]     # basic linker KRRK
VCR2 = [545, 546, 549, 550]       # VCR2 patch
MTD_GROOVE = [200, 251, 279, 282]  # R-loop apex + Rossmann basic groove

# RNA anchor sets (target numbering, from the 4PLX DSSR analysis)
CENTRE = [("C", 37), ("C", 8), ("B", 12), ("C", 7)]      # C+.G-C triplet + reset doublet
STACK5 = [("B", 9), ("B", 10), ("B", 11), ("B", 12)]      # 5' U.A-U triple stack
STACK3 = [("B", 13), ("B", 14), ("B", 15), ("B", 16)]     # 3' U.A-U triple stack
BLUNT = [("B", 16), ("C", 42), ("C", 3), ("C", 4)]        # blunt 3' terminus
P1 = [("C", 2), ("C", 1), ("B", 17), ("B", 18)]           # P1 duplex-triplex junction
SSA = [("C", 22), ("C", 24), ("C", 26), ("C", 28)]        # single-stranded A-rich loop
MINOR = [("C", 16), ("C", 17), ("C", 30), ("C", 31)]      # A-minor / ribose-zipper minor groove

# 8 docking hypotheses spanning register x leading-element x MTD-engagement.
# (H1/H2/H3 reproduce the v1 arms; g4-g8 are the expansion.)
GRID = {
    "g1_rrr_centre":        [(p, c, 1.0) for p, c in zip(RRR, CENTRE)],
    "g2_clamp_ssA":         [(p, c, 1.0) for p, c in zip(RRR, CENTRE)]
                             + [(p, c, 0.6) for p, c in zip(MTD_GROOVE, SSA)],
    "g3_rrr_3pstack":       [(p, c, 1.0) for p, c in zip(RRR, STACK3)],
    "g4_rrr_5pstack":       [(p, c, 1.0) for p, c in zip(RRR, STACK5)],
    "g5_rrr_blunt":         [(p, c, 1.0) for p, c in zip(RRR, BLUNT)],
    "g6_rrr_linker_centre": [(RRR[0], CENTRE[0], 1.0), (RRR[1], CENTRE[1], 1.0),
                             (LINKER[0], CENTRE[2], 1.0), (LINKER[2], CENTRE[3], 1.0)],
    "g7_rrr_vcr2_centre":   [(RRR[0], CENTRE[0], 1.0), (RRR[1], CENTRE[1], 1.0),
                             (VCR2[0], MINOR[0], 1.0), (VCR2[2], MINOR[1], 1.0)],
    "g8_rrr_P1junction":    [(p, c, 1.0) for p, c in zip(RRR, P1)],
}


def block(template: Path, protein_msa: Path, contacts) -> dict:
    return {
        "name": "M1435",
        "sequences": [
            {"proteinChain": {"sequence": PROT, "count": 1, "unpairedMsaPath": str(protein_msa.resolve())}},
            {"rnaSequence": {"sequence": RNA_B, "count": 1}},
            {"rnaSequence": {"sequence": RNA_C, "count": 1}},
        ],
        "conditioning": {
            "template_cif": str(template.resolve()),
            "template_chain_mapping": {"A": "A", "B": "B", "C": "C"},
            "template_residue_offset": {"A": 0, "B": 0, "C": 0},
            "template_slot_groups": [["B", "C"], [["A", [[1, 291]]]], [["A", [[310, 562]]]]],
            "contact_pairs": [
                {"chain_i": "A", "res_i": int(p), "chain_j": c[0], "res_j": int(c[1]), "weight": float(w)}
                for p, c, w in contacts
            ],
        },
    }


def stage_aux(d: Path) -> None:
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
    for name, contacts in GRID.items():
        d = args.out_root / f"M1435_grid_{name}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "bare_input.json").write_text(
            json.dumps([block(args.template, args.protein_msa, contacts)], indent=2) + "\n")
        stage_aux(d)
        print(f"grid_{name}: {len(contacts)} contacts")
    print(f"\n{len(GRID)} docking-hypothesis configs written to {args.out_root}/M1435_grid_*")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
