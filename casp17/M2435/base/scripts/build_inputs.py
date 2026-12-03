#!/usr/bin/env python3
"""Build the M2435 fleet input cells.

Chain layout (verified against fleet_predict.extract_rna_chain_letters): the proteinChain entry
consumes asym_id 0 -> chain A, so the two rnaSequence entries are physical chains B and C.

Cells:
  core        token-3D template + protein MSA + query-only RNA a3m   <- the workhorse
  core_rnamsa same, but chain C carries its real 1,058-seq rMSA      <- MSA-redundancy arm
  free        NO template block at all                               <- free-docking / BASE arm

Why the RNA chains share ONE template slot and the two protein domains do not:
`template_slot_groups` puts co-slotted chains into the same coords-mask outer product, so their
absolute-frame relative geometry enters the pairwise features. Every third-strand contact of the
MALAT1 triple helix is INTER-chain (B's pyrimidines read C's Watson-Crick duplex in the major
groove), so a chain-isolated slot would convey none of them. Conversely the MTD (6DU4) and the
VCR/KA-1 (6M1U) come from unrelated crystals whose relative arrangement is unknown, so co-slotting
them would impose a meaningless inter-domain geometry -- they get one slot each.

The per-chain `*.templates.csv` files are EMPTY placeholders: `template_cif` takes precedence over
`template_csv_files` (infer_data_pipeline_rna.py:687), but fleet_predict still requires the files to
exist for asset discovery when any ckpt has use_template.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SEQ_A = ("MALSKSMHARNRYKDKPPDFAYLASKYPDFKQHVQINLNGRVSLNFKDPEAVRALTCTLLREDFGLSIDIPLERLIPTVPLRL"
         "NYIHWVEDLIGHQDSDKSTLRRGIDIGTGASCIYPLLGATLNGWYFLATEVDDMCFNYAKKNVEQNNLSDLIKVVKVPQKTLL"
         "MDALKEESEIIYDFCMCNPPFFANQLEAKGVNSRNPRRPPPSSVNTGGITEIMAEGGELEFVKRIIHDSLQLKKRLRWYSCML"
         "GKKCSLAPLKEELRIQGVPKVTYTEFCQGRTMRWALAWSFYDDVTVPSPPSKRRKLEKPRKPITFVVLASVMKELSLKASPLR"
         "SETAEGIVVVTTWIEKILTDLKVQHKRVPCGKEEVSLFLTAIENSWIHLRRKKRERVRQLREVPRAPEDVIQALEEKKPTPKE"
         "SGNSQELARGPQERTPCGPALREGEAAAVEGPCPSQESLSQEENPEPTEDERSEEKGGVEVLESCQGSSNGAQDQEASEQFGS"
         "PVAERGKRLPGVAGQYLFKCLINVKKEVDDALVEMHWVEGQNRDLMNQLCTYIRNQIFRLVAVN")
SEQ_B = "GGAAGGUUUUUCUUUUCC"
SEQ_C = "GGUUUUGCUUUUUGGCCUUUCUUAAAAAAAAAAAAAGCAAAA"

PROTEIN_MSA = ROOT / "MSA" / "M1435_A_protein.a3m"
RNA_C_RMSA = ROOT / "MSA" / "M1435_C_rmsa.a3m"
TOKEN3D = ROOT / "templates" / "M2435_token3d.cif"

# Modelled ranges of each protein donor, from scripts/inspect_donors.py (not guessed).
MTD_RANGES = [[5, 301]]                       # 6DU4/A
VCR_RANGES = [[310, 381], [513, 562]]         # 6M1U/A (382-512 unmodelled: RRR disordered when apo)

CONDITIONING = {
    "template_cif": str(TOKEN3D),
    "template_chain_mapping": {"A": "A", "B": "B", "C": "C"},
    "template_residue_offset": {"A": 0, "B": 0, "C": 0},
    "template_slot_groups": [
        ["B", "C"],                 # slot 0: the triple helix, inter-chain geometry conveyed
        [["A", MTD_RANGES]],        # slot 1: MTD  (6DU4)
        [["A", VCR_RANGES]],        # slot 2: VCR/KA-1 (6M1U)
    ],
}

CSV_HEADER = "ID,resname,resid,x_1,y_1,z_1,x_2,y_2,z_2,x_3,y_3,z_3,x_4,y_4,z_4\n"


def write_assets(d: Path, name: str, rna_c_msa: Path | None) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "B.a3m").write_text(f">query\n{SEQ_B}\n")
    if rna_c_msa is None:
        (d / "C.a3m").write_text(f">query\n{SEQ_C}\n")
    else:
        (d / "C.a3m").write_text(rna_c_msa.read_text())
    for letter, seq in (("B", SEQ_B), ("C", SEQ_C)):
        lines = [CSV_HEADER]
        for i, ch in enumerate(seq, start=1):
            lines.append(f"{name}_{letter}_{i},{ch},{i}," + "," * 11 + "\n")
        (d / f"{letter}.templates.csv").write_text("".join(lines))


def build(name: str, templated: bool, rna_c_msa: Path | None) -> Path:
    d = ROOT / "fleet_inputs" / name
    entry = {
        "name": name,
        "sequences": [
            {"proteinChain": {"sequence": SEQ_A, "count": 1,
                              "unpairedMsaPath": str(PROTEIN_MSA)}},
            {"rnaSequence": {"sequence": SEQ_B, "count": 1}},
            {"rnaSequence": {"sequence": SEQ_C, "count": 1}},
        ],
    }
    if templated:
        entry["conditioning"] = json.loads(json.dumps(CONDITIONING))
    write_assets(d, name, rna_c_msa)
    (d / "bare_input.json").write_text(json.dumps([entry], indent=2))
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.parse_args()
    for p in (PROTEIN_MSA, RNA_C_RMSA, TOKEN3D):
        if not p.exists():
            raise SystemExit(f"missing required asset: {p}")
    cells = [
        ("M2435_core", True, None),
        ("M2435_core_rnamsa", True, RNA_C_RMSA),
        ("M2435_free", False, None),
    ]
    for name, templated, msa in cells:
        d = build(name, templated, msa)
        print(f"{d.name:22s} templated={str(templated):5s} "
              f"rnaC_msa={'rmsa-1058' if msa else 'query-only'}  -> {d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
