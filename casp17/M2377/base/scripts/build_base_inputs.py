#!/usr/bin/env python3
"""Build BASE-server protein-template inputs for M1377.

BASE = frozen complex ckpts only (A1_complex_no_tpl + A2_complex_tpl), full
assembly (protein+RNA), no MSA, no RNA template. To lift the protein above the
single-seq misfold we try TWO protein-template channels on the frozen ckpts:

  base_tok  : token-3D template (2VPF RBD, CA->C1', unified_slot) — A2_complex_tpl
              is template-trained, expected dimer TM ~0.78 (validated w/ 1VPF).
  base_atom : atom-level template (2VPF RBD) — only ITT was atom-trained, so the
              frozen ckpts likely ignore it, but we try it per the plan.

NO contacts (frozen A1/A2 are not contact-trained). HBD left free (BASE is the
baseline tier; AHS handles the HBD). Produces the 2VPF CA->C1' CIF + 2 input JSONs.

Needs biotite (env nucleo).
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx

PROJ = Path("projects/CAMPAIGN")
ATOMDIR = PROJ / "atom_template"
REF = PROJ / "protein_refs"

PROT = ("APMAEGGGQNHHEVVKFMDVYQRSYCHPIETLVDIFQEYPDEIEYIFKPSCVPLMRCGGCCNDEGLECVPT"
        "EESNITMQIMRIKPHQGQHIGEMSFLQHNKCECRPKKDRARQENPCGPCSERRKHLFVQDPQTCKCSCKNT"
        "DSRCKARQLELNERTCRCDKPRRGGHHHHSGHHHTGHHHHSGSH")
RNA = ("GGAGGGAAAAGAGAAGGGUUCGCCCUUUUCUAGCACCGCCCUCGCCAAUGCCCCGGAAUCAGUGAAUGCUU"
       "AUACAUCCGGGGUAUUGUUUCUCGCGGUGCUCAACUGAAACUUCGGUUUUAGUUGUUUCCCUCCGUAUCCA"
       "AAGGGCCAUGCUUCGGCAUGGUCCUUGGGUUAGCGAGAAACCCUUGGUUGGAAUCAGUGAAUGCUUAUACA"
       "UCCAGCCAAGGGGCGAGGGCUAACCCGCACAAGAGGUACUUCGGUAUCUCUUGUGCUGGAUAC")

RBD_LO, RBD_HI = 13, 108


def _load(p):
    return pdbx.get_structure(pdbx.CIFFile.read(str(p)), model=1)


def _write(arr, p):
    f = pdbx.CIFFile(); pdbx.set_structure(f, arr); f.write(str(p))


def build_2vpf_caasc1():
    """2VPF chains A+B, res 13-108, CA renamed to C1' (token builder looks up C1')."""
    arr = _load(REF / "2VPF.cif")
    mask = (np.isin(arr.chain_id, ["A", "B"]) & struc.filter_amino_acids(arr)
            & (arr.atom_name == "CA") & (arr.res_id >= RBD_LO) & (arr.res_id <= RBD_HI))
    sub = arr[mask]
    sub.atom_name[:] = "C1'"
    out = ATOMDIR / "vegf_dimer_CAasC1_2VPF_AB.cif"
    _write(sub, out)
    rb = _load(out)
    print(f"[2VPF CA->C1'] {out}: chains={sorted(set(rb.chain_id))}, {len(rb)} C1' atoms, "
          f"res {rb.res_id.min()}-{rb.res_id.max()}")
    return out


def base_sequences():
    return [
        {"proteinChain": {"sequence": PROT, "count": 2}},
        {"rnaSequence": {"sequence": RNA, "count": 1}},
    ]


def atom_mappings():
    m = []
    for ch in ("A", "B"):
        for r in range(RBD_LO, RBD_HI + 1):
            m.append({"template_chain": ch, "template_res": r,
                      "query_chain": ch, "query_res": r})
    return m


def main():
    build_2vpf_caasc1()

    # token-3D template (unified slot), RBD 2VPF
    cond_tok = {
        "template_cif": str((ATOMDIR / "vegf_dimer_CAasC1_2VPF_AB.cif").resolve()),
        "template_chain_mapping": {"A": "A", "B": "B"},
        "template_residue_offset": {"A": 0, "B": 0},
        "template_unified_slot": True,
    }
    doc_tok = [{"name": "M1377_base_tok", "sequences": base_sequences(),
                "conditioning": cond_tok}]
    out_tok = PROJ / "fleet_inputs" / "M1377_base_tok" / "bare_input.json"
    out_tok.parent.mkdir(parents=True, exist_ok=True)
    out_tok.write_text(json.dumps(doc_tok, indent=2))

    # atom-level template, RBD 2VPF
    cond_atom = {
        "atom_template_cif": str((ATOMDIR / "vegf_dimer_2VPF_AB.cif").resolve()),
        "atom_template_mappings": atom_mappings(),
    }
    doc_atom = [{"name": "M1377_base_atom", "sequences": base_sequences(),
                 "conditioning": cond_atom}]
    out_atom = PROJ / "fleet_inputs" / "M1377_base_atom" / "bare_input.json"
    out_atom.parent.mkdir(parents=True, exist_ok=True)
    out_atom.write_text(json.dumps(doc_atom, indent=2))

    print(f"[base_tok ] {out_tok}: token-3D 2VPF unified-slot (RBD {RBD_LO}-{RBD_HI})")
    print(f"[base_atom] {out_atom}: atom-template 2VPF ({len(atom_mappings())} mappings)")


if __name__ == "__main__":
    main()
