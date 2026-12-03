#!/usr/bin/env python3
"""Build the (a)/(b) HBD-conditioning diagnostic artifacts for M1377.

Mode (a) HBD-free:   RBD atom-template (2VPF A+B, res 13-108) + U67/U204<->Cys137 contacts.
Mode (b) HBD-guided: (a) + a token-3D template for each HBD (1VGH, CA->C1', soft fold prior).

Produces (all under the project dir):
  atom_template/vegf_dimer_2VPF_AB.cif   RBD atom-template (all-atom, biotite-written)
  atom_template/hbd_1VGH_CAasC1.cif      HBD token-template (CA renamed to C1')
  fleet_inputs/M1377_cond_a/bare_input.json
  fleet_inputs/M1377_cond_b/bare_input.json

Residue numbering: construct == mature VEGF == 2VPF auth numbering (query res N ->
template res N). HBD: construct res k == 1VGH res k-110 (offset 110); Cys137 == 1VGH 27.

Needs biotite (env nucleo) — same reader the inference loader uses, so the CIFs
round-trip exactly.
"""
from __future__ import annotations
import json, os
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

RBD_LO, RBD_HI = 13, 108        # common ordered range of 2VPF chains A+B
HBD_LO, HBD_HI = 111, 165       # construct HBD = 1VGH res 1-55
HBD_OFFSET = 110                # template_res = query_res - 110


def _load(path):
    return pdbx.get_structure(pdbx.CIFFile.read(str(path)), model=1)


def _write(arr, path):
    f = pdbx.CIFFile()
    pdbx.set_structure(f, arr)
    f.write(str(path))


def build_rbd_atom_template():
    """2VPF chains A+B, amino acids, res 13-108, all atoms."""
    arr = _load(REF / "2VPF.cif")
    mask = (np.isin(arr.chain_id, ["A", "B"]) & struc.filter_amino_acids(arr)
            & (arr.res_id >= RBD_LO) & (arr.res_id <= RBD_HI))
    sub = arr[mask]
    out = ATOMDIR / "vegf_dimer_2VPF_AB.cif"
    _write(sub, out)
    # sanity: reload and report
    rb = _load(out)
    chains = sorted(set(rb.chain_id))
    print(f"[RBD atom-tpl] {out}: chains={chains}, "
          f"{len(rb)} atoms, res {rb.res_id.min()}-{rb.res_id.max()}")
    return out, chains


def build_hbd_token_template():
    """1VGH chain A, res 1-55, CA only, renamed C1' (token builder looks up C1')."""
    arr = _load(REF / "1VGH.cif")
    mask = struc.filter_amino_acids(arr) & (arr.atom_name == "CA")
    sub = arr[mask]
    sub.atom_name[:] = "C1'"
    # force single chain id "A"
    sub.chain_id[:] = "A"
    out = ATOMDIR / "hbd_1VGH_CAasC1.cif"
    _write(sub, out)
    hb = _load(out)
    print(f"[HBD token-tpl] {out}: chain A, {len(hb)} C1' atoms, "
          f"res {hb.res_id.min()}-{hb.res_id.max()} "
          f"(maps query {HBD_LO}-{HBD_HI} via offset {HBD_OFFSET})")
    return out


def atom_mappings(chains):
    m = []
    for ch in chains:
        for r in range(RBD_LO, RBD_HI + 1):
            m.append({"template_chain": ch, "template_res": r,
                      "query_chain": ch, "query_res": r})
    return m


def contacts():
    # cognate hard anchors: U67 (arm1) <-> A:Cys137 ; U204 (arm2) <-> B:Cys137
    return [
        {"chain_i": "C", "res_i": 67, "chain_j": "A", "res_j": 137, "weight": 1.0},
        {"chain_i": "C", "res_i": 204, "chain_j": "B", "res_j": 137, "weight": 1.0},
    ]


def base_sequences():
    return [
        {"proteinChain": {"sequence": PROT, "count": 2}},
        {"rnaSequence": {"sequence": RNA, "count": 1}},
    ]


def main():
    rbd_cif, chains = build_rbd_atom_template()
    hbd_cif = build_hbd_token_template()
    assert chains == ["A", "B"], f"unexpected RBD chains {chains}"

    cond_common = {
        "atom_template_cif": str((PROJ / "atom_template" / "vegf_dimer_2VPF_AB.cif").resolve()),
        "atom_template_mappings": atom_mappings(chains),
        "contact_pairs": contacts(),
    }

    # (a) HBD free
    doc_a = [{"name": "M1377_cond_a", "sequences": base_sequences(),
              "conditioning": dict(cond_common)}]
    out_a = PROJ / "fleet_inputs" / "M1377_cond_a" / "bare_input.json"
    out_a.parent.mkdir(parents=True, exist_ok=True)
    out_a.write_text(json.dumps(doc_a, indent=2))

    # (b) HBD fold-guided: add the HBD token template
    cond_b = dict(cond_common)
    cond_b.update({
        "template_cif": str((PROJ / "atom_template" / "hbd_1VGH_CAasC1.cif").resolve()),
        "template_chain_mapping": {"A": "A", "B": "A"},
        "template_residue_offset": {"A": HBD_OFFSET, "B": HBD_OFFSET},
    })
    doc_b = [{"name": "M1377_cond_b", "sequences": base_sequences(),
              "conditioning": cond_b}]
    out_b = PROJ / "fleet_inputs" / "M1377_cond_b" / "bare_input.json"
    out_b.parent.mkdir(parents=True, exist_ok=True)
    out_b.write_text(json.dumps(doc_b, indent=2))

    print(f"[input a] {out_a}: {len(cond_common['atom_template_mappings'])} atom mappings, "
          f"{len(cond_common['contact_pairs'])} contacts, HBD free")
    print(f"[input b] {out_b}: + HBD token-template ({HBD_LO}-{HBD_HI}), 2 chain slots")


if __name__ == "__main__":
    main()
