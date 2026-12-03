#!/usr/bin/env python3
"""Build the M1435 v2 combined template CIF: protein domains (exact PDB) + RNA triplex.

One template_cif fed to the fleet, consumed via `template_slot_groups`:
  slot 0 = {B, C}  RNA, co-slotted -> the inter-chain triple helix (from 4PLX chain A)
  slot 1 = A 1-291   MTD  (exact human template)
  slot 2 = A 310-562 KA-1 (exact human template)

The two protein domains come from DIFFERENT crystals in DIFFERENT frames. Because
they live in SEPARATE slots, their relative placement in the CIF is irrelevant
(cross-slot pairs are never conveyed), so the unknown MTD<->KA-1 arrangement is NOT
imposed -- exactly the property we want (AFDB PAE 25/31.75 says the arrangement is
unknown; our probe showed AF's arrangement is 55.8 A off the pombe one).

Protein chain A is written with each residue's CA under the atom name `C1'` (the
token-3D featurizer looks up C1' only) -- the M1439 fold-pin trick.

RRR (382-388), the 389-410 loop, the IDR (411-508), and 509-512 are DELIBERATELY
left out: 6M1U does not resolve them (RRR is disordered when apo -> it orders on the
RNA), and pinning them from a non-experimental model would fight that. They fold from
the protein MSA instead.

Sources (all exact human, pre-cutoff):
  MTD  <- 6DU4 chain A (best-resolved human MTD, 5-301; RNA-bound conformation, protein CA only)
  KA-1 <- 6M1U chain A (human VCR/KA-1 crystal, resolves 310-381 + 513-562)

Usage:
  python3 build_protein_template.py --cif-dir templates/cif --rna templates/src/M1435_rna_4plx.pdb \
      --out templates/src/M1435_v2_template.cif
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import gemmi

TGT = ("MALSKSMHARNRYKDKPPDFAYLASKYPDFKQHVQINLNGRVSLNFKDPEAVRALTCTLLREDFGLSIDIPLERLIPTVP"
       "LRLNYIHWVEDLIGHQDSDKSTLRRGIDIGTGASCIYPLLGATLNGWYFLATEVDDMCFNYAKKNVEQNNLSDLIKVVKV"
       "PQKTLLMDALKEESEIIYDFCMCNPPFFANQLEAKGVNSRNPRRPPPSSVNTGGITEIMAEGGELEFVKRIIHDSLQLKK"
       "RLRWYSCMLGKKCSLAPLKEELRIQGVPKVTYTEFCQGRTMRWALAWSFYDDVTVPSPPSKRRKLEKPRKPITFVVLASV"
       "MKELSLKASPLRSETAEGIVVVTTWIEKILTDLKVQHKRVPCGKEEVSLFLTAIENSWIHLRRKKRERVRQLREVPRAPE"
       "DVIQALEEKKPTPKESGNSQELARGPQERTPCGPALREGEAAAVEGPCPSQESLSQEENPEPTEDERSEEKGGVEVLESC"
       "QGSSNGAQDQEASEQFGSPVAERGKRLPGVAGQYLFKCLINVKKEVDDALVEMHWVEGQNRDLMNQLCTYIRNQIFRLVA"
       "VN")

# Which target residue ranges to pin from which source, restricted to the source's
# own coverage. 6DU4 resolves 5-301; 6M1U resolves 310-381 + 513-562.
DOMAINS = [
    ("6DU4", "A", [(5, 291)]),               # MTD (cap at 291, the domain boundary)
    ("6M1U", "A", [(310, 381), (513, 562)]),  # KA-1 core (exactly what 6M1U resolves)
]


def ca_of(src: Path, chain: str) -> dict[int, gemmi.Position]:
    st = gemmi.read_structure(str(src)); st.setup_entities()
    st.remove_ligands_and_waters(); st.remove_alternative_conformations(); st.remove_hydrogens()
    ch = st[0][chain] if chain in [c.name for c in st[0]] else st[0][0]
    out = {}
    for r in ch:
        a = r.find_atom("CA", "*")
        if a:
            out[r.seqid.num] = gemmi.Position(a.pos.x, a.pos.y, a.pos.z)
    return out


def one_letter(resname: str) -> str:
    return gemmi.find_tabulated_residue(resname).one_letter_code.upper() if gemmi.find_tabulated_residue(resname) else "X"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cif-dir", type=Path, required=True)
    ap.add_argument("--rna", type=Path, required=True, help="the 4PLX-derived RNA PDB (chains B,C)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    out = gemmi.Structure(); out.name = "M1435_v2_template"; out.spacegroup_hm = "P 1"
    model = gemmi.Model("1")
    prov = {"protein_chain": "A", "domains": [], "rna": str(args.rna)}

    # --- protein chain A: CA -> C1', in QUERY numbering, from exact PDBs ---
    chA = gemmi.Chain("A")
    n_pinned = 0
    for pdb, chain, ranges in DOMAINS:
        # verify the source residues actually match the target sequence (no-cheat identity)
        st = gemmi.read_structure(str(args.cif_dir / f"{pdb}.cif")); st.setup_entities()
        ch = st[0][chain] if chain in [c.name for c in st[0]] else st[0][0]
        srcseq = {r.seqid.num: one_letter(r.name) for r in ch if r.find_atom("CA", "*")}
        ca = ca_of(args.cif_dir / f"{pdb}.cif", chain)
        dom_n = 0; mism = 0
        for lo, hi in ranges:
            for q in range(lo, hi + 1):
                if q not in ca:
                    continue
                # target residue q (1-based) -> sequence char TGT[q-1]; must match the source
                if q in srcseq and srcseq[q] != TGT[q - 1]:
                    mism += 1
                    continue
                res = gemmi.Residue()
                res.name = "ALA"  # identity is irrelevant for a C1'-only token template
                res.seqid = gemmi.SeqId(q, " ")
                res.het_flag = "A"
                a = gemmi.Atom(); a.name = "C1'"; a.element = gemmi.Element("C")
                a.pos = ca[q]; a.occ = 1.0; a.b_iso = 0.0
                res.add_atom(a); chA.add_residue(res); dom_n += 1; n_pinned += 1
        prov["domains"].append({"pdb": pdb, "src_chain": chain, "target_ranges": ranges,
                                "pinned": dom_n, "seq_mismatches_skipped": mism})
        print(f"{pdb} {chain}: pinned {dom_n} residues over {ranges} (seq mismatches skipped: {mism})")
    model.add_chain(chA)

    # --- RNA chains B, C: real C1' from the 4PLX-derived template ---
    rna = gemmi.read_structure(str(args.rna)); rna.setup_entities()
    for ch in rna[0]:
        nc = gemmi.Chain(ch.name)
        for r in ch:
            nc.add_residue(r)
        model.add_chain(nc)
        prov.setdefault("rna_chains", {})[ch.name] = len(nc)
        print(f"RNA chain {ch.name}: {len(nc)} residues (C1' template)")

    out.add_model(model); out.setup_entities()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.make_mmcif_document().write_file(str(args.out))
    (args.out.with_suffix(".provenance.json")).write_text(json.dumps(prov, indent=2) + "\n")

    # --- revalidate: every protein residue has exactly a C1', domains disjoint ---
    chk = gemmi.read_structure(str(args.out)); chk.setup_entities()
    ares = sorted(r.seqid.num for r in chk[0]["A"])
    assert all(chk[0]["A"][i].find_atom("C1'", "*") for i in range(len(chk[0]["A"]))), "missing C1'"
    assert not any(292 <= r <= 309 for r in ares), "linker/RRR leaked into the template"
    assert not any(382 <= r <= 512 for r in ares), "RRR/IDR leaked into the template"
    print(f"\nOK wrote {args.out}  (protein A: {n_pinned} pinned; RNA: {sum(prov.get('rna_chains',{}).values())})")
    print(f"protein residues pinned: MTD {[r for r in ares if r<=291][0]}..{[r for r in ares if r<=291][-1]}, "
          f"KA-1 {min(r for r in ares if r>=310)}..{max(r for r in ares if r>=310)}")
    print("RRR 382-388, loop 389-410, IDR 411-508 deliberately UNPINNED (fold from MSA).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
