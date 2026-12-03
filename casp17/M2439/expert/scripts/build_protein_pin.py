#!/usr/bin/env python3
"""Build token-3D (C1'/CA->C1') fold-pin templates for M1439 EXPERT v2.

Two outputs (both token-3D, one atom/residue named C1', renumbered into the QUERY frame):
  1. scaffold_prot_c1.cif      -- protein chain B only  (I-AniI fold pin from 1P8K chain Z)
  2. scaffold_rna_prot_c1.cif  -- RNA chain A (group-I C1' from A.templates.csv slot1) + protein chain B

Mechanism: nucleo token-3D featurizer looks up ONLY the atom named "C1'" per (chain,res) for
polymer tokens, so a protein residue presents its CA under the name "C1'". Query frame + identity
mapping so conditioning uses template_chain_mapping identity + template_residue_offset 0.

The 1P8K protein FOLD is pinned (rigid LAGLIDADG, TM 0.974 vs 3EH8); unified_slot=False leaves the
RNA-protein docking FREE -- 1P8K is DNA-bound and the RNA binds a DIFFERENT face (Bolduc 2003), so we
must NOT import its interface geometry, only its fold.
"""
import sys, json, csv, gemmi
import biotite.sequence as bseq
import biotite.sequence.align as balign

P = "$NUCLEO_REPO/projects/CAMPAIGN"
ONE = {'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E','GLY':'G',
       'HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P','SER':'S',
       'THR':'T','TRP':'W','TYR':'Y','VAL':'V','MSE':'M'}

def query_protein_seq():
    data = json.load(open(f"{P}/fleet_inputs/M1439_expert/bare_input.json"))
    for s in data[0]["sequences"]:
        if "proteinChain" in s:
            return s["proteinChain"]["sequence"]
    raise SystemExit("no proteinChain in input")

def chainZ_residues():
    st = gemmi.read_structure(f"{P}/templates_src/1P8K.cif"); st.setup_entities()
    ch = next(c for c in st[0] if c.name == "Z")
    out = []
    for r in ch:
        if r.name in ONE:
            ca = next((a for a in r if a.name == "CA"), None)
            if ca is not None:
                out.append((ONE[r.name], r.name, ca.pos))
    return out

def align_prot(donor_codes, query_seq):
    a = bseq.ProteinSequence("".join(donor_codes))
    b = bseq.ProteinSequence(query_seq)
    mat = balign.SubstitutionMatrix.std_protein_matrix()
    al = balign.align_optimal(a, b, mat, gap_penalty=(-10, -1), terminal_penalty=False)[0]
    return [(int(da), int(tb) + 1) for da, tb in al.trace if da != -1 and tb != -1]

def c1_residue(resname, resid, pos):
    nr = gemmi.Residue(); nr.name = resname; nr.seqid = gemmi.SeqId(str(resid))
    na = gemmi.Atom(); na.name = "C1'"; na.element = gemmi.Element("C")
    na.pos = pos; na.occ = 1.0; na.b_iso = 0.0
    nr.add_atom(na); return nr

def build_protein_chain():
    q = query_protein_seq()
    zres = chainZ_residues()
    codes = [c for c, _, _ in zres]
    pairs = align_prot(codes, q)
    ch = gemmi.Chain("B"); mapped = []
    for di, qresid in pairs:
        _, rn3, pos = zres[di]
        ch.add_residue(c1_residue("ALA" if rn3 == "MSE" else rn3, qresid, pos))
        mapped.append(qresid)
    return ch, mapped, len(q)

def build_rna_chain(csv_path):
    """RNA chain A from a templates CSV slot1 C1' coords; skip blank/NaN rows."""
    ch = gemmi.Chain("A"); n = 0
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            x, y, z = row.get("x_1", ""), row.get("y_1", ""), row.get("z_1", "")
            if x and y and z:
                pos = gemmi.Position(float(x), float(y), float(z))
                ch.add_residue(c1_residue(row["resname"], int(row["resid"]), pos)); n += 1
    return ch, n

def write_ca_reference():
    """Chain Z CA atoms renumbered into the QUERY frame -> ref_prot_queryframe.pdb.
    Gives pred-chain-B (query numbering) a 1:1 CA correspondence for LDDT + a clean USalign ref."""
    q = query_protein_seq()
    zres = chainZ_residues()
    pairs = align_prot([c for c, _, _ in zres], q)
    st = gemmi.read_structure(f"{P}/templates_src/1P8K.cif"); st.setup_entities()
    zchain = next(c for c in st[0] if c.name == "Z")
    zres_full = [r for r in zchain if r.name in ONE]  # same order as chainZ_residues
    out = gemmi.Structure(); out.add_model(gemmi.Model("1")); nc = gemmi.Chain("B")
    for di, qresid in pairs:
        r8 = zres_full[di]
        ca = next((a for a in r8 if a.name == "CA"), None)
        if ca is None: continue
        nr = gemmi.Residue(); nr.name = "ALA" if r8.name == "MSE" else r8.name
        nr.seqid = gemmi.SeqId(str(qresid))
        na = gemmi.Atom(); na.name = "CA"; na.element = gemmi.Element("C")
        na.pos = ca.pos; na.occ = 1.0; na.b_iso = 0.0
        nr.add_atom(na); nc.add_residue(nr)
    out[0].add_chain(nc); out.setup_entities()
    out.make_mmcif_document()  # ensure entities
    gemmi.Structure.write_pdb(out, f"{P}/templates_src/ref_prot_queryframe.pdb")
    return sum(1 for r in nc)

def write_cif(chains, path):
    out = gemmi.Structure(); out.add_model(gemmi.Model("1"))
    for ch in chains:
        out[0].add_chain(ch)
    out.setup_entities()
    out.make_mmcif_document().write_file(path)

if __name__ == "__main__":
    prot, mapped, qlen = build_protein_chain()
    write_cif([prot], f"{P}/templates_src/scaffold_prot_c1.cif")
    print(f"protein pin: {len(mapped)}/{qlen} query residues mapped "
          f"(query {min(mapped)}-{max(mapped)}); wrote scaffold_prot_c1.cif")

    # EXPERT combined CIF: group-I RNA (curated 7EZ2 slot1) + protein
    prot2, _, _ = build_protein_chain()
    rna, nrna = build_rna_chain(f"{P}/fleet_inputs/M1439_expert/A.templates.csv")
    write_cif([rna, prot2], f"{P}/templates_src/scaffold_rna_prot_c1.cif")
    print(f"expert rna+protein pin: RNA {nrna} residues (group-I slot1) + protein {len(mapped)}; "
          f"wrote scaffold_rna_prot_c1.cif")

    # BASELINE combined CIF: JohnTBM RNA (fixed slot1 9MQS) + protein
    prot3, _, _ = build_protein_chain()
    rnab, nrnab = build_rna_chain(f"{P}/fleet_inputs/M1439_base_v2/A.templates.csv")
    write_cif([rnab, prot3], f"{P}/templates_src/scaffold_rna_prot_base_c1.cif")
    print(f"baseline rna+protein pin: RNA {nrnab} residues (JohnTBM slot1) + protein {len(mapped)}; "
          f"wrote scaffold_rna_prot_base_c1.cif")

    nref = write_ca_reference()
    print(f"ca reference: {nref} CA in query frame -> ref_prot_queryframe.pdb")
    json.dump({"B": {"offset": 0, "n_mapped": len(mapped), "min": min(mapped), "max": max(mapped)}},
              open(f"{P}/templates_src/protein_pin_meta.json", "w"), indent=1)
