#!/usr/bin/env python3
"""Build 3 M2415 ligand-pocket atom-template variants from 8R63 (branaplam:U1:5'SS duplex).
  V1 = pocket nucleotides only (ligand docked by contacts alone)
  V2 = pocket + shared tetramethylpiperidine ligand atoms (branaplam coords -> M2415 names; core left missing)
  V3 = pocket + piperidine + ortho-phenol
Also writes the 3 conditioning input JSONs (base 12-chain complex + atom_template_cif/mappings + 4 anchor contacts).
Atom-template matches by (chain,res_id,atom_name); ligand atoms carry M2415's parser names so they match the query."""
import gemmi, numpy as np, json, os, difflib
from rdkit import Chem
from rdkit.Chem import rdFMCS, rdDetermineBonds
from rdkit.Geometry import Point3D
PROJ = "projects/CAMPAIGN"
SCRATCH = "projects/CAMPAIGN/templates/cif"
SMILES = "CN(C1CC(C)(C)NC(C)(C)C1)c1ncc(nn1)-c1ccc(cc1O)-n1nccn1"
# M2415 ligand substructure atom indices (RDKit order): tetramethylpiperidine ring+methyls; ortho-phenol ring+O
PIP_IDX = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
PHEN_IDX = [18, 19, 20, 21, 22, 23, 24]

def parser_names(mol):
    cnt = {}; out = []
    for a in mol.GetAtoms():
        e = a.GetSymbol(); cnt[e] = cnt.get(e, 0) + 1; out.append(f"{e}{cnt[e]}")
    return out

# ---- M2415 ligand ----
m2415 = Chem.MolFromSmiles(SMILES)
NAMES = parser_names(m2415)

# ---- branaplam (Y53) from 8R63, with 3D coords ----
m8 = gemmi.read_structure(f"{SCRATCH}/8R63.cif")[0]
y53 = [(a.element.name, a.pos) for c in m8 if c.name == "B" for r in c if r.name == "Y53" for a in r]
lines = ["HETATM%5d %-4s LIG A   1    %8.3f%8.3f%8.3f  1.00  0.00          %2s"
         % (i + 1, ("X%d" % (i + 1))[:4], p.x, p.y, p.z, e) for i, (e, p) in enumerate(y53)]
bran = Chem.MolFromPDBBlock("\n".join(lines) + "\nEND\n", removeHs=False, sanitize=False)
rdDetermineBonds.DetermineBonds(bran, charge=1)
bran_conf = bran.GetConformer()

def branaplam_coord_for(m2415_idxs, patt_smarts=None, use_mcs=False):
    """Return {m2415_atom_idx: np.array(xyz)} using the correspondence to branaplam."""
    if use_mcs:
        mcs = rdFMCS.FindMCS([m2415, bran], timeout=30, matchValences=False,
                             bondCompare=rdFMCS.BondCompare.CompareAny, atomCompare=rdFMCS.AtomCompare.CompareElements,
                             ringMatchesRingOnly=True, completeRingsOnly=True)
        patt = Chem.MolFromSmarts(mcs.smartsString)
    else:
        patt = Chem.MolFromSmarts(patt_smarts)
    am = m2415.GetSubstructMatch(patt); bm = bran.GetSubstructMatch(patt)
    corr = dict(zip(am, bm))
    out = {}
    for i in m2415_idxs:
        if i in corr:
            p = bran_conf.GetAtomPosition(corr[i]); out[i] = np.array([p.x, p.y, p.z])
    return out

# piperidine via MCS (the cleanly connected shared substructure); phenol via a phenol SMARTS
pip_coords = branaplam_coord_for(PIP_IDX, use_mcs=True)
phen_coords = branaplam_coord_for(PHEN_IDX, patt_smarts="c1ccc(O)cc1")
print(f"piperidine matched {len(pip_coords)}/{len(PIP_IDX)} atoms; phenol matched {len(phen_coords)}/{len(PHEN_IDX)}")

# ---- 8R63 pocket nucleotides -> M2415 numbering (align by sequence) ----
def rna_residues(chain):
    return [(r, "".join(a.name for a in r)) for r in chain if r.name in ("A", "U", "G", "C")]
def seq_of(chain):
    return "".join(r.name for r in chain if r.name in ("A", "U", "G", "C"))
# 8R63 chain A = U1 5' (native) -> M2415 U1 chain A (construct, +2 offset); chain B = 5'SS -> M2415 chain B
U1_SEQ = "GGAUACUUACCUGGCAGGGGAGAUACCAUGAUCACGAAGGUGGUUUUCCCAGGGCGAGGCUUAUCCAUUGCACUCCGGAUGUGCUGACCCCUGCGAUUUCCCCAAAUGUGGGAAACUCGACUGCAUAAUUUGUGGUAGUGGGGGACUGCGUUCGCGCUUUCCCCUG"
SS_SEQ = "AGAGUAAGUC"

def map_pocket(chain8, target_seq, want_resids):
    """Map 8R63 chain residues to target numbering by best substring alignment; return [(res, target_resid)]."""
    ch = [c for c in m8 if c.name == chain8][0]
    res8 = [r for r in ch if r.name in ("A", "U", "G", "C") or r.name == "PSU"]
    s8 = "".join(("U" if r.name == "PSU" else r.name) for r in res8)
    blk = max(difflib.SequenceMatcher(None, s8, target_seq).get_matching_blocks(), key=lambda b: b.size)
    out = []
    for k in range(blk.size):
        tgt_resid = blk.b + k + 1  # 1-based target numbering
        if tgt_resid in want_resids:
            out.append((res8[blk.a + k], tgt_resid))
    return out

# pocket residues in M2415 numbering: 5'SS G2,A3,G4,U5,A6 ; U1 A9,C10,C11,U12
ss_pocket = map_pocket("B", SS_SEQ, {2, 3, 4, 5, 6})
u1_pocket = map_pocket("A", U1_SEQ, {9, 10, 11, 12})
print(f"5'SS pocket residues mapped: {[(r.name,t) for r,t in ss_pocket]}")
print(f"U1 pocket residues mapped:   {[(r.name,t) for r,t in u1_pocket]}")

# ---- write a variant: atom-template PDB (chain A=U1 pocket, B=5'SS pocket, M=ligand shared atoms) ----
def write_variant(tag, include_pip, include_phen):
    st = gemmi.Structure(); st.add_model(gemmi.Model("1"))
    mappings = []
    for label, pocket in [("A", u1_pocket), ("B", ss_pocket)]:
        ch = gemmi.Chain(label)
        for res8, tgt in pocket:
            nr = gemmi.Residue(); nr.name = "U" if res8.name == "PSU" else res8.name; nr.seqid = gemmi.SeqId(str(tgt))
            for a in res8:
                if a.element == gemmi.Element("H"): continue
                nr.add_atom(a)
            ch.add_residue(nr)
            mappings.append({"template_chain": label, "template_res": tgt, "query_chain": label, "query_res": tgt})
        st[0].add_chain(ch)
    # ligand shared atoms as chain M res 1
    ligch = gemmi.Chain("M"); lr = gemmi.Residue(); lr.name = "l01"; lr.seqid = gemmi.SeqId("1")
    coords = {}
    if include_pip: coords.update(pip_coords)
    if include_phen: coords.update(phen_coords)
    for idx, xyz in coords.items():
        at = gemmi.Atom(); at.name = NAMES[idx]; at.element = gemmi.Element(m2415.GetAtomWithIdx(idx).GetSymbol())
        at.pos = gemmi.Position(*xyz); lr.add_atom(at)
    if len(lr):
        ligch.add_residue(lr); st[0].add_chain(ligch)
        mappings.append({"template_chain": "M", "template_res": 1, "query_chain": "M", "query_res": 1})
    os.makedirs(f"{PROJ}/atom_templates", exist_ok=True)
    cif = f"{PROJ}/atom_templates/pocket_{tag}.cif"
    st.setup_entities(); st.make_mmcif_document().write_file(cif)
    n_lig = len(lr)
    print(f"  {tag}: {sum(len(r) for c in st[0] for r in c)} atoms ({n_lig} ligand) -> {cif}")
    return os.path.abspath(cif), mappings

CONTACTS = [
    {"chain_i": "B", "res_i": 3, "chain_j": "M", "res_j": 1, "atom_j": "O1", "weight": 1.0},
    {"chain_i": "A", "res_i": 10, "chain_j": "M", "res_j": 1, "atom_j": "C12", "weight": 1.0},
    {"chain_i": "A", "res_i": 11, "chain_j": "M", "res_j": 1, "atom_j": "C12", "weight": 1.0},
    {"chain_i": "A", "res_i": 11, "chain_j": "M", "res_j": 1, "atom_j": "N2", "weight": 1.0},
]
base = json.load(open(f"{PROJ}/fleet_inputs/M2415/bare_input.json"))
for tag, pip, phen in [("V1_pocket", False, False), ("V2_pip", True, False), ("V3_pip_phen", True, True)]:
    cif_abs, mappings = write_variant(tag, pip, phen)
    obj = json.loads(json.dumps(base))
    obj[0]["conditioning"] = {"atom_template_cif": cif_abs, "atom_template_mappings": mappings, "contact_pairs": CONTACTS}
    d = f"{PROJ}/fleet_inputs/M2415_{tag}"; os.makedirs(d, exist_ok=True)
    json.dump(obj, open(f"{d}/bare_input.json", "w"), indent=1)
    for a in ("A.a3m", "B.a3m"):
        link = f"{d}/{a}"
        if not os.path.exists(link): os.symlink(f"../M2415/{a}", link)
    print(f"  wrote {d}/bare_input.json ({len(mappings)} mappings, {len(CONTACTS)} contacts)")
