#!/usr/bin/env python3
"""Build the SCAFFOLD atom-template for M2415 from a solved human U1 snRNP donor.

Enforces the memorized protein folds + the global assembly geometry; leaves the
score-bearing 5'SS:U1 5'-end duplex FREE (that comes from the ligand-pocket template).

  - Map each donor chain -> a M2415 target (A + C..L) by best sequence match.
  - Global-align donor->target (biotite) to renumber donor residues into the M2415 frame.
  - Extract proteins = all heavy atoms of the matched chains (C..L).
  - Extract U1 snRNA = residues 15-165 ONLY (SL1-4 + Sm-site); EXCLUDE 1-14 (5' end).
  - Chain B (5'SS substrate) is NOT in the scaffold (templated by the pocket).

Atom-template matches by (chain, res_id, atom_name), so the template uses M2415 chain
letters + M2415 residue numbering + standard atom names.
"""
import gemmi, json, os, sys, argparse
import biotite.sequence as bseq
import biotite.sequence.align as balign

PROJ = "projects/CAMPAIGN"
sys.path.insert(0, f"{PROJ}/scripts")
from build_input import SUBUNITS

CHAINS = "ABCDEFGHIJKL"  # M2415 chain letters in CASP subunit order
TARGETS = {CHAINS[i]: (name, kind, seq) for i, (name, kind, seq) in enumerate(SUBUNITS)}

# donor chain -> M2415 chain, resolved by the sequence-match pass (all 1-to-1, distinct donor chains)
# FIXED: 6QX9 is a full spliceosome; each Sm protein has 4 copies (U1/U2/U4/U5 = 1x/2x/4x/5x).
# Sequence-only mapping grabbed far, wrong-snRNP copies for D3/B/D2/E/G; all now pinned to the U1
# (1-prefixed) copy, which is spatially nearest the U1 snRNA (verified 17-49 A vs 80-255 A for the others).
DONOR_MAP = {
    "1":  "A",   # U1 snRNA
    "1K": "C",   # U1-70K
    "1A": "D",   # U1-A
    "1C": "E",   # U1-C
    "11": "F",   # Sm-D3   (was 41 = wrong snRNP)
    "12": "G",   # Sm-B    (was 52)
    "1b": "H",   # Sm-D1
    "13": "I",   # Sm-D2   (was 53)
    "1e": "J",   # Sm-E    (was 2e)
    "1f": "K",   # Sm-F
    "1g": "L",   # Sm-G    (was 5g)
}
U1_KEEP_LO, U1_KEEP_HI = 15, 165  # inclusive M2415 residue range kept for chain A


def is_prot_res(r):
    info = gemmi.find_tabulated_residue(r.name)
    return bool(info and info.is_amino_acid())


def poly_residues(chain, kind):
    """Ordered polymer residues + their 1-letter codes for the given kind."""
    out = []
    for r in chain:
        if kind == "rna":
            if r.name in ("A", "U", "G", "C", "PSU"):
                out.append((r, "U" if r.name == "PSU" else r.name))
        else:
            if is_prot_res(r):
                out.append((r, gemmi.find_tabulated_residue(r.name).one_letter_code.upper()))
    return out


def align_donor_to_target(donor_codes, target_seq, kind):
    """Return list of (donor_index, target_resid_1based) for aligned (non-gap) columns."""
    ds = "".join(donor_codes)
    if kind == "rna":
        # biotite NucleotideSequence uses the DNA alphabet (ACGT); map U->T for alignment only
        a = bseq.NucleotideSequence(ds.replace("U", "T"))
        b = bseq.NucleotideSequence(target_seq.replace("U", "T"))
        mat = balign.SubstitutionMatrix.std_nucleotide_matrix()
    else:
        a = bseq.ProteinSequence(ds)
        b = bseq.ProteinSequence(target_seq)
        mat = balign.SubstitutionMatrix.std_protein_matrix()
    al = balign.align_optimal(a, b, mat, gap_penalty=(-10, -1), terminal_penalty=False)[0]
    pairs = []
    for da, tb in al.trace:
        if da != -1 and tb != -1:
            pairs.append((int(da), int(tb) + 1))  # target 1-based resid
    return pairs


def build(donor_cif, out_tag):
    st_in = gemmi.read_structure(donor_cif)
    m_in = st_in[0]
    donor_chains = {c.name: c for c in m_in}

    out = gemmi.Structure()
    out.add_model(gemmi.Model("1"))
    mappings = []
    per_chain = {}

    for dch, mch in sorted(DONOR_MAP.items(), key=lambda kv: kv[1]):
        name, kind, tseq = TARGETS[mch]
        c = donor_chains[dch]
        pr = poly_residues(c, kind)
        codes = [code for _, code in pr]
        pairs = align_donor_to_target(codes, tseq, kind)

        ch = gemmi.Chain(mch)
        n_atoms = 0
        resids = []
        for di, tresid in pairs:
            if mch == "A" and not (U1_KEEP_LO <= tresid <= U1_KEEP_HI):
                continue  # keep only SL1-4 + Sm-site; leave 5' end free
            res8 = pr[di][0]
            nr = gemmi.Residue()
            nr.name = "U" if res8.name == "PSU" else res8.name
            nr.seqid = gemmi.SeqId(str(tresid))
            for a in res8:
                if a.element == gemmi.Element("H"):
                    continue
                nr.add_atom(a)
            if len(nr) == 0:
                continue
            ch.add_residue(nr)
            n_atoms += len(nr)
            resids.append(tresid)
            mappings.append({"template_chain": mch, "template_res": tresid,
                             "query_chain": mch, "query_res": tresid})
        out[0].add_chain(ch)
        per_chain[mch] = {"donor_chain": dch, "name": name, "kind": kind,
                          "n_residues": len(resids), "n_atoms": n_atoms,
                          "resid_min": min(resids) if resids else None,
                          "resid_max": max(resids) if resids else None}

    os.makedirs(f"{PROJ}/atom_templates", exist_ok=True)
    cif = f"{PROJ}/atom_templates/scaffold_{out_tag}.cif"
    out.setup_entities()
    out.make_mmcif_document().write_file(cif)
    json.dump(mappings, open(f"{PROJ}/atom_templates/scaffold_{out_tag}_mappings.json", "w"), indent=1)
    return os.path.abspath(cif), mappings, per_chain


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", default="6QX9")
    a = ap.parse_args()
    cif = f"{PROJ}/templates/cif/{a.donor}.cif"
    cif_abs, mappings, per_chain = build(cif, a.donor)
    print(f"donor {a.donor} -> {cif_abs}")
    print(f"{len(mappings)} residue mappings across {len(per_chain)} chains")
    for mch in CHAINS:
        if mch in per_chain:
            pc = per_chain[mch]
            print(f"  {mch} <- donor {pc['donor_chain']:3s} {pc['name']:12s} "
                  f"res {pc['resid_min']}-{pc['resid_max']} ({pc['n_residues']} res, {pc['n_atoms']} atoms)")
