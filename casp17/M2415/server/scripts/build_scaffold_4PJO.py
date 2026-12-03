#!/usr/bin/env python3
"""Build the M2415 SCAFFOLD atom-template from a solved human U1 snRNP donor (default 4PJO,
the engineered minimal particle, Kondo et al. 2015). Purpose: pin the memorized protein folds +
the global assembly, while leaving the score-bearing 5'SS:U1 5'-duplex FREE (residues 1-14 of the
U1 snRNA are EXCLUDED; they are templated by the separate pocket template).

4PJO holds 4 copies of the particle. We pick ONE copy so every extracted chain shares the same
crystal frame (assembly geometry preserved). Each donor chain is mapped to an M2415 target by
sequence alignment; donor residues are renumbered into M2415's 1-based frame and re-chained to
M2415's letters (A=U1 snRNA, C..L = proteins). Match key = (chain, res_id, atom_name), so we use
M2415 chain letters + M2415 numbering + the donor's standard atom names.

Chain B (5'SS substrate) and D (U1-A) are NOT scaffolded: B is the substrate (pocket template),
U1-A (SLII protein) is absent from the minimal 4PJO particle.
"""
import gemmi, sys, json, os, difflib, argparse

PROJ = "projects/CAMPAIGN"
sys.path.insert(0, f"{PROJ}/scripts")
from build_input import SUBUNITS

# M2415 chain letters in CASP subunit order
CHAINMAP = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L']
TARGETS = {CHAINMAP[i]: (name, kind, seq) for i, (name, kind, seq) in enumerate(SUBUNITS)}
PROT_TARGETS = {k: v for k, v in TARGETS.items() if v[1] == 'prot'}   # C..L
RNA_A = TARGETS['A']                                                   # U1 snRNA (chain A)

# 4PJO: the 4 copies (protein chains + the U1-snRNA-fragment chain). 5'SS chains (X/x/Y/y) skipped.
COPIES = {
    'copy1': (['A', 'B', 'C', 'D', 'E', 'F', 'G', 'K', 'L'], '1'),
    'copy2': (['a', 'b', 'c', 'd', 'e', 'f', 'g', 'k', 'l'], '2'),
    'copy3': (['O', 'P', 'Q', 'R', 'S', 'T', 'U', 'N', 'M'], '3'),
    'copy4': (['o', 'p', 'q', 'r', 's', 't', 'u', 'n', 'm'], '4'),
}

U1_EXCLUDE_MAX = 14   # M2415 U1 residues 1..14 left FREE (5'SS duplex)
U1_KEEP = (15, 165)   # keep SL1-4 + Sm-site core
MIN_BLOCK_PROT = 5
MIN_BLOCK_RNA = 4


def aa_residues(chain):
    """[(residue, one_letter)] for amino-acid residues only."""
    out = []
    for r in chain:
        info = gemmi.find_tabulated_residue(r.name)
        if info and info.is_amino_acid():
            out.append((r, info.one_letter_code.upper()))
    return out


def na_residues(chain):
    out = []
    for r in chain:
        info = gemmi.find_tabulated_residue(r.name)
        if info and info.is_nucleic_acid():
            out.append((r, r.name.strip()))
    return out


def align_blocks(donor_seq, target_seq, min_size):
    """difflib matching blocks (monotonic, non-overlapping); keep those >= min_size.
    Returns list of (donor_idx, target_pos_1based)."""
    sm = difflib.SequenceMatcher(None, donor_seq, target_seq, autojunk=False)
    pairs = []
    for b in sm.get_matching_blocks():
        if b.size < min_size:
            continue
        for k in range(b.size):
            pairs.append((b.a + k, b.b + k + 1))
    return pairs


MIN_MATCHED_PROT = 20   # a donor chain must cover >= this many residues of a target
MIN_LOCAL_IDENT = 0.7   # ... and >= this fraction of the DONOR chain (so it genuinely IS that protein)


def assign_copy(model, chain_names):
    """Assign each donor protein chain in the copy to the M2415 target it IS.
    Score = matched residues (via align_blocks); accept iff matched>=MIN_MATCHED_PROT and
    matched/donor_len>=MIN_LOCAL_IDENT. Returns {M2415_label: (donor_cn, chain, res, pairs, ident)}."""
    assign = {}
    for cn in chain_names:
        chs = [c for c in model if c.name == cn]
        if not chs:
            continue
        res = aa_residues(chs[0])
        if len(res) < MIN_MATCHED_PROT:
            continue
        ds = ''.join(x[1] for x in res)
        best = None
        for label, (name, kind, seq) in PROT_TARGETS.items():
            pairs = align_blocks(ds, seq, MIN_BLOCK_PROT)
            matched = len(pairs)
            ident = matched / len(ds)
            if matched < MIN_MATCHED_PROT or ident < MIN_LOCAL_IDENT:
                continue
            if best is None or matched > best[1]:
                best = (label, matched, pairs, ident)
        if best is None:
            continue
        label, matched, pairs, ident = best
        # keep the donor chain with the most matched residues if two contest a target
        if label not in assign or matched > assign[label][4]:
            assign[label] = (cn, chs[0], res, pairs, matched, ident)
    return assign


def copy_completeness(model, chain_names):
    """Total matched (protein) residues for this copy -> pick the most complete copy."""
    return sum(v[4] for v in assign_copy(model, chain_names).values())


def build(donor):
    st = gemmi.read_structure(f"{PROJ}/templates/cif/{donor}.cif")
    m = st[0]

    # pick the most complete copy
    comp = {name: copy_completeness(m, chains) for name, (chains, _) in COPIES.items()}
    best_copy = max(comp, key=comp.get)
    prot_chains, rna_chain = COPIES[best_copy]
    print(f"[{donor}] copy completeness (matched AA): {comp} -> using {best_copy}")

    out = gemmi.Structure()
    out.add_model(gemmi.Model("1"))
    out_chains = {}   # M2415 letter -> gemmi.Chain
    mappings = []
    per_chain = {}    # M2415 letter -> dict(donor, n_res, n_atoms, m2415_range, absent)

    def get_chain(label):
        if label not in out_chains:
            out_chains[label] = gemmi.Chain(label)
        return out_chains[label]

    def emit_residue(label, donor_res, m2415_num, resname):
        ch = get_chain(label)
        nr = gemmi.Residue()
        nr.name = resname
        nr.seqid = gemmi.SeqId(str(m2415_num))
        n_at = 0
        for a in donor_res:
            if a.element == gemmi.Element('H'):
                continue
            nr.add_atom(a)
            n_at += 1
        ch.add_residue(nr)
        mappings.append({"template_chain": label, "template_res": m2415_num,
                         "query_chain": label, "query_res": m2415_num})
        return n_at

    # ---- proteins C..L ----
    assign = assign_copy(m, prot_chains)
    for label, (name, kind, seq) in PROT_TARGETS.items():
        if label not in assign:
            per_chain[label] = {"donor": None, "absent": True,
                                "reason": "no donor chain (absent from minimal particle)", "name": name}
            print(f"  {label}={name}: ABSENT in donor")
            continue
        donor_cn, donor_chain, res, pairs, matched, ident = assign[label]
        n_at = 0
        nums = []
        for di, m2415_num in pairs:
            donor_res = res[di][0]
            n_at += emit_residue(label, donor_res, m2415_num, donor_res.name)
            nums.append(m2415_num)
        per_chain[label] = {"donor": donor_cn, "ident": round(ident, 3), "name": name,
                            "n_res": len(nums), "n_atoms": n_at,
                            "m2415_range": [min(nums), max(nums)] if nums else None, "absent": False}
        print(f"  {label}={name:7s} <- donor {donor_cn} (ident {ident:.2f}): "
              f"{len(nums)} res, {n_at} atoms, M2415 {min(nums)}-{max(nums)}")

    # ---- RNA chain A (U1 snRNA), keep 15-165 ----
    rc = [c for c in m if c.name == rna_chain][0]
    rres = na_residues(rc)
    rseq = ''.join(x[1] for x in rres)
    rpairs = align_blocks(rseq, RNA_A[2], MIN_BLOCK_RNA)
    n_at = 0
    nums = []
    for di, m2415_num in rpairs:
        if m2415_num <= U1_EXCLUDE_MAX or not (U1_KEEP[0] <= m2415_num <= U1_KEEP[1]):
            continue
        donor_res = rres[di][0]
        # residue name = M2415 nucleotide identity (matched -> same one-letter as donor)
        n_at += emit_residue('A', donor_res, m2415_num, RNA_A[2][m2415_num - 1])
        nums.append(m2415_num)
    per_chain['A'] = {"donor": rna_chain, "name": "U1_snRNA", "n_res": len(nums), "n_atoms": n_at,
                      "m2415_range": [min(nums), max(nums)] if nums else None, "absent": False,
                      "excluded": f"1-{U1_EXCLUDE_MAX} (left FREE for 5'SS duplex)"}
    print(f"  A=U1_snRNA <- donor {rna_chain}: {len(nums)} res, {n_at} atoms, "
          f"M2415 {min(nums)}-{max(nums)} (excluded 1-{U1_EXCLUDE_MAX})")

    # assemble in M2415 chain order
    for label in ['A'] + list(PROT_TARGETS.keys()):
        if label in out_chains and len(out_chains[label]):
            out[0].add_chain(out_chains[label])

    os.makedirs(f"{PROJ}/atom_templates", exist_ok=True)
    cif = f"{PROJ}/atom_templates/scaffold_{donor}.cif"
    out.setup_entities()
    out.make_mmcif_document().write_file(cif)
    json.dump(mappings, open(f"{PROJ}/atom_templates/scaffold_{donor}_mappings.json", "w"), indent=1)
    n_tot = sum(len(r) for c in out[0] for r in c)
    print(f"[{donor}] wrote {cif}: {len(out[0])} chains, "
          f"{sum(len(c) for c in out[0])} residues, {n_tot} atoms, {len(mappings)} mappings")
    return os.path.abspath(cif), mappings, per_chain, best_copy


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", default="4PJO")
    a = ap.parse_args()
    build(a.donor)
