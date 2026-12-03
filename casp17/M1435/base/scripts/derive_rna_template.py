#!/usr/bin/env python3
"""Derive the M1435 RNA template (chains B + C) from PDB 4PLX.

Independent derivation for CASP17 M1435. The target's two RNA subunits are a
two-piece construct of the MALAT1 3' ENE+A element whose 76-nt single-chain form
was crystallized as 4PLX (Brown et al. 2014, released 2014 -> pre-cutoff).

This script does NOT assume the mapping -- it discovers and asserts it:
  * reads every NCS copy in 4PLX and picks the complete one,
  * normalizes modified residue names (GTP -> G at the 5' end, A23 -> A at the 3' end),
  * finds, by exhaustive character-by-character search, where each target subunit
    occurs in the source chain,
  * emits the two target chains with target-local numbering,
  * writes an auditable mapping TSV.

Usage:
    python3 derive_rna_template.py --cif templates/cif/4PLX.cif --out templates/src/M1435_rna_4plx.pdb
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import gemmi

TARGET_B = "GGAAGGUUUUUCUUUUCC"
TARGET_C = "GGUUUUGCUUUUUGGCCUUUCUUAAAAAAAAAAAAAGCAAAA"

# 4PLX uses GTP for the 5'-terminal G (transcription start) and A23 for the
# 3'-terminal A (a 3'-deoxy/modified adenosine). Both normalize to standard bases.
RESNAME_TO_BASE = {"A": "A", "C": "C", "G": "G", "U": "U", "GTP": "G", "A23": "A"}

BACKBONE = {
    "P", "OP1", "OP2", "O1P", "O2P",
    "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'",
}
BASE_ATOMS = {
    "A": {"N9", "C8", "N7", "C5", "C6", "N6", "N1", "C2", "N3", "C4"},
    "G": {"N9", "C8", "N7", "C5", "C6", "O6", "N1", "C2", "N2", "N3", "C4"},
    "C": {"N1", "C2", "O2", "N3", "C4", "N4", "C5", "C6"},
    "U": {"N1", "C2", "O2", "N3", "C4", "O4", "C5", "C6"},
}


def rna_residues(chain: gemmi.Chain) -> list[gemmi.Residue]:
    return [r for r in chain if r.name.strip().upper() in RESNAME_TO_BASE]


def seq_of(residues: list[gemmi.Residue]) -> str:
    return "".join(RESNAME_TO_BASE[r.name.strip().upper()] for r in residues)


def build_residue(src: gemmi.Residue, base: str, seqid: int) -> tuple[gemmi.Residue, list[str]]:
    """Return a FRESH residue holding only standard, normalized, single-altloc atoms.

    Building a new residue (rather than mutating + remove_atom) avoids gemmi's
    remove_atom() key lookup, which fails once atom names have been renamed.
    """
    allowed = BACKBONE | BASE_ATOMS[base]
    removed: list[str] = []
    best: dict[str, gemmi.Atom] = {}
    for atom in src:
        nm = atom.name.strip()
        nm = {"O1P": "OP1", "O2P": "OP2"}.get(nm, nm)
        if atom.element == gemmi.Element("H"):
            continue
        if nm not in allowed:
            removed.append(nm)
            continue
        prev = best.get(nm)
        if prev is None or atom.occ > prev.occ:
            best[nm] = atom
    res = gemmi.Residue()
    res.name = base
    res.seqid = gemmi.SeqId(seqid, " ")
    res.het_flag = "A"
    for nm, atom in best.items():
        a = gemmi.Atom()
        a.name = nm
        a.element = atom.element
        a.pos = atom.pos
        a.b_iso = atom.b_iso
        a.occ = 1.0
        res.add_atom(a)
    return res, sorted(set(removed))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cif", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    st = gemmi.read_structure(str(args.cif))
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    model = st[0]

    # ---- audit every NCS copy, pick the complete one -------------------------
    print("NCS copy audit:")
    best = None
    for chain in model:
        res = rna_residues(chain)
        if not res:
            continue
        s = seq_of(res)
        has_b = TARGET_B in s
        has_c = TARGET_C in s
        print(f"  chain {chain.name}: {len(res)} nt | contains B: {has_b} | contains C: {has_c}")
        if has_b and has_c and best is None:
            best = (chain.name, res, s)
    if best is None:
        print("FATAL: no NCS copy contains both target subunits", file=sys.stderr)
        return 1
    src_name, residues, s = best
    print(f"  -> using source chain {src_name} ({len(residues)} nt)")

    # ---- discover the mapping (do not assume it) ----------------------------
    def locate(sub: str, label: str) -> int:
        hits = [i for i in range(len(s) - len(sub) + 1) if s[i:i + len(sub)] == sub]
        if len(hits) != 1:
            raise SystemExit(f"FATAL: subunit {label} matches {len(hits)} times in source (need exactly 1)")
        return hits[0]

    off_b = locate(TARGET_B, "B")
    off_c = locate(TARGET_C, "C")
    print(f"discovered mapping: B -> source 1-based {off_b+1}..{off_b+len(TARGET_B)}"
          f" | C -> source 1-based {off_c+1}..{off_c+len(TARGET_C)}")
    gap = s[off_b + len(TARGET_B):off_c]
    print(f"omitted segment between B and C ({len(gap)} nt): {gap}")
    assert off_c > off_b + len(TARGET_B), "subunits overlap -- mapping is wrong"

    # ---- build the two target chains ---------------------------------------
    out = gemmi.Structure()
    out.name = "M1435_RNA_from_4PLX"
    out.spacegroup_hm = "P 1"
    om = gemmi.Model("1")
    mapping = []
    chains = {}
    for tgt_chain, sub, off in (("B", TARGET_B, off_b), ("C", TARGET_C, off_c)):
        ch = gemmi.Chain(tgt_chain)
        for k in range(len(sub)):
            src = residues[off + k]
            base = RESNAME_TO_BASE[src.name.strip().upper()]
            assert base == sub[k], f"base mismatch at {tgt_chain}{k+1}"
            orig_name = src.name
            new, removed = build_residue(src, base, k + 1)
            ch.add_residue(new)
            mapping.append({
                "target_chain": tgt_chain,
                "target_resid": k + 1,
                "base": base,
                "source_chain": src_name,
                "source_pos_1based": off + k + 1,
                "source_seqid": src.seqid.num,
                "source_resname": orig_name,
                "removed_atoms": ",".join(removed),
                "n_atoms_out": len(new),
            })
        chains[tgt_chain] = ch
        om.add_chain(ch)
    out.add_model(om)
    out.setup_entities()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.suffix.lower() == ".pdb":
        out.write_pdb(str(args.out))
    else:
        out.make_mmcif_document().write_file(str(args.out))
    map_path = args.out.with_suffix(".mapping.tsv")
    with map_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(mapping[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(mapping)

    # ---- revalidate ---------------------------------------------------------
    chk = gemmi.read_structure(str(args.out))
    got = {c.name: "".join(RESNAME_TO_BASE[r.name] for r in c if r.name in RESNAME_TO_BASE)
           for c in chk[0]}
    assert got.get("B") == TARGET_B, f"chain B roundtrip failed: {got.get('B')}"
    assert got.get("C") == TARGET_C, f"chain C roundtrip failed: {got.get('C')}"
    print(f"\nOK wrote {args.out}  (B={len(got['B'])} nt, C={len(got['C'])} nt)")
    print(f"OK wrote {map_path}")
    missing = [f"{m['target_chain']}{m['target_resid']}" for m in mapping if m["n_atoms_out"] < 18]
    if missing:
        print(f"NOTE residues with <18 atoms (possible missing atoms): {missing}")
    print("NOTE 4PLX flags the terminal A23/A76 sugar (C1' chirality) -- validate after relax.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
