#!/usr/bin/env python3
"""Build a CASP17 PFRMAT LG (ligand pose) submission for R2365 (RNA-GTP complex).

Layout per the CASP17 format page, Example 6.1 (blocks 1+2, pose-only / P-task):

    PFRMAT LG
    TARGET <id>
    AUTHOR <code>
    METHOD <lines>
    MODEL n
    PARENT N/A
    <receptor ATOM lines, CASP TS format, chain 0>
    TER
    LIGAND 001 LIG
    LIG
         RDKit          3D
    <V2000 mol block: counts / atoms / bonds>
    M  END
    ... (MODEL 2 .. 5) ...
    END

Receptor coordinates are taken verbatim from the already-built TS submission
(so the RNA atoms are byte-identical to the scored TS file). Ligand coordinates
are the predicted GTP pose (relaxed, same frame as the receptor); bond orders are
assigned from the target's canonical GTP SMILES so connectivity is valid.
"""
import argparse, sys
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import AllChem

# Canonical GTP SMILES from the CASP17 R2365 target description.
GTP_SMILES = "c1nc2c(n1[C@H]3[C@@H]([C@@H]([C@H](O3)CO[P@](=O)(O)O[P@](=O)(O)OP(=O)(O)O)O)O)N=C(NC2=O)N"


def ts_models(ts_pdb: Path):
    """Return list of receptor-ATOM-line blocks, one per MODEL, from a TS file."""
    blocks, cur = [], None
    for ln in ts_pdb.read_text().splitlines():
        if ln.startswith("MODEL "):
            cur = []
        elif ln.startswith("ENDMDL"):
            blocks.append(cur); cur = None
        elif cur is not None and ln.startswith("ATOM"):
            cur.append(ln)
    return blocks


def ligand_molblock(pick_pdb: Path, template: Chem.Mol) -> str:
    """Extract the GTP HETATM block, assign bond orders from the SMILES template,
    return a V2000 mol block named 'LIG'. Verifies heavy-atom connectivity."""
    het = [ln for ln in pick_pdb.read_text().splitlines() if ln.startswith("HETATM")]
    block = "\n".join(het) + "\nEND\n"
    raw = Chem.MolFromPDBBlock(block, removeHs=True, proximityBonding=True)
    if raw is None:
        sys.exit(f"[error] RDKit could not parse GTP from {pick_pdb}")
    mol = AllChem.AssignBondOrdersFromTemplate(template, raw)
    # Connectivity check: heavy-atom graph must match the template (ignore stereo/charge).
    a = Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=False)
    b = Chem.MolToSmiles(Chem.RemoveHs(template), isomericSmiles=False)
    if a != b:
        sys.exit(f"[error] {pick_pdb.name}: connectivity mismatch\n  got      {a}\n  template {b}")
    mol.SetProp("_Name", "LIG")
    return Chem.MolToMolBlock(mol, kekulize=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="R2365")
    ap.add_argument("--ts", required=True, type=Path, help="already-built TS submission (receptor source)")
    ap.add_argument("--picks", nargs=5, required=True, type=Path, help="5 pick PDBs (GTP source), MODEL 1..5 order")
    ap.add_argument("--author", required=True)
    ap.add_argument("--method-file", required=True, type=Path)
    ap.add_argument("--ligand-id", default="001")
    ap.add_argument("--ligand-name", default="LIG")
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()

    template = Chem.MolFromSmiles(GTP_SMILES)
    if template is None:
        sys.exit("[error] bad GTP SMILES template")
    recv = ts_models(args.ts)
    if len(recv) != 5:
        sys.exit(f"[error] expected 5 receptor MODELs in {args.ts}, got {len(recv)}")
    method = [l.rstrip() for l in args.method_file.read_text().splitlines() if l.strip()]

    out = ["PFRMAT LG", f"TARGET {args.target}", f"AUTHOR {args.author}"]
    out += [f"METHOD {l}" for l in method]
    for i, (rblock, pick) in enumerate(zip(recv, args.picks), start=1):
        mb = ligand_molblock(pick, template).rstrip("\n").splitlines()
        # MolToMolBlock line 0 is the title ("LIG"); keep it as the molblock title line.
        out.append(f"MODEL {i}")
        out.append("PARENT N/A")
        out.extend(rblock)
        out.append("TER")
        out.append(f"LIGAND {args.ligand_id} {args.ligand_name}")
        out.extend(mb)            # title 'LIG', program line, blank, counts, atoms, bonds, 'M  END'
        print(f"[ok] MODEL {i}: {len(rblock)} receptor atoms + GTP ({pick.name})", file=sys.stderr)
    out.append("END")
    args.output.write_text("\n".join(out) + "\n")
    print(f"[ok] wrote {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
