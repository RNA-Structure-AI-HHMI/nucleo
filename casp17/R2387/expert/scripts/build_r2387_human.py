"""Build the R2387 human-track CASP submission from the 20260623 final bundle.

Per rank: RNA (chain A -> "0") + NAD ligand (chain B -> "1", resname NAD/various -> "l01",
atom names relabeled to prime-free generic element+counter, matching the CASP-accepted
convention used in the already-submitted R2387 server tracks). RNA atoms restored
(5'-OP3 + pLDDT B-factor) from matched pre-OpenMM sources for ranks 1,2,4,5; rank 3 was
already restored. Ligand B-factor restored positionally from the same pre-OpenMM sources
(same atom order/count verified) for ranks 1,2,4,5; rank 3 already has nonzero B-factors.
"""
import sys
from pathlib import Path

RESTORED_RNA = {
    1: "<SCRATCH>/rank01_rna_restored.pdb",
    2: "<SCRATCH>/rank02_rna_restored.pdb",
    3: None,  # use original final_bundle/rank03.pdb directly (already restored)
    4: "<SCRATCH>/rank04_rna_restored.pdb",
    5: "<SCRATCH>/rank05_rna_restored.pdb",
}
ORIG_SOURCE_FOR_LIGAND_BFACTOR = {
    1: "$NUCLEO_REPO/projects/CAMPAIGN/20260619_R2387_itt/holo_relax_combv3/rank_02_in.pdb",
    2: "$NUCLEO_REPO/projects/CAMPAIGN/holo_relax/ahs_rank_01_in.pdb",
    3: None,
    4: "$NUCLEO_REPO/projects/CAMPAIGN/20260619_R2387_itt/holo_relax_v7/rank_05_in.pdb",
    5: "$NUCLEO_REPO/projects/CAMPAIGN/20260619_R2387_itt/holo_relax_combv5/rank_05_in.pdb",
}
FINAL_BUNDLE_DIR = Path("$NUCLEO_REPO/projects/CAMPAIGN/20260623_R2387_final_bundle")
LIG_CHAIN = "1"
LIG_RESNAME = "l01"
RNA_CHAIN = "0"
TARGET = "R2387"
AUTHOR = "<AUTHOR_CODE>"
OUT = Path("$NUCLEO_REPO/projects/CAMPAIGN/20260623_R2387_final_bundle_casp/R2387_DASLAB_human.pdb")

METHOD_LINES = [
    "RNAnix v1 (AlphaFold3-architecture RNA structure prediction). The target is a 43-nt "
    "RNA in complex with NAD+, identified as an NAD+-II (pnuC-motif) riboswitch aptamer by "
    "sequence and structural homology to deposited NAD+-II crystal structures. NAD+ was "
    "supplied to complex-trained checkpoints as a ligand.",
    "Candidate models were drawn from a conditioning-diverse fleet prediction pool (varying "
    "MSA usage, 3D template count, and atom-template/contact conditioning) and ranked by a "
    "structural mechanism-consistency score together with predicted confidence (pLDDT).",
    "Each model was refined by OpenMM amber14-all energy minimization of the RNA; 5'-PO3 "
    "atoms and pLDDT B-factors were restored after minimization.",
]


def read_lines(path):
    return Path(path).read_text().splitlines()


def rna_atoms_for_rank(rank):
    src = RESTORED_RNA[rank] or (FINAL_BUNDLE_DIR / f"rank{rank:02d}.pdb")
    return [ln for ln in read_lines(src) if ln.startswith("ATOM")]


def ligand_hetatms_for_rank(rank):
    bundle_path = FINAL_BUNDLE_DIR / f"rank{rank:02d}.pdb"
    hets = [ln for ln in read_lines(bundle_path) if ln.startswith("HETATM")]
    src = ORIG_SOURCE_FOR_LIGAND_BFACTOR[rank]
    if src is not None:
        orig_hets = [ln for ln in read_lines(src) if ln.startswith("HETATM")]
        assert len(orig_hets) == len(hets), f"rank{rank}: ligand atom count mismatch"
        # verify element order matches before trusting positional B-factor transfer
        for o, h in zip(orig_hets, hets):
            assert o[76:78] == h[76:78], f"rank{rank}: element mismatch {o[76:78]} vs {h[76:78]}"
        hets = [h[:60] + o[60:66] + h[66:] for o, h in zip(orig_hets, hets)]
    return hets


def relabel_ligand(hets):
    out = []
    elem_count = {}
    for ln in hets:
        elem = ln[76:78].strip() or ln[12:16].strip()[0]
        elem_count[elem] = elem_count.get(elem, 0) + 1
        new_name = f"{elem}{elem_count[elem]}"
        name_field = (" " + new_name.ljust(3))[:4]
        line = ln[:6] + ln[6:11] + " " + name_field + " " + LIG_RESNAME + " " + LIG_CHAIN + ln[22:80]
        out.append(line.rstrip())
    return out


def renumber(lines, start=1):
    out = []
    serial = start
    for ln in lines:
        out.append(ln[:6] + f"{serial:>5d}" + ln[11:])
        serial += 1
    return out, serial


def ter_record(serial, resname, chain, resid):
    body = f"TER   {serial:>5d}      {resname:>3s} {chain}{resid:>4d}"
    return body.ljust(81)


def build():
    out = ["PFRMAT TS", f"TARGET {TARGET}", f"AUTHOR {AUTHOR}"]
    for ln in METHOD_LINES:
        out.append(f"METHOD {ln}")

    fingerprints = []
    for rank in range(1, 6):
        rna = rna_atoms_for_rank(rank)
        lig = relabel_ligand(ligand_hetatms_for_rank(rank))
        # rewrite RNA chain id col 22 -> "0"
        rna = [ln[:21] + RNA_CHAIN + ln[22:] for ln in rna]
        rna_renum, next_serial = renumber(rna, start=1)
        lig_renum, next_serial = renumber(lig, start=next_serial)
        fp = [(ln[12:16], ln[17:20], ln[22:26]) for ln in rna_renum + lig_renum]
        fingerprints.append(fp)

        out.append(f"MODEL {rank}")
        out.append("PARENT N/A")
        out.extend(rna_renum)
        rna_ter_serial = len(rna_renum) + 1
        out.append(ter_record(rna_ter_serial, rna_renum[-1][17:20], RNA_CHAIN, int(rna_renum[-1][22:26])))
        lig_renum2, lig_next_serial = renumber(lig, start=rna_ter_serial + 1)
        out.extend(lig_renum2)
        out.append(ter_record(lig_next_serial, LIG_RESNAME, LIG_CHAIN, 1))
        out.append("ENDMDL")

    if len(set(tuple(fp) for fp in fingerprints)) != 1:
        print("[error] atom layout differs across ranks", file=sys.stderr)
        for i, fp in enumerate(fingerprints, 1):
            print(f"  rank{i}: n={len(fp)} first={fp[0]} last={fp[-1]}", file=sys.stderr)
        sys.exit(1)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(out) + "\nEND")
    print(f"[ok] wrote {OUT}")


if __name__ == "__main__":
    build()
