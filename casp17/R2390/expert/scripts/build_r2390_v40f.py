"""Build the R2390 v40f human CASP TS submission (register hedge): 3 v40e models (our 8HB8
register) + 2 AHS models (alternate shifted register). Emits every model in the OFFICIAL
rna_template atom order (chain 0, res1 = P/OP1/OP2, NO OP3) so all 5 share one layout, plus
the l01 ligand (chain 1, prime-free element+counter names, pLDDT). Mirrors the accepted v40e
formatting (build_r2390_human.py): human AUTHOR code, R2387-altitude METHOD.

Per model the pLDDT + 5'-phosphate source differs:
  - v40e models are 5'-OH with placeholder B -> build P/OP1/OP2 via NeRF, restore pLDDT from
    the matched track-2 raw prediction (RNA by resid+atom; NMN positionally in CCD order).
  - AHS models already carry chain0/1, l01, real pLDDT and a 5'-phosphate -> keep their coords
    + B-factors, just drop OP3 and re-emit in template order.
"""
from pathlib import Path
import numpy as np

PROJ = Path("$NUCLEO_REPO/projects/CAMPAIGN")
TEMPLATE = PROJ / "CASP_templates_plaintext" / "rna_template.txt"
NMN_TPL = PROJ / "holo_relax" / "nmn_template.pdb"
OUT = PROJ / "R2390_RA_v40f" / "R2390_DASLAB_human_v40f.pdb"
TARGET, AUTHOR = "R2390", "<AUTHOR_CODE>"
RNA_CHAIN, LIG_CHAIN, LIG_RESNAME = "0", "1", "l01"

# (rank, structure, plddt/5'P source or None if the structure already carries pLDDT+phosphate)
MODELS = [
    ("rank_01", PROJ / "R2390_RA_v40e/rank_01.pdb", PROJ / "saved_track2/raw_predictions/R2390_seed_202_sample_2.pdb"),
    ("rank_02", PROJ / "R2390_RA_v40e/rank_02.pdb", PROJ / "saved_track2/raw_predictions/R2390_seed_202_sample_2.pdb"),
    ("rank_03", PROJ / "R2390_RA_v40e/rank_04.pdb", PROJ / "saved_track2/raw_predictions/R2390_seed_505_sample_1.pdb"),
    ("rank_04", PROJ / "ahs_best5/rank_4.pdb", None),
    ("rank_05", PROJ / "ahs_best5/rank_5.pdb", None),
]

METHOD_LINES = [
    "RNAnix v1 (AlphaFold3-architecture RNA structure prediction). The target is a 34-nt RNA in "
    "complex with NMN (nicotinamide mononucleotide), identified as a minimal, divergent NAD+-II "
    "(pnuC-motif) riboswitch aptamer by sequence and structural homology to deposited NAD+-II/NMN "
    "crystal structures. NMN was supplied to complex-trained checkpoints as a ligand.",
    "Candidate models were drawn from a conditioning-diverse fleet prediction pool (varying MSA "
    "usage, 3D template count, and atom-template/contact conditioning) and ranked by a structural "
    "mechanism-consistency score together with predicted confidence (pLDDT). The five models hedge "
    "the dominant structural uncertainty, the pseudoknot register: three adopt the "
    "crystal-consistent P1/PK register and two adopt the model's alternative shifted register.",
    "Each model was refined by OpenMM amber14-all energy minimization of the RNA; 5'-phosphate "
    "atoms and pLDDT B-factors were restored after minimization.",
]

D2R = np.pi / 180.0
FIVEP = ["P", "OP1", "OP2"]


def dihedral(p0, p1, p2, p3):
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 /= np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w))


def place(A, B, C, length, angle, dih):
    bc = (C - B); bc /= np.linalg.norm(bc)
    n = np.cross(B - A, bc); n /= np.linalg.norm(n)
    m = np.cross(n, bc)
    d2 = np.array([-length * np.cos(angle), length * np.sin(angle) * np.cos(dih),
                    length * np.sin(angle) * np.sin(dih)])
    return C + np.column_stack([bc, m, n]) @ d2


def read_rna(path):
    """(resid,name) -> dict(xyz, b, elem) for RNA atoms (any chain)."""
    d = {}
    for l in open(path):
        if l.startswith(("ATOM", "HETATM")) and l[17:20].strip() in ("A", "U", "G", "C"):
            nm = l[12:16].strip()
            if nm.startswith("H"):
                continue
            d[(int(l[22:26]), nm)] = dict(
                xyz=np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])]),
                b=float(l[60:66]), elem=(l[76:78].strip() or nm[0]))
    return d


def read_ligand(path):
    """ordered list (CCD order) of dict(xyz, b, elem) for NMN/l01 heavy atoms."""
    out = []
    for l in open(path):
        if l.startswith(("ATOM", "HETATM")) and l[17:20].strip() in ("NMN", "l01"):
            nm = l[12:16].strip()
            if nm.startswith("H"):
                continue
            out.append(dict(xyz=np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])]),
                            b=float(l[60:66]), elem=(l[76:78].strip() or nm[0])))
    return out


def template_order():
    order, seen = [], set()
    for l in open(TEMPLATE):
        if l.startswith("ATOM") and l[17:20].strip() in ("A", "U", "G", "C"):
            key = (int(l[22:26]), l[12:16].strip())
            if key not in seen:
                seen.add(key); order.append((key[0], key[1], l[17:20].strip()))
    return order


def atom_line(serial, name, resn, chain, resid, xyz, b, elem, het=False):
    rec = "HETATM" if het else "ATOM  "
    nf = (" " + name.ljust(3))[:4] if len(name) < 4 else name
    return (f"{rec}{serial:>5d} {nf} {resn:>3s} {chain}{resid:>4d}    "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00{b:6.2f}          {elem:>2s}")


def build_model(struct, src):
    rna = read_rna(struct)
    lig = read_ligand(struct)
    src_rna = read_rna(src) if src else None
    src_lig = read_ligand(src) if src else None
    # 5'-phosphate: ensure P/OP1/OP2 exist (drop OP3). Build via NeRF if absent (5'-OH).
    if (1, "P") not in rna:
        C4, C5, O5 = rna[(1, "C4'")]["xyz"], rna[(1, "C5'")]["xyz"], rna[(1, "O5'")]["xyz"]
        if src_rna and (1, "P") in src_rna:
            dih = dihedral(src_rna[(1, "C4'")]["xyz"], src_rna[(1, "C5'")]["xyz"],
                           src_rna[(1, "O5'")]["xyz"], src_rna[(1, "P")]["xyz"])
            bph = {a: src_rna[(1, a)]["b"] for a in FIVEP}
        else:
            dih = -150 * D2R; bph = {a: 70.0 for a in FIVEP}
        P = place(C4, C5, O5, 1.60, 120.5 * D2R, dih)
        rna[(1, "P")] = dict(xyz=P, b=bph["P"], elem="P")
        for a, off in [("OP1", 60 * D2R), ("OP2", -60 * D2R)]:
            rna[(1, a)] = dict(xyz=place(C5, O5, P, 1.48, 108.0 * D2R, dih + off), b=bph[a], elem="O")
    # restore RNA pLDDT from source (v40e); AHS keeps its own
    if src_rna:
        for k in rna:
            if k in src_rna:
                rna[k]["b"] = src_rna[k]["b"]
    # ligand pLDDT: positional from source NMN (v40e); AHS keeps its own
    if src_lig:
        assert len(src_lig) == len(lig) == 22
        for i in range(len(lig)):
            lig[i]["b"] = src_lig[i]["b"]
    return rna, lig


def build():
    order = template_order()
    out = ["PFRMAT TS", f"TARGET {TARGET}", f"AUTHOR {AUTHOR}"] + [f"METHOD {m}" for m in METHOD_LINES]
    layouts = []
    for mi, (rank, struct, src) in enumerate(MODELS, 1):
        rna, lig = build_model(struct, src)
        out.append(f"MODEL {mi}"); out.append("PARENT N/A")
        serial = 1; layout = []
        for resid, name, resn in order:
            a = rna[(resid, name)]
            out.append(atom_line(serial, name, resn, RNA_CHAIN, resid, a["xyz"], a["b"], a["elem"]))
            layout.append((name, resid)); serial += 1
        out.append(f"TER   {serial:>5d}      {order[-1][2]:>3s} {RNA_CHAIN}{order[-1][0]:>4d}")
        serial += 1
        cnt = {}
        for a in lig:
            e = a["elem"].upper(); cnt[e] = cnt.get(e, 0) + 1
            out.append(atom_line(serial, f"{e}{cnt[e]}", LIG_RESNAME, LIG_CHAIN, 1, a["xyz"], a["b"], e, het=True))
            layout.append((f"{e}{cnt[e]}", 1)); serial += 1
        out.append(f"TER   {serial:>5d}      {LIG_RESNAME:>3s} {LIG_CHAIN}{1:>4d}")
        out.append("ENDMDL")
        layouts.append(tuple(layout))
    assert len(set(layouts)) == 1, "models differ in atom layout"
    OUT.write_text("\n".join(l.rstrip() for l in out) + "\nEND\n")
    n = sum(1 for l in out if l.startswith(("ATOM", "HETATM")))
    print(f"[ok] wrote {OUT} (5 models, {len(layouts[0])} atoms/model, {n} total)")


if __name__ == "__main__":
    build()
