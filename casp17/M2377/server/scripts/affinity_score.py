"""Affinity-aware interface score for the M1377 aptamer<->VEGF-HBD interface.

The expert brief argues the discriminator should be the AFFINITY-BEARING feature --
the aptamer loop/backbone burying the HBD basic patch + electrostatic complementarity
(negative RNA backbone over the positive surface) -- NOT the single U14<->Cys137 stack.
This module scores that, independent of how a pose was generated, so the hard anchor
gate can be demoted to a soft term safely.

Definitions (exact; chains A,B = VEGF protomers, C = RNA):
  basic patch (per protomer, VEGF165 numbering, verified in-model):
    R123 R124 K125 H126 K140 R145 R149 R156  (positive sidechain N atoms)
    S121 (epitope anchor, polar OG -- tracked separately, not in the electrostatic sum)
  electrostatic term  E = sum over basic-patch positive N atoms of s(d_nearest_RNA-phosphate-O)
    where the RNA phosphate O = {OP1,OP2,O1P,O2P}; s is a salt-bridge switch:
       s(d) = 1            d <= 3.5 A      (formed salt bridge)
              (6 - d)/2.5  3.5 < d < 6     (near)
              0            d >= 6
  burial term  B = # basic-patch sidechain heavy atoms within 5 A of any RNA heavy atom
  Reported PER CHAIN (A,B) and total; a good bivalent pose buries BOTH patches (C2).

Validation (run with --validate): positive control (gated pose-A models), the 5-8 A
'pose-B' band, off-surface (>15 A), and a hard scramble (RNA translated 100 A -> must be 0).
"""
from __future__ import annotations
import os, sys
import numpy as np
import gemmi

PROT_CHAINS = ("A", "B")
RNA_CHAIN = "C"
POS_N = {  # residue -> charged/aromatic-N sidechain atoms
    123: ("NE", "NH1", "NH2"), 124: ("NE", "NH1", "NH2"),
    125: ("NZ",), 126: ("ND1", "NE2"),
    140: ("NZ",), 145: ("NE", "NH1", "NH2"),
    149: ("NE", "NH1", "NH2"), 156: ("NE", "NH1", "NH2"),
}
PATCH_RES = sorted(set(POS_N) | {121})
PHOS_O = {"OP1", "OP2", "O1P", "O2P"}


def _switch(d):
    if d <= 3.5:
        return 1.0
    if d >= 6.0:
        return 0.0
    return (6.0 - d) / 2.5


def saltbridge(P, O):
    """Salt-bridge score: sum over positive-N atoms P of switch(nearest anion-O in O)."""
    P = np.asarray(P, float); O = np.asarray(O, float)
    if not len(P) or not len(O):
        return 0.0
    dmin = np.linalg.norm(P[:, None] - O[None], axis=-1).min(axis=1)
    return float(sum(_switch(d) for d in dmin))


def burial(H, A, cut=5.0):
    """# patch heavy atoms H within cut of any anion heavy atom A."""
    H = np.asarray(H, float); A = np.asarray(A, float)
    if not len(H) or not len(A):
        return 0
    return int((np.linalg.norm(H[:, None] - A[None], axis=-1).min(axis=1) < cut).sum())


def _arrays(pdb, shift=None):
    m = gemmi.read_structure(pdb)[0]
    pos_atoms = {ch: [] for ch in PROT_CHAINS}      # charged N coords per chain
    patch_heavy = {ch: [] for ch in PROT_CHAINS}    # all patch sidechain heavy coords
    rna_phos, rna_heavy = [], []
    for ch in m:
        if ch.name in PROT_CHAINS:
            for r in ch:
                if r.seqid.num in POS_N:
                    names = POS_N[r.seqid.num]
                    for a in r:
                        if a.name in names:
                            pos_atoms[ch.name].append([a.pos.x, a.pos.y, a.pos.z])
                if r.seqid.num in PATCH_RES:
                    for a in r:
                        if a.name not in ("N", "CA", "C", "O") and not a.element.is_hydrogen:
                            patch_heavy[ch.name].append([a.pos.x, a.pos.y, a.pos.z])
        elif ch.name == RNA_CHAIN:
            for r in ch:
                for a in r:
                    if a.element.is_hydrogen:
                        continue
                    p = [a.pos.x, a.pos.y, a.pos.z]
                    rna_heavy.append(p)
                    if a.name in PHOS_O:
                        rna_phos.append(p)
    rna_phos = np.array(rna_phos, float)
    rna_heavy = np.array(rna_heavy, float)
    if shift is not None:
        rna_phos = rna_phos + shift
        rna_heavy = rna_heavy + shift
    return pos_atoms, patch_heavy, rna_phos, rna_heavy


def score(pdb, shift=None):
    pos_atoms, patch_heavy, rna_phos, rna_heavy = _arrays(pdb, shift)
    out = {}
    Etot = Btot = 0.0
    for ch in PROT_CHAINS:
        P = np.array(pos_atoms[ch], float)
        H = np.array(patch_heavy[ch], float)
        if len(P) and len(rna_phos):
            dmin = np.linalg.norm(P[:, None] - rna_phos[None], axis=-1).min(axis=1)
            E = float(sum(_switch(d) for d in dmin))
        else:
            E = 0.0
        if len(H) and len(rna_heavy):
            dh = np.linalg.norm(H[:, None] - rna_heavy[None], axis=-1).min(axis=1)
            B = int((dh < 5.0).sum())
        else:
            B = 0
        out[f"E_{ch}"] = round(E, 2)
        out[f"B_{ch}"] = B
        Etot += E; Btot += B
    out["E_total"] = round(Etot, 2)
    out["B_total"] = int(Btot)
    # bivalency: both patches engaged (min over chains), penalize mono-engaged
    out["E_bivalent"] = round(min(out["E_A"], out["E_B"]), 2)
    return out


def _validate():
    SRC = "$NUCLEO_REPO/projects/CAMPAIGN/fleet_outputs_ahs_prod"
    import csv
    tsv = ("$NUCLEO_REPO/projects/CAMPAIGN"
           "/analysis/threading/results/anchor_pose_spread.tsv")
    rows = [r for r in csv.DictReader(open(tsv), delimiter="\t") if r["threading"] == "CLEAN"]
    def path(r):
        cell = r["cell"]; var = "a" if cell.startswith("a") else "b"
        msa = "_msa" if cell.endswith("1") else ""
        nm = f"M1377_cond_{var}{msa}"
        return f"{SRC}/{cell}/{nm}/seed_{r['seed']}/predictions/{nm}_seed_{r['seed']}_sample_{r['sample']}.pdb"
    def band(lo, hi, n=4):
        sel = [r for r in rows if lo <= float(r["anchor_max"]) < hi]
        return sel[:n]
    print("control                     E_A   E_B  E_biv  B_A B_B   anchor_max")
    for label, sel in [("pose-A gated (anchor<5)", band(0, 5)),
                       ("pose-B band (5-8)", band(5, 8)),
                       ("off-surface (>15)", band(15, 1e9))]:
        for r in sel:
            p = path(r)
            if not os.path.exists(p):
                continue
            s = score(p)
            print(f"  {label:24s} {s['E_A']:5.1f} {s['E_B']:5.1f} {s['E_bivalent']:5.1f} "
                  f"{s['B_A']:3d} {s['B_B']:3d}   {r['anchor_max']}")
    # hard scramble: translate RNA 100 A on a gated model -> must be exactly 0
    g = band(0, 5, 1)
    if g:
        p = path(g[0])
        s = score(p, shift=np.array([100.0, 100.0, 100.0]))
        print(f"\n  SCRAMBLE (RNA +100A)     E_total={s['E_total']}  B_total={s['B_total']}  (must be 0/0)")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--validate":
        _validate()
    else:
        for pdb in sys.argv[1:]:
            print(pdb, score(pdb))
