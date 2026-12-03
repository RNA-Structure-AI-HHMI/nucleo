#!/usr/bin/env python3
"""R2352 docking-REGISTER screen — shared geometry/reference module (analog of R2351 screen_bulge).

R2352 is a register-shift case, not a single bulge. Reference = 9K9G IC3 TLR (loop GAAA 56-59 docked into
receptor 206-212/221-225). The base-verified target->9K9G map is RMAP. Two complementary register metrics:
  recep_rmsd(atoms)    : all-atom RMSD of the predicted receptor (201-207,227-231) to 9K9G after Kabsch on the
                         receptor -> receptor internal-geometry fidelity.
  register_rmsd(atoms) : after superposing the predicted receptor on 9K9G, RMSD of the predicted LOOP (129-132)
                         to 9K9G's loop -> THE register signal (native/wrong dock = loop lands far; correct = near).
REF_PAIRS / DOCK_PAIRS (target numbering, from DSSR on 9K9G) drive DSSR-INF in the driver.
"""
import numpy as np
import biotite.structure.io.pdbx as pdbx
import biotite.structure.io.pdb as pdb

CIF = "$NUCLEO_REPO/projects/CAMPAIGN/atom_template/9K9G_motif.cif"

RMAP = {**{129+i: 56+i  for i in range(4)},
        **{201+i: 206+i for i in range(7)},
        **{227+i: 221+i for i in range(5)}}
LOOP = [129, 130, 131, 132]
REC  = [201, 202, 203, 204, 205, 206, 207, 227, 228, 229, 230, 231]
SEQLEN = 389

# DSSR-derived 9K9G receptor pairs, mapped to TARGET numbering:
DOCK_PAIRS = [(131, 203), (132, 230)]                              # loop<->receptor A-minor (register-defining)
STEM_PAIRS = [(201, 231), (202, 230), (203, 229), (204, 228), (207, 227)]
REF_PAIRS  = DOCK_PAIRS + STEM_PAIRS                               # 7 total

# 9K9G reference atoms by (target_resid, atom_name) — i.e. already renumbered to the target
_c = pdbx.get_structure(pdbx.CIFFile.read(CIF), model=1); _c = _c[_c.element != "H"]; _c = _c[_c.chain_id == "A"]
_inv = {v: k for k, v in RMAP.items()}
REF_ATOM = {}
for r, n, x in zip(_c.res_id, _c.atom_name, _c.coord):
    if int(r) in _inv:
        REF_ATOM[(_inv[int(r)], n)] = x

def load_all(p):
    if p.endswith(".cif"):
        a = pdbx.get_structure(pdbx.CIFFile.read(p), model=1)
    else:
        a = pdb.PDBFile.read(p).get_structure(model=1)
    return a

def _kabsch(P, Q):
    Pc = P - P.mean(0); Qc = Q - Q.mean(0)
    V, _, W = np.linalg.svd(Pc.T @ Qc); d = np.sign(np.linalg.det(V @ W))
    U = V @ np.diag([1, 1, d]) @ W
    return U, P.mean(0), Q.mean(0)

def _match(atoms, residues):
    """Paired (pred, ref) coords over all matched (resid, atom_name) for the given target residues."""
    idx = {(int(r), n): x for r, n, x in zip(atoms.res_id, atoms.atom_name, atoms.coord)}
    P, Q = [], []
    for t in residues:
        names = {n for (rr, n) in idx if rr == t} & {n for (rr, n) in REF_ATOM if rr == t}
        for n in names:
            P.append(idx[(t, n)]); Q.append(REF_ATOM[(t, n)])
    return np.array(P), np.array(Q)

def recep_rmsd(atoms):
    P, Q = _match(atoms, REC)
    if len(P) < 10: return float("nan")
    U, Pm, Qm = _kabsch(P, Q)
    Pf = (P - Pm) @ U + Qm
    return float(np.sqrt(((Pf - Q) ** 2).sum(1).mean()))

def register_rmsd(atoms):
    """Loop displacement after superposing on the receptor = docking register error."""
    Pr, Qr = _match(atoms, REC)
    Pl, Ql = _match(atoms, LOOP)
    if len(Pr) < 10 or len(Pl) < 6: return float("nan")
    U, Pm, Qm = _kabsch(Pr, Qr)
    Plf = (Pl - Pm) @ U + Qm
    return float(np.sqrt(((Plf - Ql) ** 2).sum(1).mean()))

def breaks(atoms):
    o3 = {int(r): x for r, n, x in zip(atoms.res_id, atoms.atom_name, atoms.coord) if n == "O3'"}
    pp = {int(r): x for r, n, x in zip(atoms.res_id, atoms.atom_name, atoms.coord) if n == "P"}
    return sum(1 for r in range(1, SEQLEN) if r in o3 and (r + 1) in pp and np.linalg.norm(o3[r] - pp[r + 1]) > 2.5)
