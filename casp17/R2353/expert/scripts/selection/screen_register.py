#!/usr/bin/env python3
"""R2353 docking-REGISTER screen — shared geometry/reference module (analog of R2352 screen_register).
Reference = 3MXH Vc2 TLR (loop GAAA 32-35 docked into receptor 58-64/76-80). Two register metrics:
  recep_rmsd(atoms)    : all-atom RMSD of the predicted receptor (206-212,232-236) to 3MXH after Kabsch on the
                         receptor -> receptor internal-geometry fidelity.
  register_rmsd(atoms) : after superposing the receptor on 3MXH, RMSD of the predicted LOOP (134-137) to 3MXH's
                         loop -> THE register signal (native/wrong dock = loop lands far; correct = near).
REF_PAIRS / DOCK_PAIRS (target numbering, from DSSR on 3MXH) drive DSSR-INF in the driver. The Vc2 receptor uses
base triples / non-canonical pairs (11-nt receptor); REF_PAIRS = the cross-strand receptor pairs + the one
loop<->receptor docking pair DSSR calls (loop-closing + intra-strand-adjacent pairs excluded, as for R2352).
"""
import numpy as np
import biotite.structure.io.pdbx as pdbx
import biotite.structure.io.pdb as pdb

CIF = "$NUCLEO_REPO/projects/CAMPAIGN/atom_template/3MXH_motif.cif"

RMAP = {**{134+i: 32+i for i in range(4)},
        **{206+i: 58+i for i in range(7)},
        **{232+i: 76+i for i in range(5)}}
LOOP = [134, 135, 136, 137]
REC  = [206, 207, 208, 209, 210, 211, 212, 232, 233, 234, 235, 236]
SEQLEN = 394

# DSSR-derived 3MXH Vc2 receptor pairs, mapped to TARGET numbering:
DOCK_PAIRS = [(137, 235)]                                          # loop<->receptor (the one DSSR calls a pair)
STEM_PAIRS = [(206, 236), (207, 235), (208, 234), (209, 233), (210, 234), (211, 233), (212, 232)]
REF_PAIRS  = DOCK_PAIRS + STEM_PAIRS                               # 8 total

# 3MXH reference atoms by (target_resid, atom_name) — chain A (relabeled from R), RNA only, renumbered to the target
_c = pdbx.get_structure(pdbx.CIFFile.read(CIF), model=1); _c = _c[_c.element != "H"]; _c = _c[_c.chain_id == "A"]
_c = _c[[str(x).strip() in ("A", "U", "G", "C") for x in _c.res_name]]
_inv = {v: k for k, v in RMAP.items()}
REF_ATOM = {}
for r, n, x in zip(_c.res_id, _c.atom_name, _c.coord):
    if int(r) in _inv:
        REF_ATOM[(_inv[int(r)], n)] = x

def load_all(p):
    if p.endswith(".cif"):
        return pdbx.get_structure(pdbx.CIFFile.read(p), model=1)
    return pdb.PDBFile.read(p).get_structure(model=1)

def _kabsch(P, Q):
    Pc = P - P.mean(0); Qc = Q - Q.mean(0)
    V, _, W = np.linalg.svd(Pc.T @ Qc); d = np.sign(np.linalg.det(V @ W))
    return V @ np.diag([1, 1, d]) @ W, P.mean(0), Q.mean(0)

def _match(atoms, residues):
    idx = {(int(r), n): x for r, n, x in zip(atoms.res_id, atoms.atom_name, atoms.coord)}
    P, Q = [], []
    for t in residues:
        for n in {n for (rr, n) in idx if rr == t} & {n for (rr, n) in REF_ATOM if rr == t}:
            P.append(idx[(t, n)]); Q.append(REF_ATOM[(t, n)])
    return np.array(P), np.array(Q)

def recep_rmsd(atoms):
    P, Q = _match(atoms, REC)
    if len(P) < 10: return float("nan")
    U, Pm, Qm = _kabsch(P, Q)
    return float(np.sqrt((((P - Pm) @ U + Qm - Q) ** 2).sum(1).mean()))

def register_rmsd(atoms):
    Pr, Qr = _match(atoms, REC); Pl, Ql = _match(atoms, LOOP)
    if len(Pr) < 10 or len(Pl) < 6: return float("nan")
    U, Pm, Qm = _kabsch(Pr, Qr)
    return float(np.sqrt((((Pl - Pm) @ U + Qm - Ql) ** 2).sum(1).mean()))

def breaks(atoms):
    o3 = {int(r): x for r, n, x in zip(atoms.res_id, atoms.atom_name, atoms.coord) if n == "O3'"}
    pp = {int(r): x for r, n, x in zip(atoms.res_id, atoms.atom_name, atoms.coord) if n == "P"}
    return sum(1 for r in range(1, SEQLEN) if r in o3 and (r + 1) in pp and np.linalg.norm(o3[r] - pp[r + 1]) > 2.5)
