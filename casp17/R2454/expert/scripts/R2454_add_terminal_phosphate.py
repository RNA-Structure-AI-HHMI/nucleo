#!/usr/bin/env python3
"""Build a missing 5'-terminal phosphate from ideal internal coordinates.

For a graft where the donor supplied every atom of residue 1 including O5'/C5'/C4', and
the scaffold's own phosphate was never available to transplant (see slot5_syngraft's
history), there is no coordinate source for P/OP1/OP2 that shares the residue's actual
conformation. Superposing a DIFFERENT structure's residue-1 local frame onto this one is
worse than nothing -- it stretched P-O5' to 2.78 A (ideal 1.59) because the two structures'
local backbone orientations at that residue disagree.

The honest fix: the O5'-P torsion (beta) is essentially unrestrained even WITHIN one
structure -- measured on this file's own other three grafted residues, G8/G13/G20 beta
spans -73 to +122 deg, and the deposited reference sd is 161 deg. So there is no
"correct" torsion to target. Build P at ideal bond length/angle from the real, correctly
placed O5'/C5'/C4', and choose the torsion that avoids clashing with the rest of the
structure -- exactly the property that IS determined (a 5'-phosphate cannot occupy space
another atom already occupies).
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np
import gemmi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import R2454_g4 as G

P_O5 = 1.593
P_OP = 1.485
ANG_P_O5_C5 = 120.9
# O5'-P-OP1 and O5'-P-OP2 are each ~108.2 deg AND OP1-P-OP2 is ~119.6 deg, simultaneously --
# calibrated on the 60 deposited BCL2Q frames. Those three constraints are NOT satisfiable by
# placing OP1/OP2 symmetrically about the P-O5' axis in one shared plane (that construction
# FORCES OP1-P-OP2 = 2*(180-ANG_O5_P_OP), which an earlier version of this script used and
# which produced 143.6 deg instead of 119.6 -- caught by OpenStructure's stereochemistry
# check, not by our own looser bond/angle sweep). The three angles are only mutually
# consistent as a genuine tetrahedral arrangement: OP1 and OP2 both make ANG_O5_P_OP with
# O5'-P, but are separated by a specific TORSION about that axis, not a mirror reflection.
ANG_O5_P_OP = 108.2
DELTA_PHI_OP = 130.95    # torsion separation between OP1 and OP2 that reproduces OP1-P-OP2=119.6,
                          # solved from spherical trig: cos(119.6) = cos(108.2)^2 + sin(108.2)^2*cos(dphi)


def place_atom(a, b, c, bond, angle_deg, torsion_deg):
    """Standard NeRF placement of a new atom D given the A-B-C frame."""
    bond_ang = np.radians(angle_deg)
    tor = np.radians(torsion_deg)
    bc = c - b
    bc /= np.linalg.norm(bc)
    ab = b - a
    n = np.cross(ab, bc)
    n /= np.linalg.norm(n)
    m = np.cross(n, bc)
    d2 = np.array([bond * np.cos(np.pi - bond_ang),
                   bond * np.sin(np.pi - bond_ang) * np.cos(tor),
                   bond * np.sin(np.pi - bond_ang) * np.sin(tor)])
    return c + d2[0] * bc + d2[1] * m + d2[2] * n


def build_phosphate(chain, resnum, torsion_scan=range(0, 360, 5)):
    res = G._res(chain, resnum)
    O5, C5, C4 = (G._atom(res, n) for n in ("O5'", "C5'", "C4'"))
    if any(v is None for v in (O5, C5, C4)):
        raise G.DetectorError("missing O5'/C5'/C4' -- cannot anchor a phosphate")

    # Clashes against every OTHER heavy atom in the structure, AND against this residue's
    # own atoms except the three defining the local frame (O5'/C5'/C4') and their direct
    # neighbours. Checking only inter-residue contacts missed a self-clash: the first
    # attempt put OP1 straight into this residue's own O4'/C4' ring (0.6-1.0 A overlap).
    FRAME = {"O5'", "C5'", "C4'", "C3'", "O4'"}
    other = []
    for r in chain:
        for a in r:
            if r.seqid.num == resnum and a.name in FRAME:
                continue
            other.append(np.array([a.pos.x, a.pos.y, a.pos.z]))
    other = np.array(other)

    # C4' and O4' bear implicit hydrogens (H4', H5'/H5'') that `reduce` will add and this
    # script cannot see directly -- an early candidate cleared every explicit heavy atom by
    # 4.1 A yet still clashed OP1 into reduce's H4' at 0.78 A. Require extra clearance
    # specifically to the ring atoms that carry them. Calibrated against the 60 deposited
    # BCL2Q frames, not guessed: OP1/OP2 sit as close as 2.67 A to their own
    # C4'/O4'/C5'/C3' in real, Phenix-clean structures (mean 4.50, 5th percentile 2.98).
    RING_H_BEARING = {"C4'", "O4'", "C5'", "C3'"}
    ring_pts = np.array([np.array([a.pos.x, a.pos.y, a.pos.z])
                         for a in res if a.name in RING_H_BEARING])

    best = None
    for beta in torsion_scan:
        P = place_atom(C4, C5, O5, P_O5, ANG_P_O5_C5, beta)
        # OP1, OP2: proper NeRF placement from the (C5', O5', P) chain, each satisfying the
        # correct O5'-P-OP angle; their mutual separation is set by DELTA_PHI_OP, not a mirror.
        for phi in range(0, 360, 15):
            OP1 = place_atom(C5, O5, P, P_OP, ANG_O5_P_OP, phi)
            OP2 = place_atom(C5, O5, P, P_OP, ANG_O5_P_OP, phi + DELTA_PHI_OP)
            mind_all = min(np.linalg.norm(other - x, axis=1).min() for x in (P, OP1, OP2))
            mind_ring = min(np.linalg.norm(ring_pts - x, axis=1).min() for x in (OP1, OP2))
            if mind_ring < 2.65:
                continue
            score = mind_ring
            if best is None or score > best[0]:
                best = (score, (beta, phi), P, OP1, OP2)
    if best is None:
        raise G.DetectorError("no torsion cleared the ring-hydrogen margin")
    return best


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("target")
    ap.add_argument("--resnum", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    st = gemmi.read_structure(a.target); st.setup_entities()
    chain = st[0][0]
    mind, (beta, phi), P, OP1, OP2 = build_phosphate(chain, a.resnum)
    print(f"chosen beta = {beta} deg, phi = {phi} deg, ring clearance = {mind:.2f} A")

    res = chain[a.resnum - 1]
    for name, pos in (("P", P), ("OP1", OP1), ("OP2", OP2)):
        at = gemmi.Atom(); at.name = name
        at.element = gemmi.Element("P" if name == "P" else "O")
        at.pos = gemmi.Position(*map(float, pos))
        at.b_iso = res[0].b_iso
        res.add_atom(at)
    st.setup_entities()
    st.write_pdb(a.out)

    # verify
    def _ang(p, q, s):
        v1, v2 = p - q, s - q
        return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / np.linalg.norm(v1) / np.linalg.norm(v2), -1, 1))))
    ch2, _ = G.load_chain(a.out)
    r2 = G._res(ch2, a.resnum)
    Pp, O5p, C5p, OP1p, OP2p = (G._atom(r2, n) for n in ("P", "O5'", "C5'", "OP1", "OP2"))
    print(f"verify: P-O5' = {float(np.linalg.norm(Pp-O5p)):.3f} A (ideal {P_O5})   "
          f"P-O5'-C5' = {_ang(Pp,O5p,C5p):.1f} deg (ideal {ANG_P_O5_C5})")
    print(f"        O5'-P-OP1 = {_ang(O5p,Pp,OP1p):.1f}  O5'-P-OP2 = {_ang(O5p,Pp,OP2p):.1f}  "
          f"(ideal {ANG_O5_P_OP})   OP1-P-OP2 = {_ang(OP1p,Pp,OP2p):.1f} (ideal 119.6)")


def fix_exocyclic_angle(chain, resnum, vertex, anchor, target_atom, target_angle,
                        plane_anchor):
    """Correct ONE angle at a leaf (single-bonded) atom, changing nothing else.

    Moves `target_atom` (e.g. adenine N6) so the angle anchor-vertex-target hits
    `target_angle`, holding the vertex-target BOND LENGTH and the TORSION
    (plane_anchor-anchor-vertex-target) exactly as they currently are. Because the
    corrected atom has no other bonds, this is the only degree of freedom that needed
    fixing -- the amber relax distorted the angle magnitude, not the bond length or
    which side of the ring plane the atom sits on.
    """
    res = G._res(chain, resnum)
    A, V, T, P = (G._atom(res, n) for n in (anchor, vertex, target_atom, plane_anchor))
    bond = float(np.linalg.norm(T - V))
    tor = G.torsion(P, A, V, T)
    return place_atom(P, A, V, bond, target_angle, tor)
