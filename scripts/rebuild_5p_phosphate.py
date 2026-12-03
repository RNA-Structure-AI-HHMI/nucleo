# SPDX-FileCopyrightText: Copyright (c) 2026 Stanford University and Howard Hughes Medical Institute. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Reconstruct the RNA 5'-terminal phosphate (P/OP1/OP2 of res 1) consistent with a RELAXED sugar.

Restores the 5'-phosphate after OpenMM relax on any relaxed RNA (a submission bundle included). Import
`rebuild_phosphate` from your bundle builder; `scripts/relax_qc/holo_relax.py` calls it. Only the 3 phosphate atoms
change; check the result with OST stereochemistry and Phenix clashscore (scripts/relax_qc/bundle_qc.py).

Problem: OpenMM strips the 5'-phosphate and MOVES the sugar (O5'/C5'/C4'). Copying the raw pre-relax P/OP1/OP2
onto the relaxed structure breaks the P-O5' bond and C5'-O5'-P angle (and can clash a docked protein side chain).
A rigid align-then-transplant still leaves angle error, because relax deforms the sugar and no rigid transform maps
raw->relaxed exactly.

Method: take the raw phosphate's INTERNAL coordinates (bond/angle/dihedral off the raw C4'-C5'-O5' frame; the raw
phosphate must have clean geometry) and rebuild it on the RELAXED C4'-C5'-O5' frame via NeRF. This reproduces the
raw phosphate's internal geometry, now consistent with the relaxed O5'. Then rotate the rigid {P,OP1,OP2} about the
O5'->C5' axis (a beta-torsion rotation that preserves every bond and angle) to the best-scoring rotamer.

Requires numpy. Run directly for the round-trip self-test: python scripts/rebuild_5p_phosphate.py <relaxed_or_raw.pdb>
"""

import numpy as np


def _norm(v):
    return v / np.linalg.norm(v)


def _bond(a, b):
    return float(np.linalg.norm(np.array(a) - np.array(b)))


def _angle(a, b, c):
    v1 = _norm(np.array(a) - np.array(b))
    v2 = _norm(np.array(c) - np.array(b))
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2), -1, 1))))


def _dihedral(a, b, c, d):
    a, b, c, d = map(np.array, (a, b, c, d))
    b1, b2, b3 = b - a, c - b, d - c
    n1 = np.cross(b1, b2)
    n2 = np.cross(b2, b3)
    m = np.cross(n1, _norm(b2))
    x = np.dot(n1, n2)
    y = np.dot(m, n2)
    return float(np.degrees(np.arctan2(y, x)))


def _nerf(a, b, c, bond, angle, dih):
    """Place atom D bonded to c, angle D-c-b, dihedral D-c-b-a (NeRF)."""
    a, b, c = map(np.array, (a, b, c))
    ang = np.radians(angle)
    di = np.radians(-dih)  # frame handedness flips dihedral sign
    bc = _norm(c - b)
    n = _norm(np.cross(b - a, bc))
    m = np.cross(n, bc)
    d_local = np.array([-bond * np.cos(ang), bond * np.sin(ang) * np.cos(di), bond * np.sin(ang) * np.sin(di)])
    return c + np.column_stack((bc, m, n)).dot(d_local)


def _rotate_about_axis(pts, origin, axis, deg):
    """Rotate points about the axis through origin (Rodrigues)."""
    k = _norm(np.array(axis))
    th = np.radians(deg)
    out = []
    for p in pts:
        v = np.array(p) - np.array(origin)
        vr = v * np.cos(th) + np.cross(k, v) * np.sin(th) + k * np.dot(k, v) * (1 - np.cos(th))
        out.append(np.array(origin) + vr)
    return out


VDW = {"P": 1.80, "O": 1.52, "N": 1.55, "C": 1.70, "S": 1.80, "H": 1.20}
PHOS_ELEM = ("P", "O", "O")  # elements of P, OP1, OP2


def rebuild_phosphate(
    raw_frame, raw_phos, relaxed_frame, other_heavy, clash_thresh=2.5, sweep_step=5, other_elements=None
):
    """raw_frame/relaxed_frame: {"O5'","C5'","C4'": xyz}. raw_phos: {"P","OP1","OP2": xyz}.
    other_heavy: list of xyz of every other heavy atom in the relaxed model (for declash).
    other_elements: OPTIONAL list of element symbols parallel to other_heavy. Supply it (see below).
    Returns {"P","OP1","OP2": xyz} placed on the relaxed frame, declashed. Preserves the raw
    phosphate's internal geometry exactly (bonds/angles), only torsion beta (P-O5'-C5'-C4') may change.

    Two no-op traps the sweep avoids:
      (1) an on-axis reference atom makes min_dist invariant under the sweep (dropped below);
      (2) a bare, element-agnostic distance threshold misses phosphorus overlaps: P (vdW 1.80) at 2.67 A
          from N (1.55) is a 0.68 A OVERLAP, yet 2.67 > 2.5.
    So the sweep ALWAYS runs and scores each rotamer by element-aware vdW CLEARANCE (d - r_i - r_j) when
    other_elements is given, else by bare distance. It keeps the un-swept rotamer (0 degrees) unless a
    candidate scores higher, so the result never scores worse than it. clash_thresh is ignored (kept for
    callers that pass it)."""
    rC4, rC5, rO5 = raw_frame["C4'"], raw_frame["C5'"], raw_frame["O5'"]
    P, OP1, OP2 = raw_phos["P"], raw_phos["OP1"], raw_phos["OP2"]
    # raw internal coords
    ic = {
        "P": (_bond(P, rO5), _angle(P, rO5, rC5), _dihedral(P, rO5, rC5, rC4)),
        "OP1": (_bond(OP1, P), _angle(OP1, P, rO5), _dihedral(OP1, P, rO5, rC5)),
        "OP2": (_bond(OP2, P), _angle(OP2, P, rO5), _dihedral(OP2, P, rO5, rC5)),
    }
    xC4, xC5, xO5 = relaxed_frame["C4'"], relaxed_frame["C5'"], relaxed_frame["O5'"]
    Pn = _nerf(xC4, xC5, xO5, *ic["P"])
    OP1n = _nerf(xC5, xO5, Pn, *ic["OP1"])
    OP2n = _nerf(xC5, xO5, Pn, *ic["OP2"])
    grp = [Pn, OP1n, OP2n]
    # declash: sweep the O5'->C5' axis for the rotamer with the best clearance score
    oh = np.array(other_heavy) if len(other_heavy) else np.zeros((0, 3))
    axis = np.array(xC5) - np.array(xO5)
    # Drop any reference atom lying ON the rotation axis. Its distance to P/OP1/OP2 is invariant
    # under the sweep, so if it is the closest contact (O5' is, at the 1.60 A P-O5' bond) the score is
    # constant and no rotamer beats the start: the sweep becomes a no-op.
    if len(oh):
        u = axis / np.linalg.norm(axis)
        oh = oh[np.linalg.norm(np.cross(oh - np.array(xO5), u), axis=1) > 0.1]

    # keep the element list in step with the on-axis filtering above
    if other_elements is not None and len(other_heavy):
        oe = np.array([VDW.get(str(e).strip().upper()[:1], 1.70) for e in other_elements])
        u = axis / np.linalg.norm(axis)
        keep = np.linalg.norm(np.cross(np.array(other_heavy) - np.array(xO5), u), axis=1) > 0.1
        oe = oe[keep]
    else:
        oe = None

    def clearance(pts):
        """Worst vdW clearance (d - r_i - r_j) over the group; falls back to bare distance when no
        element info is supplied. LARGER is better; negative means an overlap."""
        if not len(oh):
            return 99.0
        worst = 1e9
        for p, el in zip(pts, PHOS_ELEM):
            d = np.linalg.norm(oh - np.array(p), axis=1)
            c = d - (VDW[el] + oe) if oe is not None else d
            worst = min(worst, float(c.min()))
        return worst

    # ALWAYS sweep: 0 degrees is the start, so the result never scores worse than the un-swept rotamer.
    best = (clearance(grp), grp)
    for deg in range(sweep_step, 360, sweep_step):
        rot = _rotate_about_axis(grp, xO5, axis, deg)
        c = clearance(rot)
        if c > best[0]:
            best = (c, rot)
    grp = best[1]
    return {"P": tuple(grp[0]), "OP1": tuple(grp[1]), "OP2": tuple(grp[2])}


if __name__ == "__main__":
    # round-trip self-test: rebuild raw phosphate on its OWN frame -> must reproduce raw coords
    import sys

    if len(sys.argv) != 2:
        sys.exit("usage: python scripts/rebuild_5p_phosphate.py <relaxed_or_raw.pdb>")
    pdb = sys.argv[1]
    frames = {}
    phos = {}
    for l in open(pdb):
        if l.startswith("ATOM"):
            ch = l[21]
            rn = int(l[22:26])
            an = l[12:16].strip()
            xyz = (float(l[30:38]), float(l[38:46]), float(l[46:54]))
            if rn == 1:
                if an in ("O5'", "C5'", "C4'"):
                    frames.setdefault(ch, {})[an] = xyz
                if an in ("P", "OP1", "OP2"):
                    phos.setdefault(ch, {})[an] = xyz
    chains = [ch for ch in frames if len(frames[ch]) == 3 and len(phos.get(ch, {})) == 3]
    if not chains:
        sys.exit(f"{pdb}: no chain whose residue 1 has O5'/C5'/C4'/P/OP1/OP2")
    for ch in chains:
        rebuilt = rebuild_phosphate(frames[ch], phos[ch], frames[ch], [])  # same frame, no clash
        for an in ("P", "OP1", "OP2"):
            err = np.linalg.norm(np.array(rebuilt[an]) - np.array(phos[ch][an]))
            print(f"chain {ch} {an}: round-trip err {err:.4f} A")
