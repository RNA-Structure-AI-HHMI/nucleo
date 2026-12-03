"""Reconstruct the RNA 5'-terminal phosphate (P/OP1/OP2 of res 1) consistent with a RELAXED sugar.

REPO-LEVEL CANONICAL UTILITY for restoring the 5'-phosphate after OpenMM relax on a CASP submission
(or any relaxed RNA). Import `rebuild_phosphate` from your bundle builder. Worked example (built +
validated end-to-end: OST stereochem 0/0/0 at the phosphate, Phenix clashscore < 1.5, changes ONLY
the 3 phosphate atoms): `projects/CAMPAIGN/` (`scripts/build_casp_m1435.py` caller;
`docs/CASP/11_submission_format.md` / the casp-submission-from-scratch skill Step 7c reference it).

Problem: OpenMM strips the 5'-phosphate and MOVES the sugar (O5'/C5'/C4'). Copying the raw
pre-relax P/OP1/OP2 onto the relaxed structure breaks the P-O5' bond and C5'-O5'-P angle
(OST stereochem flags a bad bond z~-15..+16 and a bad angle; can clash a docked protein sidechain --
both verified on M1435). A global/rigid align-then-transplant is better but still leaves ~10 deg of
residual angle error because relax deforms the sugar, so no rigid transform maps raw->relaxed exactly.

Fix: the RAW pick's phosphate is internally clean (model-predicted, valid geometry). Take its
INTERNAL coordinates (bond/angle/dihedral off the raw C4'-C5'-O5' frame) and rebuild the phosphate
on the RELAXED C4'-C5'-O5' frame via NeRF. This reproduces the model's own phosphate exactly, now
consistent with the relaxed O5'. Then rotate the rigid {P,OP1,OP2} about the O5'->C5' axis (a free
beta-torsion rotation that preserves every bond and angle) to the least-clashing rotamer.

Requires numpy. Run directly for the round-trip self-test: python scripts/rebuild_5p_phosphate.py <relaxed_or_raw.pdb>
"""
import numpy as np


def _norm(v):
    return v / np.linalg.norm(v)


def _bond(a, b):
    return float(np.linalg.norm(np.array(a) - np.array(b)))


def _angle(a, b, c):
    v1 = _norm(np.array(a) - np.array(b)); v2 = _norm(np.array(c) - np.array(b))
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2), -1, 1))))


def _dihedral(a, b, c, d):
    a, b, c, d = map(np.array, (a, b, c, d))
    b1, b2, b3 = b - a, c - b, d - c
    n1 = np.cross(b1, b2); n2 = np.cross(b2, b3)
    m = np.cross(n1, _norm(b2))
    x = np.dot(n1, n2); y = np.dot(m, n2)
    return float(np.degrees(np.arctan2(y, x)))


def _nerf(a, b, c, bond, angle, dih):
    """Place atom D bonded to c, angle D-c-b, dihedral D-c-b-a (NeRF)."""
    a, b, c = map(np.array, (a, b, c))
    ang = np.radians(angle); di = np.radians(-dih)   # frame handedness flips dihedral sign
    bc = _norm(c - b)
    n = _norm(np.cross(b - a, bc))
    m = np.cross(n, bc)
    d_local = np.array([-bond * np.cos(ang),
                        bond * np.sin(ang) * np.cos(di),
                        bond * np.sin(ang) * np.sin(di)])
    return c + np.column_stack((bc, m, n)).dot(d_local)


def _rotate_about_axis(pts, origin, axis, deg):
    """Rotate points about the axis through origin (Rodrigues)."""
    k = _norm(np.array(axis)); th = np.radians(deg)
    out = []
    for p in pts:
        v = np.array(p) - np.array(origin)
        vr = (v * np.cos(th) + np.cross(k, v) * np.sin(th) + k * np.dot(k, v) * (1 - np.cos(th)))
        out.append(np.array(origin) + vr)
    return out


def rebuild_phosphate(raw_frame, raw_phos, relaxed_frame, other_heavy,
                      clash_thresh=2.5, sweep_step=5):
    """raw_frame/relaxed_frame: {"O5'","C5'","C4'": xyz}. raw_phos: {"P","OP1","OP2": xyz}.
    other_heavy: list of xyz of every other heavy atom in the relaxed model (for declash).
    Returns {"P","OP1","OP2": xyz} placed on the relaxed frame, declashed. Preserves the raw
    phosphate's internal geometry exactly (bonds/angles), only the rotamer of torsion beta may change."""
    rC4, rC5, rO5 = raw_frame["C4'"], raw_frame["C5'"], raw_frame["O5'"]
    P, OP1, OP2 = raw_phos["P"], raw_phos["OP1"], raw_phos["OP2"]
    # raw internal coords
    ic = {
        "P":   (_bond(P, rO5),  _angle(P, rO5, rC5),  _dihedral(P, rO5, rC5, rC4)),
        "OP1": (_bond(OP1, P),  _angle(OP1, P, rO5),  _dihedral(OP1, P, rO5, rC5)),
        "OP2": (_bond(OP2, P),  _angle(OP2, P, rO5),  _dihedral(OP2, P, rO5, rC5)),
    }
    xC4, xC5, xO5 = relaxed_frame["C4'"], relaxed_frame["C5'"], relaxed_frame["O5'"]
    Pn = _nerf(xC4, xC5, xO5, *ic["P"])
    OP1n = _nerf(xC5, xO5, Pn, *ic["OP1"])
    OP2n = _nerf(xC5, xO5, Pn, *ic["OP2"])
    grp = [Pn, OP1n, OP2n]
    # declash: keep raw beta if already clash-free, else sweep the O5'->C5' axis for max min-dist
    oh = np.array(other_heavy) if len(other_heavy) else np.zeros((0, 3))
    axis = np.array(xC5) - np.array(xO5)
    # 🚨 Drop any reference atom lying ON the rotation axis. Its distance to P/OP1/OP2 is invariant
    # under the sweep, so if it is the closest contact (O5' is, at the 1.60 A P-O5' bond) min_dist is
    # constant and `md > best[0]` never fires — the sweep silently becomes a no-op. That shipped a
    # 1.925 A OP1/C8 overlap into an earlier CASP17 submission.
    if len(oh):
        u = axis / np.linalg.norm(axis)
        oh = oh[np.linalg.norm(np.cross(oh - np.array(xO5), u), axis=1) > 0.1]

    def min_dist(pts):
        if not len(oh):
            return 99.0
        return float(min(np.linalg.norm(oh - np.array(p), axis=1).min() for p in pts))

    if min_dist(grp) < clash_thresh:
        best = (min_dist(grp), grp)
        for deg in range(sweep_step, 360, sweep_step):
            rot = _rotate_about_axis(grp, xO5, axis, deg)
            md = min_dist(rot)
            if md > best[0]:
                best = (md, rot)
        grp = best[1]
    return {"P": tuple(grp[0]), "OP1": tuple(grp[1]), "OP2": tuple(grp[2])}


if __name__ == "__main__":
    # round-trip self-test: rebuild raw phosphate on its OWN frame -> must reproduce raw coords
    import sys
    pdb = sys.argv[1] if len(sys.argv) > 1 else "picks_v2/base/rank_01.pdb"
    frames = {}; phos = {}
    for l in open(pdb):
        if l.startswith("ATOM"):
            ch = l[21]; rn = int(l[22:26]); an = l[12:16].strip()
            xyz = (float(l[30:38]), float(l[38:46]), float(l[46:54]))
            if ch in ("B", "C") and rn == 1:
                if an in ("O5'", "C5'", "C4'"):
                    frames.setdefault(ch, {})[an] = xyz
                if an in ("P", "OP1", "OP2"):
                    phos.setdefault(ch, {})[an] = xyz
    for ch in ("B", "C"):
        rebuilt = rebuild_phosphate(frames[ch], phos[ch], frames[ch], [])  # same frame, no clash
        for an in ("P", "OP1", "OP2"):
            err = np.linalg.norm(np.array(rebuilt[an]) - np.array(phos[ch][an]))
            print(f"chain {ch} {an}: round-trip err {err:.4f} A")
