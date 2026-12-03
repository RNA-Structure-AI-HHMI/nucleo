#!/usr/bin/env python3
"""Construct the conformation-2b model: register A + G16 a SYN bulge stacked on the outer tetrad.

WHY CONSTRUCT IT. Across all 8880 pooled predictions, 567 put G16 syn and 555 stack G16 on the
3'-outer tetrad -- and ZERO do both (scripts/scan_g16_marginals.py). Every stacked model sits at
chi ~ -118 (anti); the syn ones sit at the -90 boundary and float 4-7 A off the tetrad face.
Sampling will not produce 2b, so it is built.

HOW. Rigid 180 deg rotation of G16's base about its own C1'-N9 glycosidic axis. That axis lies
IN the base plane, so a 180 deg turn:
  - adds exactly 180 deg to chi  (chi is the O4'-C1'-N9-C4 torsion about that same bond),
    taking -118 -> +62, canonical syn, not the -90 boundary the sampler keeps landing on;
  - leaves the base plane parallel to the tetrad it was stacking on, so the stacking survives;
  - moves NO other atom -- the tetrad core, the sugar and the backbone are untouched.
It is the R2390 glycosidic-rotation trick: rotate the base about N, never move the residue.

This installs the syn by construction, not by sampling. It is therefore checked afterwards,
hard: chi, stacking height and lateral offset, that all three tetrads still close, and that the
core has not moved.

Usage: python scripts/build_conf2b.py --src <cif> --out itt/conf2b/conf2b_raw.pdb
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
import gemmi

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "scripts"))
from g4_metrics import chi_and_pucker            # noqa: E402
from audit_bundle import REGISTERS, hb_layer     # noqa: E402
from closure import closes                       # noqa: E402
from verify_v10 import planarity, base_atoms     # noqa: E402
from scan_conf2b import g16_disp                 # noqa: E402

BASE_G = ["N9", "C8", "N7", "C5", "C6", "O6", "N1", "C2", "N2", "N3", "C4"]


def rot_about(axis, ang):
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def core_rmsd(a, b):
    ca = np.array([[at.pos.x, at.pos.y, at.pos.z] for r in a for at in r])
    cb = np.array([[at.pos.x, at.pos.y, at.pos.z] for r in b for at in r])
    return float(np.sqrt(((ca - cb) ** 2).sum(1).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    st = gemmi.read_structure(a.src); st.setup_entities(); ch = st[0][0]
    before = gemmi.read_structure(a.src); before.setup_entities()
    tets = REGISTERS["A"]
    g16 = ch[15]
    d = {at.name.strip(): at for at in g16}
    c1 = np.array([d["C1'"].pos.x, d["C1'"].pos.y, d["C1'"].pos.z])
    n9 = np.array([d["N9"].pos.x, d["N9"].pos.y, d["N9"].pos.z])

    chi0, _ = chi_and_pucker(g16)[:2]
    h0, lat0 = g16_disp(ch, tets)
    R = rot_about(n9 - c1, np.pi)
    for n in BASE_G:
        if n == "N9":
            continue                      # on the axis, does not move
        p = np.array([d[n].pos.x, d[n].pos.y, d[n].pos.z])
        d[n].pos = gemmi.Position(*((p - n9) @ R.T + n9))
    chi1, _ = chi_and_pucker(g16)[:2]
    h1, lat1 = g16_disp(ch, tets)

    lay = [(closes({r: base_atoms(ch[r - 1]) for r in t}), hb_layer(ch, t), planarity(ch, t))
           for t in tets]
    core = [r for t in tets for r in t]
    moved = core_rmsd([before[0][0][r - 1] for r in core], [ch[r - 1] for r in core])

    print(f"G16 chi   {chi0:+.1f} -> {chi1:+.1f}   ({'syn' if -90 < chi1 <= 90 else 'ANTI -- FAILED'})")
    print(f"G16 stack height {h0:.2f} -> {h1:.2f} A   lateral {lat0:.2f} -> {lat1:.2f} A")
    print(f"core atoms moved by {moved:.4f} A (must be 0)")
    for (cl, hb, pl), t in zip(lay, tets):
        print(f"  tetrad {'+'.join(map(str, t)):<12} {'CLOSED' if cl else 'OPEN'} {hb}/8  "
              f"rms {pl[0]} tilt {pl[1]}")
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    st.write_pdb(str(out))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
