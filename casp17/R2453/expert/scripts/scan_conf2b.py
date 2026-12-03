#!/usr/bin/env python3
"""Scan every pooled prediction for the expert's conformation-2b fold.

2b hypothesis (from the parent construct GGGCCAUGGGAUGGG[A]GCUGGG, where A16 is bulged and
stacks syn on the outer tetrad; R2453 is the A16->G / G17->U lock mutant):

    register A core   G1-3 / G8-10 / G13-15 / G20-22, all three layers CLOSED
    G16 is SPARE      not a tetrad member
    G16 is SYN        chi in (-90, +90]
    G16 STACKS on the 3'-outer tetrad (G3.G10.G15.G22): base-centroid height above that
                      tetrad's plane in stacking range, small lateral offset -- i.e. sitting
                      ON the tetrad face, not out at the rim (lat ~4-5) or extruded (lat >8)

Also scans, in the same pass, for the PLAIN models the bundle needs: register A and register B,
all layers closed, zero syn anywhere in the core.

Usage: python scripts/scan_conf2b.py --out research/conf2b.json
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import gemmi

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "scripts"))
from g4_metrics import chi_and_pucker           # noqa: E402
from audit_bundle import REGISTERS, hb_layer, is_syn  # noqa: E402
from closure import closes                      # noqa: E402
from verify_v10 import planarity, base_atoms    # noqa: E402

SEQ = "GGGCCAUGGGAUGGGGUCUGGG"
RING = ["N9", "C8", "N7", "C5", "C6", "N1", "C2", "N3", "C4"]
# stacking geometry: 8Q4O's bulged A5 sits 3.27 A above the outer quartet with a 2.46 A lateral
# offset. Accept a window around that, not a point.
H_LO, H_HI, LAT_MAX = 2.9, 4.3, 5.0
PLANE_RMS_MAX, TILT_MAX = 0.33, 21.0


def g16_disp(ch, tets):
    outer = tets[-1]
    pts = np.array([[a.pos.x, a.pos.y, a.pos.z] for r in outer for a in ch[r - 1]
                    if a.name.strip() in RING])
    cen = pts.mean(0)
    n = np.linalg.svd(pts - cen)[2][2]
    g = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in ch[15]
                  if a.name.strip() in RING]).mean(0)
    d = g - cen
    return abs(float(np.dot(d, n))), float(np.linalg.norm(d - np.dot(d, n) * n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="research/conf2b.json")
    a = ap.parse_args()
    hits2b, plainA, plainB = [], [], []
    n = 0
    for f in sorted((PROJ / "pool").rglob("*_sample_*.cif")):
        n += 1
        try:
            st = gemmi.read_structure(str(f)); st.setup_entities(); ch = st[0][0]
            # R2454 is also 22 nt and differs from R2453 only at position 16 (A vs G) --
            # a length check lets it through, and an A16 that is syn and stacked looks exactly
            # like a 2b hit. Match the SEQUENCE.
            seq = "".join(gemmi.find_tabulated_residue(r.name).one_letter_code.upper()
                          for r in ch)
            if seq != SEQ:
                continue
            sc = sorted(((sum(hb_layer(ch, t) for t in ts), nm)
                         for nm, ts in REGISTERS.items()), reverse=True)
            hb, reg = sc[0]
            if reg not in ("A", "B"):
                continue
            tets = REGISTERS[reg]
            if not all(closes({r: base_atoms(ch[r - 1]) for r in t}) for t in tets):
                continue
            pl = [planarity(ch, t) for t in tets]
            if any(p[0] is None or p[0] > PLANE_RMS_MAX or p[1] > TILT_MAX for p in pl):
                continue
            core = [r for t in tets for r in t]
            P = {r.seqid.num: chi_and_pucker(r)[:2] for r in ch}
            syn = [r for r in core if is_syn(P[r][0])]
            rec = dict(f=str(f.relative_to(PROJ)), reg=reg, hb=hb,
                       rms=round(max(p[0] for p in pl), 3),
                       tilt=round(max(p[1] for p in pl), 1))
            if not syn:
                (plainA if reg == "A" else plainB).append(rec)
            if reg == "A" and syn == [] and is_syn(P[16][0]):
                h, lat = g16_disp(ch, tets)
                if H_LO <= h <= H_HI and lat <= LAT_MAX:
                    hits2b.append(dict(rec, chi16=round(P[16][0], 1),
                                       h=round(h, 2), lat=round(lat, 2)))
        except Exception:
            continue
    for k, v in (("2b", hits2b), ("plainA", plainA), ("plainB", plainB)):
        v.sort(key=lambda r: (r.get("lat", 0) if k == "2b" else 0, -r["hb"], r["tilt"]))
    print(f"scanned {n} predictions")
    print(f"  conformation-2b (regA, G16 spare + SYN + stacked): {len(hits2b)}")
    for r in hits2b[:12]:
        print(f"    chi16 {r['chi16']:>6}  h {r['h']:>4}  lat {r['lat']:>4}  hb {r['hb']}/24  "
              f"tilt {r['tilt']:>4}  {r['f']}")
    print(f"  plain register A (all-anti core, closed, planar): {len(plainA)}")
    print(f"  plain register B (all-anti core, closed, planar): {len(plainB)}")
    json.dump(dict(conf2b=hits2b, plainA=plainA[:80], plainB=plainB[:80]),
              open(PROJ / a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
