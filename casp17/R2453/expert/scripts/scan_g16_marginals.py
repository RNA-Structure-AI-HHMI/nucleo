#!/usr/bin/env python3
"""Record G16's disposition on every register-A prediction, so the 2b requirement can be
sliced afterwards instead of re-scanning.

Emits, per model with a closed planar register-A core and G16 spare:
    chi16, height above the 3'-outer tetrad plane, lateral offset, and whether any OTHER core
    guanine is syn.
Answers "is it the syn that is missing, the stacking, or only their combination?"
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import gemmi

SEQ = "GGGCCAUGGGAUGGGGUCUGGG"
PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "scripts"))
from g4_metrics import chi_and_pucker             # noqa: E402
from audit_bundle import REGISTERS, hb_layer, is_syn   # noqa: E402
from closure import closes                        # noqa: E402
from verify_v10 import planarity, base_atoms      # noqa: E402
from scan_conf2b import g16_disp                  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="research/g16_marginals.json")
    a = ap.parse_args()
    rows = []
    for f in sorted((PROJ / "pool").rglob("*_sample_*.cif")):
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
            if reg != "A":
                continue
            tets = REGISTERS[reg]
            if not all(closes({r: base_atoms(ch[r - 1]) for r in t}) for t in tets):
                continue
            pl = [planarity(ch, t) for t in tets]
            if any(p[0] is None or p[0] > 0.33 or p[1] > 21.0 for p in pl):
                continue
            P = {r.seqid.num: chi_and_pucker(r)[:2] for r in ch}
            core = [r for t in tets for r in t]
            h, lat = g16_disp(ch, tets)
            rows.append(dict(f=str(f.relative_to(PROJ)), hb=hb,
                             chi16=round(P[16][0], 1) if P[16][0] is not None else None,
                             h=round(h, 2), lat=round(lat, 2),
                             other_syn=[r for r in core if is_syn(P[r][0])],
                             tilt=round(max(p[1] for p in pl), 1),
                             rms=round(max(p[0] for p in pl), 3)))
        except Exception:
            continue
    json.dump(rows, open(PROJ / a.out, "w"))
    syn = [r for r in rows if r["chi16"] is not None and -90 < r["chi16"] <= 90]
    stk = [r for r in rows if 2.9 <= r["h"] <= 4.3 and r["lat"] <= 5.0]
    print(f"register-A closed+planar models with G16 spare: {len(rows)}")
    print(f"  G16 syn (any stacking):        {len(syn)}")
    print(f"  G16 stacked (any chi):         {len(stk)}")
    print(f"  BOTH:                          {len([r for r in stk if r in syn])}")
    if syn:
        print("  syn examples (chi16, h, lat):")
        for r in sorted(syn, key=lambda r: r["lat"])[:10]:
            print(f"    chi {r['chi16']:>6} h {r['h']:>5} lat {r['lat']:>5}  {r['f']}")


if __name__ == "__main__":
    main()
