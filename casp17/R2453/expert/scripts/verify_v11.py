#!/usr/bin/env python3
"""Per-slot hypothesis verification for the v11 bundle (the conformation-2 focused bundle).

v11 follows the parent-construct story: R2453 is the A16->G / G17->U lock mutant of
GGGCCAUGGGAUGGG[A]GCUGGG, in which the core is a plain register-A quadruplex and the bulged
residue 16 is SYN and stacks on the 3'-outer tetrad (the 8Q4O arrangement).

  slot1  plain register A, G16 at the rim            the wild-type-like fold (conformation 1)
  slot2  plain register A, G16 capping, ANTI         2b topology without the syn
  slot3  plain register B                            the other plain register
  slot4  register A, G16 SYN and stacked             conformation 2b itself
  slot5  register C15, G16 syn INSIDE a tetrad       the in-core reading of conformation 2

Universal checks and measurement conventions are inherited from verify_v10.

Usage: python scripts/verify_v11.py --bundle R2453_bundle_v11
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "scripts"))
import gemmi                                          # noqa: E402
from verify_v11_common import measure_ext             # noqa: E402

# stacking window, from 8Q4O's bulged A5: 3.27 A above the outer quartet, 2.46 A lateral
H_LO, H_HI, LAT_MAX = 2.9, 4.3, 5.0


def checks(name, m):
    out = [("sequence == R2453 target", m["seq_ok"], m["seq"]),
           ("all 3 tetrad layers CLOSED (4-cycle)", m["n_closed"] == 3,
            f"{m['n_closed']}/3  " + " ".join(
                f"{l['tet']}:{'closed' if l['closed'] else 'OPEN'}({l['hb']}/8)" for l in m["layers"])),
           ("tetrad planarity within reference envelope",
            all(l["plane"][0] is not None and l["plane"][0] <= 0.33 and l["plane"][1] <= 21.0
                for l in m["layers"]),
            " ".join(f"{l['tet']}:rms{l['plane'][0]}/tilt{l['plane'][1]}" for l in m["layers"])),
           ("no backbone breaks", m["breaks"] == 0, str(m["breaks"])),
           ("no degenerate (nu_max<20) ribose in the core", not m["low_amp"],
            f"min nu_max {m['amp_min']} deg"),
           ("5'-phosphate present (P/OP1/OP2 on residue 1)", m["has_5p"], str(m["res1"][:3])),
           ("B-factors carry real pLDDT (not uniform)", not m["b_uniform"], str(m["b_range"])),
           ("clashscore <= 5", isinstance(m["clashscore"], float) and m["clashscore"] <= 5.0,
            str(m["clashscore"]))]
    stacked = (m["g16_h"] is not None and H_LO <= m["g16_h"] <= H_HI and m["g16_lat"] <= LAT_MAX)
    g16txt = ("IN CORE" if m["g16_core"] else f"h {m['g16_h']} lat {m['g16_lat']}")

    if name.startswith("slot1"):
        out += [("register A", m["reg"] == "A", f"{m['reg']} {m['hb']}/24 vs {m['runner']} {m['runner_hb']}/24"),
                ("plain: ZERO syn guanines in the core", not m["syn"], str(m["syn"] or "none")),
                ("G16 is the spare residue", m["spare"] == [16], str(m["spare"]))]
    elif name.startswith("slot2"):
        out += [("register A", m["reg"] == "A", f"{m['reg']} {m['hb']}/24 vs {m['runner']} {m['runner_hb']}/24"),
                ("plain: ZERO syn guanines in the core", not m["syn"], str(m["syn"] or "none")),
                ("G16 spare and CAPPING the outer tetrad", m["spare"] == [16] and stacked, g16txt),
                ("G16 is ANTI (this slot is the no-syn variant)",
                 m["chi16"] is not None and not (-90 < m["chi16"] <= 90), f"chi16 {m['chi16']}")]
    elif name.startswith("slot3"):
        out += [("register B (G13 bulged)", m["reg"] == "B", f"{m['reg']} {m['hb']}/24 vs {m['runner']} {m['runner_hb']}/24"),
                ("G13 is the spare residue", m["spare"] == [13], str(m["spare"])),
                ("plain: ZERO syn guanines in the core", not m["syn"], str(m["syn"] or "none"))]
    elif name.startswith("slot4"):
        out += [("register A core", m["reg"] == "A", f"{m['reg']} {m['hb']}/24 vs {m['runner']} {m['runner_hb']}/24"),
                ("G16 is the spare (bulged) residue", m["spare"] == [16], str(m["spare"])),
                ("G16 is SYN, in the canonical range +20..+90",
                 m["chi16"] is not None and 20 <= m["chi16"] <= 90, f"chi16 {m['chi16']}"),
                ("G16 STACKS on the 3'-outer tetrad", stacked, g16txt),
                ("no OTHER syn guanine (the core stays all-anti)", not m["syn"],
                 str(m["syn"] or "none"))]
    elif name.startswith("slot5"):
        out += [("register C15 (G15 bulged)", m["reg"] == "C15", f"{m['reg']} {m['hb']}/24 vs {m['runner']} {m['runner_hb']}/24"),
                ("G15 is the spare residue", m["spare"] == [15], str(m["spare"])),
                ("exactly one syn guanine, and it is G16 -- INSIDE a tetrad",
                 list(m["syn"]) == ["G16"], str(m["syn"]))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--files", nargs="*")
    a = ap.parse_args()
    files = ([Path(x) for x in a.files] if a.files
             else sorted((PROJ / a.bundle).glob("slot*.pdb")))
    allm, nfail = {}, 0
    for f in files:
        m = measure_ext(f)
        allm[f.stem] = m
        print(f"\n=== {f.stem}")
        print(f"  register {m['reg']} {m['hb']}/24 (runner-up {m['runner']} {m['runner_hb']}/24)"
              f"  spare {m['spare']}")
        print(f"  G16: {'in core' if m['g16_core'] else f'''spare, h {m['g16_h']} lat {m['g16_lat']}'''}"
              f"   chi16 {m['chi16']}")
        print(f"  syn core {m['syn'] or 'none'}   strict C2'-endo {m['strict']}")
        for l in m["layers"]:
            print(f"  layer {l['tet']:<12} {'CLOSED' if l['closed'] else 'OPEN  '} hb {l['hb']}/8  "
                  f"planeRMS {l['plane'][0]} tilt {l['plane'][1]}")
        for lab, ok, det in checks(f.stem, m):
            if not ok:
                nfail += 1
            print(f"    [{'PASS' if ok else 'FAIL'}] {lab:<52} {det}")
    print("\n" + "=" * 84)
    print("ALL SLOTS PASS EVERY CRITERION" if nfail == 0
          else f"{nfail} FAILED CRITERION(S) -- do not ship until resolved")
    if not a.files:
        json.dump(allm, open(PROJ / a.bundle / "verify_v11.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
