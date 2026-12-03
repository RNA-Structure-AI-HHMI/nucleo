#!/usr/bin/env python3
"""Two extra template maps that probe the ONE genuinely uncertain feature of R2452: the P1.1 register.

WHY. The shipped bundle's ranks 1-4 are a single tertiary hypothesis (0.92-1.44 A core C1' RMSD),
and the only feature separating it from every other predictor's answer is the second pseudoknot
P1.1 = [19-20]:[34-35]. That register comes from the published family descriptor; it has ZERO
compensating substitutions across the 12 homologs, so covariation cannot corroborate it, and 0 of 33
external models build it. Rank 5 hedges it only with a template-free model drawn from a diffuse
distribution (median self-TM 0.444) -- a lottery ticket, not a competing hypothesis.

p11_register_uniqueness.py enumerates every 2-bp antiparallel stack that (a) uses only residues left
free by the rest of the secondary structure and (b) is pseudoknotted with respect to P1. Exactly two
exist, and adding GU wobble adds none:

    published    U19-A35, C20-G34      (3' strand immediately 3' of P1b, as in genomic HDV)
    ALTERNATIVE  U19-A41, C20-G40      (3' strand 6 nt further along, in the P4-replacing segment)

So the register IS testable, and this builds the templates to test it with:

  ALT  -- the same HDV scaffold with P1.1b MOVED to 40-41. The catalytic C42 -> C63 and both A-minor
          residues 44/45 -> 65/66 are PRESERVED, so this changes the register and nothing else; the
          six residues 34-39 become the unconstrained bulge (CORE leaves 36-40 unconstrained).
  ABL  -- the same HDV scaffold with BOTH P1.1 strands (19-20 and 34-35) removed, pinning everything
          else. The model then chooses whether to form P1.1 at all. This separates "P1.1 is imposed
          by the template" from "P1.1 is demanded by the rest of the structure" -- a question the
          52%-of-template-arm formation rate cannot answer, and it yields a COHERENT P1.1-free model
          for the hedge slot if the answer is the former.

Usage: build_alt_register_template.py   (writes templates/multi_{alt,abl}.templates.csv)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_inputs import MAP_CORE, PROJ, write_template_csv  # noqa: E402

FAMILY = ("1DRZ", "1CX0", "1VC7", "4PRF")

# --- ALT: P1.1b moved from 34-35 to 40-41 -------------------------------------
# HDV 38/39 is the P1.1b pair; give those coordinates to 40/41 instead of 34/35. J4/2 then starts one
# residue later (42->63), which is exactly where the catalytic cytosine already maps -- so the active
# site and both A-minors are untouched and only the register moves.
MAP_ALT = dict(MAP_CORE)
for r in (34, 35):
    MAP_ALT.pop(r, None)
MAP_ALT.pop(41, None)                     # was HDV 62 (J4/2 start)
MAP_ALT[40], MAP_ALT[41] = 38, 39         # P1.1b at the alternative register

# --- ABL: no P1.1 correspondence at all, everything else pinned ---------------
MAP_ABL = dict(MAP_CORE)
for r in (19, 20, 34, 35):
    MAP_ABL.pop(r, None)


def main():
    tpl = os.path.join(PROJ, "templates")
    cifs = [os.path.join(tpl, "cif", f"{p}.cif") for p in FAMILY]
    missing = [c for c in cifs if not os.path.exists(c)]
    assert not missing, f"missing template CIFs: {missing}"

    for name, mapping in (("alt", MAP_ALT), ("abl", MAP_ABL)):
        write_template_csv(os.path.join(tpl, f"multi_{name}.templates.csv"), cifs, mapping)
        free = [i for i in range(1, 52) if i not in mapping]
        print(f"    multi_{name}: unconstrained residues {free}")

    # loud check that ALT really is a different hypothesis and not a relabelling
    assert MAP_ALT.get(40) == 38 and MAP_ALT.get(41) == 39, "ALT did not move P1.1b"
    assert 34 not in MAP_ALT and 35 not in MAP_ALT, "ALT still pins the published P1.1b"
    assert MAP_ALT.get(42) == 63, "ALT moved the catalytic cytosine -- it must not"
    assert MAP_ALT.get(44) == 65 and MAP_ALT.get(45) == 66, "ALT moved an A-minor residue"
    assert all(r not in MAP_ABL for r in (19, 20, 34, 35)), "ABL still pins P1.1"
    assert MAP_ABL.get(42) == 63, "ABL moved the catalytic cytosine"
    print("\n  checks passed: ALT moves only the register; both keep C42 and the A-minors pinned.")


if __name__ == "__main__":
    main()
