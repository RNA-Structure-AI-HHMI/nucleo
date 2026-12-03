#!/usr/bin/env python3
"""OpenStructure stereochemistry check -- the CASP-relevant one Phenix does not do.

CASP scores with OST lDDT and stereochemical checks ON. Atoms in a bad bond, angle or clash are
REMOVED from scoring, so a stereochemistry problem costs lDDT silently rather than failing
loudly. Phenix clashscore covers clashes only and never bond or angle geometry.

There is no ground truth for a live target, so this is a model-only check (no compare-structures).

SELF-TEST FIRST. An all-zero report is exactly what a silently-inert checker produces, so this
script will not report a clean result until it has proved, on a deliberately corrupted copy of
the first input, that it detects bond, angle AND clash violations. It exits non-zero if the
self-test does not fire. (Getting this wrong is easy: `GetDefaultStereoData()` is NESTED --
{'bond_data', 'angle_data', 'COPYING'} -- not keyed by residue at the top level, so a naive
`'G' in data` probe reads False and looks like missing RNA parameters when the parameters are
in fact present: G carries 38 bonds and 66 angles, including the 5'-phosphate.)

Runs in the dedicated `nucleo_ost` env: OpenStructure is on bioconda with only py310/py312 builds and
env `nucleo` is pinned to python 3.11, so it cannot be installed into `nucleo` without rebuilding the
torch stack. Same shell-out pattern relax_restrained.py uses for nucleo_openmm.

Usage: mamba run -n nucleo_ost python scripts/ost_stereocheck.py R2453_bundle_v11/slot*.pdb
"""
import sys
from ost import io, geom
from ost.mol.alg import stereochemistry as S

DATA, LINK = S.GetDefaultStereoData(), S.GetDefaultStereoLinkData()


def counts(ent):
    return (len(S.GetBadBonds(ent, stereo_data=DATA, stereo_link_data=LINK)),
            len(S.GetBadAngles(ent, stereo_data=DATA, stereo_link_data=LINK)),
            len(S.GetClashes(ent)))


def self_test(path):
    """Corrupt a copy and require the checker to notice. A clean report is meaningless otherwise."""
    ent = io.LoadPDB(path)
    bd = DATA["bond_data"]
    missing = [k for k in ("G", "A", "C", "U") if k not in bd]
    if missing:
        sys.exit(f"SELF-TEST FAILED: no bond parameters for {missing} -- RNA is not being checked")
    ed = ent.EditXCS()
    # pick a purine for the bond break -- pyrimidines have no N9
    pur = [r for r in ent.residues if r.FindAtom("N9").IsValid()]
    a = pur[3].FindAtom("N9")
    ed.SetAtomPos(a, a.GetPos() + geom.Vec3(3.0, 0, 0))        # blow out a bond + its angles
    g1, g2 = pur[0].FindAtom("N1"), pur[6].FindAtom("N1")
    ed.SetAtomPos(g2, g1.GetPos() + geom.Vec3(0.5, 0, 0))      # 0.5 A apart = severe clash
    ed.UpdateICS()
    b, an, c = counts(ent)
    print(f"self-test on corrupted {path.split('/')[-1]}: bonds {b}, angles {an}, clashes {c}")
    if not (b and an and c):
        sys.exit("SELF-TEST FAILED: checker did not flag deliberately broken geometry")
    print(f"self-test PASSED -- RNA params present (G: {len(bd['G'])} bonds, "
          f"{len(DATA['angle_data']['G'])} angles) and all three detectors fire\n")


def main():
    files = sys.argv[1:]
    if not files:
        sys.exit("usage: ost_stereocheck.py <pdb> [<pdb> ...]")
    self_test(files[0])
    bad = 0
    for f in files:
        ent = io.LoadPDB(f)
        b, an, c = counts(ent)
        bad += b + an + c
        print(f"{f.split('/')[-1]:<38} atoms {ent.atom_count:>4}  bonds {b:>3}  angles {an:>3}  "
              f"clashes {c:>3}   {'CLEAN' if b + an + c == 0 else 'VIOLATIONS'}")
        for x in S.GetBadBonds(ent, stereo_data=DATA, stereo_link_data=LINK)[:8]:
            print(f"    bond  {x.a1} - {x.a2}  {x.length:.3f} vs {x.mean:.3f} +- {x.std:.3f}")
        for x in S.GetBadAngles(ent, stereo_data=DATA, stereo_link_data=LINK)[:8]:
            print(f"    angle {x.a1}-{x.a2}-{x.a3}  {x.angle:.1f} vs {x.mean:.1f} +- {x.std:.1f}")
        for x in S.GetClashes(ent)[:8]:
            print(f"    clash {x.a1} - {x.a2}  {x.dist:.2f} (min {x.tresh:.2f})")
    print(f"\ntotal violations across {len(files)} models: {bad}")


if __name__ == "__main__":
    main()
