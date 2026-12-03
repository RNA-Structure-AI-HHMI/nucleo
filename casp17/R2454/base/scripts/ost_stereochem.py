#!/usr/bin/env python3
"""OpenStructure stereochemistry check. RUN INSIDE THE nucleo_ost ENV.

    mamba activate nucleo_ost && python3 ost_stereochem.py a.pdb b.pdb ...

Emits one TSV line per file: file, bad_bonds, bad_angles, clashes.

API TRAP (documented in CLAUDE.md): the signature is
  GetBadBonds(ent, stereo_data=None, stereo_link_data=None, tolerance=12)
`stereo_data` and `stereo_link_data` are DIFFERENT dicts; passing
GetDefaultStereoLinkData() POSITIONALLY lands it in the stereo_data slot and
silently returns a WRONG count. We call with no data args (defaults are correct).
"""
import sys, os
from ost import io
from ost.mol.alg import stereochemistry as S

print("file\tbad_bonds\tbad_angles\tclashes")
for f in sys.argv[1:]:
    try:
        e = io.LoadPDB(f)
        bb = len(S.GetBadBonds(e))
        ba = len(S.GetBadAngles(e))
        cl = len(S.GetClashes(e))
        print(f"{os.path.basename(f)}\t{bb}\t{ba}\t{cl}")
    except Exception as exc:                      # a failure must be visible, not a silent 0
        print(f"{os.path.basename(f)}\tERROR\tERROR\t{exc}", file=sys.stderr)
        print(f"{os.path.basename(f)}\tNA\tNA\tNA")
