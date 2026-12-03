"""OST stereochemistry QC for the R2429 bundle. Run under env nucleo_ost:  ost scripts/qc_bundle.py

Reports bad bonds / bad angles (12 sigma) / clashes (1.5 A) -- the three checks that OST's
sterics-checked lDDT, the CASP ranking metric, penalises.

API TRAP (cost a wrong verdict once): the signature is
    GetBadBonds(ent, stereo_data=None, stereo_link_data=None, tolerance=12)
`stereo_data` comes from GetDefaultStereoData(); `stereo_link_data` from GetDefaultStereoLinkData().
Passing GetDefaultStereoLinkData() POSITIONALLY lands it in the stereo_data slot and silently
returns a different (wrong) count. Either call with no data args (defaults are correct) or pass by
KEYWORD. Two variants of this script disagreed 40/43 vs 2/4 on the same file purely from this.

NB OST does NOT check base-ring planarity; validate that separately if it matters.
"""
import glob, os, sys
from ost import io
from ost.mol.alg import stereochemistry as S

BUNDLE = sys.argv[1] if len(sys.argv) > 1 else "picks/expert_final"

print(f"QC bundle: {BUNDLE}")
print(f"{'model':<16}{'bad_bonds':>11}{'bad_angles':>12}{'clashes':>9}")
tot = []
for f in sorted(glob.glob(f"{BUNDLE}/rank_*.pdb")):
    e = io.LoadPDB(f)
    bb, ba, cl = S.GetBadBonds(e), S.GetBadAngles(e), S.GetClashes(e)
    tot.append((len(bb), len(ba), len(cl)))
    print(f"{os.path.basename(f):<16}{len(bb):>11}{len(ba):>12}{len(cl):>9}")
print(f"{'TOTAL':<16}{sum(t[0] for t in tot):>11}{sum(t[1] for t in tot):>12}{sum(t[2] for t in tot):>9}")
