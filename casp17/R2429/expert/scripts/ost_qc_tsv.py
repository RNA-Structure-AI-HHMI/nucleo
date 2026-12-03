"""OST stereochemistry per relax variant, as a TSV the arbitration can gate on.

Run under env nucleo_ost:
    ost scripts/ost_qc_tsv.py research/ost_qc.tsv raw=work/final/raw it100=... it2000=... k100=...

🚨 API TRAP (has produced a wrong verdict in this repo): the signature is
    GetBadBonds(ent, stereo_data=None, stereo_link_data=None, tolerance=12)
Passing GetDefaultStereoLinkData() POSITIONALLY lands it in the stereo_data slot and silently
returns a different count. Call with no data args (the defaults are correct), as here.

NB OST does NOT check base-ring planarity. It DOES catch stretched ring bonds, which is how the
relaxation-induced base deformations on this target were found.
"""
import glob
import os
import re
import sys

from ost import io
from ost.mol.alg import stereochemistry as S

out = sys.argv[1]
specs = [a.split("=", 1) for a in sys.argv[2:]]

rows = []
for label, d in specs:
    for f in sorted(glob.glob(os.path.join(d, "rank_*.pdb"))):
        m = re.search(r"rank_(\d+)", os.path.basename(f))
        if not m:
            continue
        e = io.LoadPDB(f)
        bb, ba, cl = S.GetBadBonds(e), S.GetBadAngles(e), S.GetClashes(e)
        worst = ""
        if bb:
            v = max(bb, key=lambda x: abs(x.length - x.exp_length))
            worst = f"{v.a1}-{v.a2} {v.length:.2f}/{v.exp_length:.2f}"
        rows.append(dict(variant=label, rank=int(m.group(1)), file=f,
                         bad_bonds=len(bb), bad_angles=len(ba), clashes=len(cl),
                         ost_clean=int(not bb and not ba and not cl), worst_bond=worst))
        print(f"  {label:<8s} rank_{int(m.group(1)):02d}  bb={len(bb):<3d} ba={len(ba):<3d} "
              f"cl={len(cl):<3d} {'CLEAN' if rows[-1]['ost_clean'] else worst}")

keys = ["variant", "rank", "ost_clean", "bad_bonds", "bad_angles", "clashes", "worst_bond", "file"]
with open(out, "w") as fh:
    fh.write("\t".join(keys) + "\n")
    for r in rows:
        fh.write("\t".join(str(r[k]) for k in keys) + "\n")
print(f"wrote {out} ({len(rows)} rows)")
