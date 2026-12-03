"""OST stereochemistry QC for the A2445 ensemble. Run under env nucleo_ost:
    mamba activate nucleo_ost && ost scripts/qc_ensemble_ost.py [final_dir]

Bad bonds / bad angles (12 sigma) / clashes (1.5 A) per model -> ensemble/ost_qc.tsv.
API TRAP: GetBadBonds(ent, stereo_data=None, stereo_link_data=None, tolerance=12) — call with NO
data args (defaults correct). NB OST does NOT check base-ring planarity.
"""
import glob, os, sys
from ost import io
from ost.mol.alg import stereochemistry as S

# NB: `ost <script>` does not define __file__; fall back to argv[0].
HERE = os.path.dirname(os.path.abspath(sys.argv[0] if sys.argv and sys.argv[0] else "."))
PROJ = os.path.dirname(HERE) if os.path.basename(HERE) == "scripts" else \
    "$NUCLEO_REPO/projects/CAMPAIGN"
FINAL = sys.argv[1] if len(sys.argv) > 1 else os.path.join(PROJ, "ensemble", "final")
out = os.path.join(os.path.dirname(os.path.abspath(FINAL)), "ost_qc.tsv")

rows = []
for f in sorted(glob.glob(os.path.join(FINAL, "model_*.pdb"))):
    e = io.LoadPDB(f)
    bb, ba, cl = len(S.GetBadBonds(e)), len(S.GetBadAngles(e)), len(S.GetClashes(e))
    rows.append((os.path.basename(f), bb, ba, cl))

with open(out, "w") as fh:
    fh.write("model\tbad_bonds\tbad_angles\tclashes\n")
    for m, bb, ba, cl in rows:
        fh.write(f"{m}\t{bb}\t{ba}\t{cl}\n")

print(f"{'model':<16}{'bad_bonds':>11}{'bad_angles':>12}{'clashes':>9}")
for m, bb, ba, cl in rows:
    flag = "" if (bb == 0 and ba == 0 and cl == 0) else "  <-- CHECK"
    print(f"{m:<16}{bb:>11}{ba:>12}{cl:>9}{flag}")
nbad = sum(1 for _, bb, ba, cl in rows if bb or ba or cl)
print(f"\n{len(rows)} models; {nbad} with any OST violation. -> {out}")
