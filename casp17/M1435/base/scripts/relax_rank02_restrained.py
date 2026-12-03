"""Restrained OpenMM relax for a rank that NaN-blew-up unrestrained.

The unrestrained minimizer took a catastrophic step on a severe clash -> NaN. The fix
is NOT more iterations (re-blows-up) but a RESTRAINED minimization: the worker holds the
non-clashing heavy atoms with a positional restraint (k>0) and lets ONLY the clashing
atoms move, so the bad contacts relax without the global blow-up. Try escalating k and
keep the lowest-clashscore finite result.
"""
import sys, subprocess
from pathlib import Path
sys.path.insert(0, "$NUCLEO_REPO")
from runner.postprocess import _run_openmm
PHENIX = "$PHENIX_HOME/bin/phenix.clashscore"
raw = Path("projects/CAMPAIGN/picks_v2/base/rank_02.pdb")
def clash(p):
    r = subprocess.run([PHENIX, str(p)], capture_output=True, text=True)
    for l in r.stdout.splitlines():
        if "clashscore" in l.lower():
            try: return float(l.split("=")[-1])
            except: return None
    return None
print(f"raw rank_02 clashscore = {clash(raw)}")
best = None
for k in (100.0, 1000.0, 10000.0):
    out = Path(f"/tmp/rank02_k{int(k)}.pdb")
    ok, err = _run_openmm(raw, out, model_family="v1", k_rest=k, max_iter=200, timeout=1200)
    cs = clash(out) if (ok and out.exists()) else None
    # verify chain survival
    import gemmi
    n = -1
    if ok and out.exists():
        st = gemmi.read_structure(str(out)); st.setup_entities(); n = sum(len(c) for c in st[0])
    print(f"k_rest={k:>8.0f}: ok={ok} residues={n} clashscore={cs}  {err or ''}")
    if cs is not None and n == 622 and (best is None or cs < best[1]):
        best = (k, cs, out)
if best:
    print(f"\nBEST: k_rest={best[0]} clashscore={best[1]:.2f} -> {best[2]}")
else:
    print("\nno finite restrained result; will need a gentler protocol")
