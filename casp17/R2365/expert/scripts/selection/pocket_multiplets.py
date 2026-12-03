#!/usr/bin/env python3
"""Pocket tertiary-architecture screen (expert round 5 + abstract: 'the pocket is extended by
non-canonical interactions forming base TRIPLETS and QUARTETS'). Counts DSSR base multiplets of
size 3 (triplet) and >=4 (quartet) in the extended binding pocket (>=1 member within DIST of the
GTP base), GTP-involvement OPTIONAL (the abstract's multiplets need not include the ligand).
Output: pdb, n_triplet, n_quartet, satisfies (>=1 triplet AND >=1 quartet)."""
import sys, json, os, subprocess, tempfile, re, argparse, glob
import numpy as np
sys.path.insert(0, "scripts")
import score_pocket_mechanism as S
from concurrent.futures import ProcessPoolExecutor

DIST = 12.0


def dssr(pdb):
    import shutil
    td = tempfile.mkdtemp()                       # isolated cwd so parallel DSSR aux files don't collide
    out = os.path.join(td, "out.json")
    try:
        subprocess.run([S.DSSR, f"-i={os.path.abspath(pdb)}", "--json", f"-o={out}", "--more"],
                       capture_output=True, timeout=120, cwd=td)
        return json.load(open(out))
    except Exception:
        return None
    finally:
        shutil.rmtree(td, ignore_errors=True)


def analyze(pdb):
    rna, gtp, _, _ = S.parse_pdb(pdb)
    gb = np.array([gtp[a] for a in S.GTP_BASE if a in gtp])
    if len(gb) == 0:
        return (pdb, 0, 0)
    cen = {rid: np.mean(list(e["atoms"].values()), axis=0) for rid, e in rna.items()}
    pocket = {rid for rid, c in cen.items() if np.min(np.linalg.norm(gb - c, axis=1)) < DIST}
    d = dssr(pdb)
    if not d:
        return (pdb, 0, 0)
    trip = quart = 0
    for mp in d.get("multiplets", []):
        mem = [int(x) for x in re.findall(r"\.[A-Za-z]*(\d+)", mp.get("nts_long", ""))]
        gtp_in = "GTP" in mp.get("nts_long", "")
        size = mp.get("num_nts", len(mem))
        if gtp_in or any(r in pocket for r in mem):
            if size == 3:
                trip += 1
            elif size >= 4:
                quart += 1
    return (pdb, trip, quart)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("globs", nargs="+")
    ap.add_argument("--out", default="-")
    ap.add_argument("--workers", type=int, default=min(64, os.cpu_count() or 8))
    a = ap.parse_args()
    pdbs = sorted(set(p for g in a.globs for p in (glob.glob(g) or [g])))
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(analyze, pdbs, chunksize=8))
    out = sys.stdout if a.out == "-" else open(a.out, "w")
    out.write("pdb\tn_triplet\tn_quartet\tsatisfies\n")
    for pdb, t, q in res:
        out.write(f"{pdb}\t{t}\t{q}\t{int(t >= 1 and q >= 1)}\n")
    if out is not sys.stdout:
        out.close()
    sat = sum(1 for _, t, q in res if t >= 1 and q >= 1)
    hasq = sum(1 for _, t, q in res if q >= 1)
    sys.stderr.write(f"{len(res)} preds: {hasq} have a quartet, {sat} have BOTH triplet+quartet\n")


if __name__ == "__main__":
    main()
