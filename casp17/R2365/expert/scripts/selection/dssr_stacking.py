#!/usr/bin/env python3
"""DSSR-based GTP stacking-sandwich metric (expert feedback: engulf the ligand, stack both faces).

DSSR decides what genuinely stacks (overlap-area based, rigorous); geometry assigns each
DSSR-confirmed stacking neighbour of the GTP to the top or bottom face (sign of the offset along
the GTP ring normal). Sandwiched = a DSSR stacking base on BOTH faces.

Per PDB returns: n_stack (DSSR stacking neighbours of GTP), above, below (lists), sandwich (bool).
Usage: python dssr_stacking.py '<glob>'   [--workers N]
"""
import sys, re, glob, argparse, tempfile, os, subprocess
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, "scripts")
import score_pocket_mechanism as S

GTP_RING = ["N9", "C8", "N7", "C5", "C4", "N3", "C2", "N1", "C6"]
PUR = GTP_RING
PYR = ["N1", "C2", "N3", "C4", "C5", "C6"]


def ring(atoms, names):
    P = np.array([atoms[n] for n in names if n in atoms])
    if len(P) < 3:
        return None, None
    c = P.mean(0)
    n = np.linalg.svd(P - c)[2][-1]
    return c, n / np.linalg.norm(n)


def dssr_stacks(pdb):
    """Return list of stacks, each an ordered list of nt tokens (e.g. 'A.G12','B.GTP1')."""
    import shutil
    td = tempfile.mkdtemp()                       # isolated cwd so parallel DSSR aux files don't collide
    out = os.path.join(td, "out.txt")
    try:
        subprocess.run([S.DSSR, f"-i={os.path.abspath(pdb)}", f"-o={out}", "--more"],
                       capture_output=True, timeout=120, cwd=td)
        txt = open(out).read()
    except Exception:
        return []
    finally:
        shutil.rmtree(td, ignore_errors=True)
    stacks = []
    m = re.search(r"List of \d+ stacks", txt)
    if not m:
        return []
    for line in txt[m.end():].splitlines():
        if line.startswith("****") or "Nucleotides not involved" in line:
            break
        mm = re.match(r"\s*\d+\s+nts=\d+\s+\S+\s+([\w.,]+)", line)
        if mm:
            stacks.append(mm.group(1).split(","))
    return stacks


def analyze(pdb):
    rna, gtp, _, _ = S.parse_pdb(pdb)
    gc, gn = ring(gtp, GTP_RING)
    if gc is None:
        return dict(pdb=pdb, n_stack=0, above=[], below=[], sandwich=False)
    # Every base in a DSSR stack column that contains the GTP (the platform members);
    # face-assigned by the sign of the offset along the GTP normal. Platform thickness
    # per face = how many such bases stack on that side.
    nbrs = set()
    for st in dssr_stacks(pdb):
        if any("GTP" in t for t in st):
            nbrs.update(t for t in st if "GTP" not in t)
    above, below = [], []
    for tok in nbrs:
        m = re.match(r"[A-Za-z]?\.?([A-Za-z]+)(\d+)", tok)
        if not m:
            continue
        rid = int(m.group(2))
        if rid not in rna:
            continue
        e = rna[rid]
        c, _ = ring(e["atoms"], PUR if e["res"] in ("A", "G") else PYR)
        if c is None:
            continue
        z = float(np.dot(c - gc, gn))
        (above if z > 0 else below).append(f"{e['res']}{rid}")
    return dict(pdb=pdb, n_stack=len(nbrs), above=sorted(above), below=sorted(below),
                sandwich=bool(above and below))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("globs", nargs="+")
    ap.add_argument("--workers", type=int, default=min(48, os.cpu_count() or 8))
    ap.add_argument("--only-sandwich", action="store_true")
    a = ap.parse_args()
    pdbs = sorted(set(p for g in a.globs for p in glob.glob(g)))
    print(f"scanning {len(pdbs)} PDBs for DSSR two-sided GTP stacking", file=sys.stderr)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(analyze, pdbs))
    nsand = sum(r["sandwich"] for r in res)
    none = sum(r["n_stack"] == 0 for r in res)
    print(f"total={len(res)}  GTP-not-stacked={none}  one-sided={len(res)-none-nsand}  "
          f"SANDWICHED(both faces)={nsand}", file=sys.stderr)
    import csv as _csv
    w = _csv.writer(sys.stdout, delimiter="\t")
    w.writerow(["pdb", "sandwich", "n_above", "n_below", "above", "below"])
    for r in sorted(res, key=lambda x: (-x["sandwich"], -(len(x["above"]) + len(x["below"])))):
        if a.only_sandwich and not r["sandwich"]:
            continue
        w.writerow([r["pdb"], int(r["sandwich"]), len(r["above"]), len(r["below"]),
                    ";".join(r["above"]), ";".join(r["below"])])


if __name__ == "__main__":
    main()
