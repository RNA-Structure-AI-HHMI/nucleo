#!/usr/bin/env python3
"""Full v10 + A-form screen over a PDB glob: gate, benchmark (stack/pair), sandwich, pocket
triplets/quartets, and C2'-endo fraction (the A-form signal). For the pinned-vs-unpinned ablation.
All DSSR calls are cwd-isolated (parallel-safe)."""
import sys, glob, csv, os, json, subprocess, tempfile, shutil, argparse; sys.path.insert(0, "scripts")
import combined_screen as CS, pocket_multiplets as PM, score_pocket_mechanism as S
from concurrent.futures import ProcessPoolExecutor
def c2endo(pdb):
    td = tempfile.mkdtemp(); out = os.path.join(td, "o.json")
    try:
        subprocess.run([S.DSSR, "-i=" + os.path.abspath(pdb), "--json", "-o=" + out, "--more"],
                       capture_output=True, timeout=120, cwd=td)
        d = json.load(open(out))
    except Exception:
        return -1
    finally:
        shutil.rmtree(td, ignore_errors=True)
    nts = [n for n in d.get("nts", []) if not n.get("is_modified")]
    if not nts: return -1
    return round(100 * sum(1 for n in nts if "C2'-endo" in n.get("puckering", "") or "C2-endo" in n.get("puckering", "")) / len(nts))
def one(pdb):
    r = CS.score_one(("pool", pdb))
    if r is None: return None
    _, t, q = PM.analyze(pdb)
    r["n_triplet"] = t; r["n_quartet"] = q; r["c2endo"] = c2endo(pdb)
    return r
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("glob"); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=72); a = ap.parse_args()
    pdbs = glob.glob(a.glob); sys.stderr.write(f"screening {len(pdbs)} preds\n")
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = [r for r in ex.map(one, pdbs, chunksize=6) if r]
    cols = ["pool", "wc_cyt", "gate", "n_stack", "n_pair", "sandwich", "n_triplet", "n_quartet", "c2endo", "coplanar", "plddt", "pred_id", "pdb"]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t"); w.writeheader()
        for r in res: w.writerow({k: r.get(k, "") for k in cols})
    sys.stderr.write(f"wrote {len(res)} -> {a.out}\n")
if __name__ == "__main__": main()
