#!/usr/bin/env python3
"""Combined benchmark+clause screen across all pools. Per prediction, compute:
  - benchmark counts (geometric, SAME counter used on the PDB): n_stack, n_pair
  - pocket gate + clauses (DSSR): gate (clean GTP.C WC), clean_wc, coplanar, hoog, mult, wc_cyt
  - two-sided sandwich (DSSR): sandwich, n_above, n_below
Selection (combined basis): GATE = clean WC pair; BENCHMARK target = n_stack>=3 & n_pair>=2;
PREFER = two-sided sandwich, hoog, mult, clean coplanar.
"""
import sys, glob, csv, os, argparse
sys.path.insert(0, "scripts")
import score_pocket_mechanism as S
import dssr_stacking as D
import count_purine_interactions as C
from concurrent.futures import ProcessPoolExecutor

POOLS = {
    "contact": "fleet_outputs_allcontact/R2365_C*/R2365/*/R2365/seed_*/predictions/*_sample_*.pdb",
    "tmpl_br": "atomtpl_br_outputs/R2365_C*/R2365/*/R2365/seed_*/predictions/*_sample_*.pdb",
    "tmpl_P": "atomtpl_outputs/R2365_C*/R2365/*/R2365/seed_*/predictions/*_sample_*.pdb",
    "itt_tpl": "itt/infer_tpl_outputs/C*/R2365/*/R2365/seed_*/predictions/*_sample_*.pdb",
    "itt_v7": "itt/v7/infer_outputs/C*/R2365/*/R2365/seed_*/predictions/*_sample_*.pdb",
    "v8b": "itt/v8/infer_outputs_v8b/C*/R2365/*/*/seed_*/predictions/*_sample_*.pdb",
}


def score_one(args):
    pool, pdb = args
    try:
        sc = S.score_one(pdb, do_dssr=True)
        if sc is None:
            return None
        st = D.analyze(pdb)
        cpi = C.analyze(("x", pdb, ["GTP"]))
        ns, npair = (cpi[0][3], cpi[0][4]) if cpi else (0, 0)
        return dict(pool=pool, pdb=pdb, pred_id=sc["pred_id"], wc_cyt=sc["wc_cyt"],
                    gate=sc["gate"], clean_wc=sc["clean_wc"], coplanar=sc["coplanar"],
                    hoog=sc["hoog_nhb"], mult=sc["gtp_mult_size"], noncanon=sc["noncanon_div"],
                    n_stack=ns, n_pair=npair, sandwich=int(st["sandwich"]),
                    n_above=len(st["above"]), n_below=len(st["below"]), plddt=sc["plddt_rna"])
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="analysis/combined_screen.tsv")
    ap.add_argument("--workers", type=int, default=min(72, os.cpu_count() or 8))
    a = ap.parse_args()
    jobs = []
    for pool, pat in POOLS.items():
        for pdb in glob.glob(pat):
            jobs.append((pool, pdb))
    sys.stderr.write(f"scoring {len(jobs)} predictions across {len(POOLS)} pools\n")
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = [r for r in ex.map(score_one, jobs, chunksize=8) if r]
    cols = ["pool", "pred_id", "wc_cyt", "gate", "clean_wc", "coplanar", "hoog", "mult",
            "noncanon", "n_stack", "n_pair", "sandwich", "n_above", "n_below", "plddt", "pdb"]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t"); w.writeheader()
        for r in res:
            w.writerow({k: r[k] for k in cols})
    sys.stderr.write(f"wrote {len(res)} rows -> {a.out}\n")


if __name__ == "__main__":
    main()
