#!/usr/bin/env python3
"""Screen MassiveFold (AF3) R2365 predictions with the v10 methodology. AF3 outputs the GTP as
'LIG_B' with generic atom names -> remap to standard GTP names (graph-isomorphism mapping in
/tmp/lig_map.json) in-memory, then score. Gate-first: 1 DSSR (gate) on all; the heavy
multiplet/sandwich DSSR only on gated predictions."""
import sys, glob, csv, os, json, tempfile; sys.path.insert(0, "scripts")
import gemmi
import score_pocket_mechanism as S, count_purine_interactions as C, pocket_multiplets as PM, dssr_stacking as D
from concurrent.futures import ProcessPoolExecutor
MAP = json.load(open("/tmp/lig_map.json"))
def convert(cif, out):
    s = gemmi.read_structure(cif); s.setup_entities()
    for c in s[0]:
        for r in c:
            if r.name == "LIG_B":
                r.name = "GTP"
                for a in r:
                    if a.name in MAP: a.name = MAP[a.name]
    s.write_pdb(out)
def one(cif):
    pdb = tempfile.NamedTemporaryFile(suffix=".pdb", delete=False).name
    try:
        convert(cif, pdb)
        sc = S.score_one(pdb, do_dssr=True)
        if sc is None: return None
        cpi = C.analyze(("x", pdb, ["GTP"])); ns, npr = (cpi[0][3], cpi[0][4]) if cpi else (0, 0)
        row = dict(cif=os.path.basename(cif), gate=sc["gate"], wc_cyt=sc["wc_cyt"],
                   n_stack=ns, n_pair=npr, coplanar=sc["coplanar"], hoog=sc["hoog_nhb"],
                   mult=sc["gtp_mult_size"], plddt=sc["plddt_rna"], n_triplet=0, n_quartet=0, sandwich=0)
        if sc["gate"] == 1:                       # heavy metrics only on gated (pre-screen optimisation)
            _, t, q = PM.analyze(pdb); row["n_triplet"] = t; row["n_quartet"] = q
            row["sandwich"] = int(D.analyze(pdb)["sandwich"])
        return row
    except Exception:
        return None
    finally:
        try: os.remove(pdb)
        except OSError: pass
def main():
    cifs = glob.glob("pool_massivefold/*/*.cif")
    sys.stderr.write(f"screening {len(cifs)} MassiveFold AF3 predictions\n")
    with ProcessPoolExecutor(max_workers=72) as ex:
        res = [r for r in ex.map(one, cifs, chunksize=8) if r]
    cols = ["cif","gate","wc_cyt","n_stack","n_pair","n_triplet","n_quartet","sandwich","coplanar","hoog","mult","plddt"]
    with open("analysis/massivefold_screen.tsv","w",newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t"); w.writeheader()
        for r in res: w.writerow({k: r[k] for k in cols})
    ng = sum(1 for r in res if r["gate"] == 1)
    sys.stderr.write(f"wrote {len(res)} rows; {ng} gated (clean GC pair)\n")
if __name__ == "__main__": main()
