#!/usr/bin/env python3
"""Consistent per-sample scorer for the M2415 pools (specialist grid + fleet), applied identically
to both arms. Emits one CSV row per prediction. Metrics grouped:

  CONFIDENCE (model's free signal): gpde, plddt, ptm, iptm, ranking_score,
    lig_plddt (chain M), lig_iptm_A / lig_iptm_B (ligand<->pocket interface).
  LIGAND VALIDITY: lig_clash (# ligand heavy atoms <2.4A from any non-ligand heavy atom),
    r1/r2/r3 pharmacophore anchor distances (O1->5'SS-A3, C12->U1-C10/11, N2->U1-C11).
  GLOBAL VALIDITY: bb_breaks (RNA C1'-C1' >8A or protein CA-CA >4.2A between consecutive residues).
  NATIVE INTEGRITY: u1c_rg (chain E / U1-C radius of gyration; low=folded ZnF, high=collapsed),
    prot_plddt (mean of protein chain plddts).
  DID-CONDITIONING-TAKE (QC, not a quality ranker): pocket_rmsd (ligand+pocket atoms superposed
    onto the 8R63 pocket template), scaffold_rmsd (global C1'/CA arrangement vs the donor C1'
    template; scaffold cells only, else -1).
"""
import gemmi, numpy as np, json, glob, csv, sys, os, argparse
PROJ = "projects/CAMPAIGN"
LIG = "M"; LIG_IDX = 12  # chain M = 13th chain (0-based 12); Zn (if present) is 13, ligand stays 12

def superpose_rmsd(P, Q):
    if len(P) < 4: return -1.0
    return round(gemmi.superpose_positions([gemmi.Position(*x) for x in P],
                                           [gemmi.Position(*x) for x in Q]).rmsd, 2)

# --- 8R63 pocket template (ligand + pocket nts), for pocket_rmsd QC ---
_pk = gemmi.read_structure(f"{PROJ}/atom_templates/pocket_V3_pip_phen.cif")[0]
POCKET_T = {}
for c in _pk:
    for r in c:
        for a in r:
            POCKET_T.setdefault((c.name, r.seqid.num), []).append((a.name, np.array([a.pos.x, a.pos.y, a.pos.z])))
POCKET_MAP = json.load(open(f"{PROJ}/fleet_inputs/M2415_V3_pip_phen/bare_input.json"))[0]["conditioning"]["atom_template_mappings"]

def donor_c1(donor):
    if not donor or donor == "off": return None
    m = gemmi.read_structure(f"{PROJ}/atom_templates/scaffold_{donor}_c1.cif")[0]
    return {(c.name, r.seqid.num): np.array([r[0].pos.x, r[0].pos.y, r[0].pos.z]) for c in m for r in c}

def score_pdb(pdb, conf, donor_tpl):
    m = gemmi.read_structure(pdb)[0]
    heavy = {}   # (chain,res,atom)->xyz  (heavy only)
    for c in m:
        for r in c:
            for a in r:
                if a.element.name != "H":
                    heavy[(c.name, r.seqid.num, a.name)] = np.array([a.pos.x, a.pos.y, a.pos.z])
    lig = {k: v for k, v in heavy.items() if k[0] == LIG}
    env = np.array([v for k, v in heavy.items() if k[0] != LIG])
    ligxyz = np.array(list(lig.values()))
    # ligand-environment clash
    lig_clash = 0; min_lig_dist = 99.0
    if len(ligxyz) and len(env):
        d = np.linalg.norm(ligxyz[:, None, :] - env[None, :, :], axis=2)
        lig_clash = int((d.min(axis=1) < 2.4).sum())
        min_lig_dist = round(float(d.min()), 2)   # buried/threaded ligand if <~1.2A (relax cannot fix)
    def dist(a, b): return round(float(np.linalg.norm(heavy[a] - heavy[b])), 1) if a in heavy and b in heavy else -1.0
    r1 = dist((LIG, 1, "O1"), ("B", 3, "C1'"))
    r2a = dist((LIG, 1, "C12"), ("A", 10, "C1'")); r2b = dist((LIG, 1, "C12"), ("A", 11, "C1'"))
    r2 = min(x for x in [r2a, r2b] if x > 0) if max(r2a, r2b) > 0 else -1.0
    r3 = dist((LIG, 1, "N2"), ("A", 11, "C1'"))
    # backbone breaks
    breaks = 0
    for c in m:
        prev = None
        for r in c:
            nm = "C1'" if r.name in ("A", "U", "G", "C") else "CA"
            cur = next((np.array([a.pos.x, a.pos.y, a.pos.z]) for a in r if a.name == nm), None)
            if cur is not None and prev is not None:
                thr = 8.0 if nm == "C1'" else 4.2
                if np.linalg.norm(cur - prev) > thr: breaks += 1
            prev = cur
    # U1-C (chain E) radius of gyration
    epts = np.array([v for k, v in heavy.items() if k[0] == "E" and k[2] in ("C1'", "CA")])
    u1c_rg = round(float(np.sqrt(((epts - epts.mean(0)) ** 2).sum(1).mean())), 1) if len(epts) > 3 else -1.0
    # pocket_rmsd (ligand+pocket vs 8R63)
    P, Q = [], []
    for mp in POCKET_MAP:
        for an, tc in POCKET_T.get((mp["template_chain"], int(mp["template_res"])), ()):
            oc = heavy.get((mp["query_chain"], int(mp["query_res"]), an))
            if oc is not None: P.append(oc); Q.append(tc)
    pocket_rmsd = superpose_rmsd(P, Q)
    # scaffold_rmsd (global arrangement vs donor)
    scaffold_rmsd = -1.0
    if donor_tpl is not None:
        op = {}
        for c in m:
            for r in c:
                nm = "C1'" if r.name in ("A", "U", "G", "C") else "CA"
                a = next((a for a in r if a.name == nm), None)
                if a: op[(c.name, r.seqid.num)] = np.array([a.pos.x, a.pos.y, a.pos.z])
        keys = [k for k in donor_tpl if k in op]
        scaffold_rmsd = superpose_rmsd([op[k] for k in keys], [donor_tpl[k] for k in keys])
    # confidence
    cpi = conf.get("chain_pair_iptm", [])
    def pair(i, j):
        try: return round(float(cpi[i][j]), 3)
        except Exception: return -1.0
    cpl = conf.get("chain_plddt", [])
    prot_plddt = round(float(np.mean(cpl[2:12])), 1) if len(cpl) >= 12 else -1.0
    return dict(
        gpde=round(conf.get("gpde", -1), 3), plddt=round(conf.get("plddt", -1), 1),
        ptm=round(conf.get("ptm", -1), 3), iptm=round(conf.get("iptm", -1), 3),
        ranking_score=round(conf.get("ranking_score", -1), 3),
        lig_plddt=round(float(cpl[LIG_IDX]), 1) if len(cpl) > LIG_IDX else -1.0,
        lig_iptm_A=pair(LIG_IDX, 0), lig_iptm_B=pair(LIG_IDX, 1),
        lig_clash=lig_clash, min_lig_dist=min_lig_dist, r1=r1, r2=r2, r3=r3, bb_breaks=breaks,
        u1c_rg=u1c_rg, prot_plddt=prot_plddt,
        pocket_rmsd=pocket_rmsd, scaffold_rmsd=scaffold_rmsd,
    )

def run(pred_dir, tag, donor, out_csv):
    donor_tpl = donor_c1(donor)
    pdbs = sorted(glob.glob(f"{pred_dir}/**/predictions/*sample*.pdb", recursive=True))
    rows = []
    for p in pdbs:
        conf_p = p.replace("predictions/", "predictions/").rsplit("_sample_", 1)
        cj = glob.glob(os.path.dirname(p) + "/*summary_confidence*" + "_sample_" + p.rsplit("_sample_", 1)[1].replace(".pdb", ".json"))
        conf = json.load(open(cj[0])) if cj else {}
        r = score_pdb(p, conf, donor_tpl)
        ckpt = "A1" if "A1_complex" in p else "A2" if "A2_complex" in p else ""
        r.update(tag=tag, ckpt=ckpt, sample=os.path.basename(p))
        rows.append(r)
    if rows:
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["tag", "sample"] + [k for k in rows[0] if k not in ("tag", "sample")])
            w.writeheader(); w.writerows(rows)
    print(f"{tag}: scored {len(rows)} -> {out_csv}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--donor", default=""); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run(a.dir, a.tag, a.donor, a.out)
