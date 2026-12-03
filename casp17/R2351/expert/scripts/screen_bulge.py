#!/usr/bin/env python3
"""U229 bulge + N3-SASA screen across the full R2350 fleet pool.

Operationalizes feedback point 1 (U229 is bulged per published CMCT data; our models pair it to A206) and
fixes the metric blind spot found in this campaign: the prior receptor gate scored base-pair RECALL
vs the C7.2-SWM crystal (6 reference pairs), under which target-229 never appears -- so a model that
ADDS a spurious U229-A206 pair was not penalized. Here we add (a) the per-residue bulge state of U229,
(b) its N3 solvent accessibility (the CMCT-reactive atom), and (c) a PRECISION term (spurious pairs at
the receptor not present in the crystal).

Per prediction:
  confidence      : plddt, gpde, ptm, ranking_score              (summary JSON)
  aa_recep_rmsd   : all-atom Kabsch RMSD of loop+receptor vs C7.2-SWM (corrected map)
  u229_paired     : is target-229 in any DSSR base pair?  partners listed
  u229_n3_sasa    : SASA of U229 N3 (A^2; >~10 = solvent-exposed = CMCT-consistent = bulged)
  bp_recall       : how many of the 6 crystal receptor pairs the model reproduces  (/6)
  bp_spurious_229 : # of model base pairs involving target-229 (precision violation; >0 = wrong)
  class           : bulged-RC | paired | misfold

Usage: python3 screen_u229_bulge.py   ->  outputs/u229_screen.tsv
"""
import os, sys, re, glob, json, tempfile, subprocess
import numpy as np
import biotite.structure as struc
import biotite.structure.io.pdb as pdb
import biotite.structure.io.pdbx as pdbx

ROOT = "$NUCLEO_REPO/projects"
EXP  = os.path.join(ROOT, "20260602_CASP17_R2350_R2353_expert")
HERE = os.path.join(ROOT, "20260606_R2351_corrected")
OUT  = os.path.join(HERE, "outputs"); os.makedirs(OUT, exist_ok=True)
DSSR = os.path.expanduser("x3dna-dssr")

# corrected target->ref map (strand1 +2; loop & strand2 already correct)
RMAP = {**{129+i:150+i for i in range(4)}, **{203+i:224+i for i in range(6)}, **{226+i:247+i for i in range(6)}}
LOOP = [129,130,131,132]
REC  = [203,204,205,206,207,208,226,227,228,229,230,231]
MOTIF = LOOP + REC
REF_PATH = os.path.join(EXP, "reference_structures/watkins_swm/R1_model1.pdb")
REF_CHAIN = "A"
# 6 crystal receptor/TLR pairs in TARGET numbering (built+verified separately); target-229 absent
REF_PAIRS = {(129,132),(130,203),(132,230),(203,229),(204,205),(204,228),(206,226)}
BULGE_RES = 227

NUC = ["A","U","G","C"]

def load_all(path, chain=None, bf=False):
    ef = ["b_factor"] if bf else []
    if path.endswith(".pdb"):
        a = pdb.PDBFile.read(path).get_structure(model=1, extra_fields=ef)
    else:
        a = pdbx.get_structure(pdbx.CIFFile.read(path), model=1, extra_fields=ef)
    a = a[~a.hetero] if hasattr(a, "hetero") else a
    a = a[np.isin([r[-1] for r in a.res_name], NUC)]
    if chain is not None: a = a[a.chain_id == chain]
    return a

# reference all-atom, indexed by (ref_resid, atom_name) -> coord
_REF = load_all(REF_PATH, REF_CHAIN)
REF_ATOM = {(int(r), n): x for r, n, x in zip(_REF.res_id, _REF.atom_name, _REF.coord)}

def kabsch_rmsd(P, Q):
    Pc=P-P.mean(0); Qc=Q-Q.mean(0); V,_,Wt=np.linalg.svd(Pc.T@Qc)
    d=np.sign(np.linalg.det(V@Wt)); U=V@np.diag([1,1,d])@Wt
    f=(Pc@U)+Q.mean(0); return float(np.sqrt(((f-Q)**2).sum(1).mean()))

def aa_recep_rmsd(atoms):
    P,Q=[],[]
    idx={(int(r),n):x for r,n,x in zip(atoms.res_id, atoms.atom_name, atoms.coord)}
    for t in MOTIF:
        ref_r = RMAP.get(t)
        if ref_r is None: continue
        # all atoms of this residue present in both
        names=set(n for (rr,n) in idx if rr==t) & set(n for (rr,n) in REF_ATOM if rr==ref_r)
        for n in names:
            P.append(idx[(t,n)]); Q.append(REF_ATOM[(ref_r,n)])
    if len(P)<10: return float("nan")
    return kabsch_rmsd(np.array(P), np.array(Q))

def n3_sasa(atoms, resid):
    try:
        s = struc.sasa(atoms, vdw_radii="Single")
    except Exception:
        return float("nan")
    mask = (atoms.res_id==resid) & (atoms.atom_name=="N3")
    if mask.sum()==0: return float("nan")
    return float(np.nansum(s[mask]))

def dssr_pairs(path):
    """return list of (a,b) target-resid pairs from DSSR; run in private tempdir to avoid aux races."""
    d=tempfile.mkdtemp(prefix="dssr_")
    try:
        out=subprocess.run([DSSR, f"-i={path}"], cwd=d, capture_output=True, text=True, timeout=120).stdout
    except Exception:
        return None
    finally:
        for f in glob.glob(os.path.join(d,"dssr-*")):
            try: os.remove(f)
            except OSError: pass
        try: os.rmdir(d)
        except OSError: pass
    pairs=[]; inblk=False
    for ln in out.splitlines():
        if re.search(r"List of \d+ base pair", ln): inblk=True; continue
        if inblk:
            m=re.match(r'\s*\d+\s+(\S+)\s+(\S+)\s+', ln)
            if not m:
                if ln.strip()=="" and pairs: break
                continue
            try:
                a=int(re.search(r'(-?\d+)$', m.group(1).split('.')[1]).group(1))
                b=int(re.search(r'(-?\d+)$', m.group(2).split('.')[1]).group(1))
                pairs.append((a,b))
            except Exception: pass
    return pairs

PROV = re.compile(r"/([^/]+)/[^/]+/seed_(\d+)/predictions/.*sample_(\d+)\.pdb$")

def poolname(p):
    if "/fleet_outputs_expert/" in p:
        return p.split("/fleet_outputs_expert/")[1].split("/")[0]
    if "msa_both" in p: return "auto_msa_both"
    if "fleet_outputs_0424" in p: return "auto_base"
    return "other"

def summ(p, samp):
    sj = p.rsplit("_sample_",1)[0] + "_summary_confidence_sample_" + samp + ".json"
    return json.load(open(sj)) if os.path.exists(sj) else {}

def worker(p):
    m=PROV.search(p); ck=m.group(1) if m else "?"; seed=m.group(2) if m else "?"; samp=m.group(3) if m else "?"
    try:
        atoms=load_all(p, bf=True)
        js=summ(p, samp)
        aarm=aa_recep_rmsd(atoms)
        sasa=n3_sasa(atoms, BULGE_RES)
        pairs=dssr_pairs(p)
        if pairs is None:
            u229_paired=None; partners=""; recall=-1; spurious=-1
        else:
            tlr_pairs=set(tuple(sorted(x)) for x in pairs)
            partner_list=[b for a,b in pairs if a==BULGE_RES]+[a for a,b in pairs if b==BULGE_RES]
            u229_paired=len(partner_list)>0
            partners=",".join(str(x) for x in sorted(set(partner_list)))
            recall=sum(1 for rp in REF_PAIRS if rp in tlr_pairs)
            spurious=len(partner_list)
        # classify
        if u229_paired is None:
            cls="dssr_err"
        elif (not u229_paired) and sasa==sasa and sasa>10 and aarm==aarm and aarm<3.5 and recall>=4:
            cls="bulged-RC"
        elif u229_paired:
            cls="paired"
        else:
            cls="other"
        return [poolname(p), ck, seed, samp,
                round(js.get("plddt",float("nan")),1), round(js.get("gpde",float("nan")),3),
                round(js.get("ptm",float("nan")),3), round(js.get("ranking_score",float("nan")),2),
                round(aarm,2) if aarm==aarm else "nan",
                "" if u229_paired is None else int(u229_paired), partners,
                round(sasa,1) if sasa==sasa else "nan", recall, spurious, cls, p]
    except Exception as e:
        return ["ERR","","","","","","","","","","","","","",str(e)[:50], p]

def main():
    roots=[os.path.join(ROOT,"20260527_CASP17_R2350","fleet_outputs_0424"),
           os.path.join(ROOT,"20260527_CASP17_R2350","fleet_outputs_0424_msa_both")]
    for tag in sorted(os.listdir(os.path.join(EXP,"fleet_outputs_expert"))):
        d=os.path.join(EXP,"fleet_outputs_expert",tag,"R2350")
        if os.path.isdir(d): roots.append(d)
    pdbs=[]
    for r in roots:
        pdbs+=glob.glob(os.path.join(r,"**","predictions","*sample_*.pdb"), recursive=True)
    pdbs=sorted(set(pdbs))
    print(f"screening {len(pdbs)} predictions from {len(roots)} roots", flush=True)
    from multiprocessing import Pool
    with Pool(32) as pool:
        rows=pool.map(worker, pdbs)
    hdr=["pool","ckpt","seed","sample","plddt","gpde","ptm","ranking_score",
         "aa_recep_rmsd","u229_paired","u229_partners","u229_n3_sasa","bp_recall","bp_spurious_229","class","pdb"]
    outp=os.path.join(OUT,"u229_screen.tsv")
    with open(outp,"w") as fh:
        fh.write("\t".join(hdr)+"\n")
        for r in rows: fh.write("\t".join(str(x) for x in r)+"\n")
    from collections import Counter
    cc=Counter(r[14] for r in rows)
    print("classes:", dict(cc))
    print("wrote", outp)

if __name__=="__main__":
    main()
