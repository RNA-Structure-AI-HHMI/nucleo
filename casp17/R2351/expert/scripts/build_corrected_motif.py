#!/usr/bin/env python3
"""Build the CORRECTED ITT motif supervision for R2351 directly from the SWM-R1 prediction.

Mirror of the R2350 ITT builder (projects/CAMPAIGN/20260607_R2350_itt). Each target ROI
residue t gets the SWM-R1 prediction atoms of RMAP[t] (corrected, base-verified map), renumbered to t. All 27
canonical heavy atoms are written, so the diffusion loss enforces the full docked-TLR geometry incl. U227's
bulged base angle. Non-ROI residues are omitted -> coordinate_mask=0 -> unsupervised (model regenerates scaffold).

R2351 specifics (vs R2350): RMAP strand1 203-208->224-229 (6 res), strand2 226-231->247-252 (6 res);
bulge = U227; reference structure = R1_swm.cif. Outputs data/R2351/{seq.csv, coords_motif.csv}.
"""
import os, json, numpy as np
import biotite.structure.io.pdbx as pdbx

HERE="$NUCLEO_REPO/projects/CAMPAIGN/20260608_R2351_itt"
EXP="$NUCLEO_REPO/projects/CAMPAIGN"
CIF="$NUCLEO_REPO/projects/CAMPAIGN/atom_template/R1_swm.cif"  # SWM-R1 prediction, CIF
OUT=os.path.join(HERE,"data/R2351"); os.makedirs(OUT, exist_ok=True)

ATOM_NAMES=["P","OP1","OP2","O5'","O3'","C1'","C2'","O2'","C3'","C4'","O4'","C5'",
            "N1","C2","O2","N3","C4","N4","C5","C6","O4","N9","N7","C8","N6","N2","O6"]
RMAP={**{129+i:150+i for i in range(4)}, **{203+i:224+i for i in range(6)}, **{226+i:247+i for i in range(6)}}
MOTIF=sorted(RMAP)          # loop 129-132 + receptor 203-208,226-231 (16 residues)
BULGE=227

SEQ=json.load(open(f"$NUCLEO_REPO/projects/CAMPAIGN/fleet_inputs/R2351/bare_input.json"))[0]["sequences"][0]["rnaSequence"]["sequence"]

# SWM-predicted atoms (heavy) indexed by (resid, atom_name)
c=pdbx.get_structure(pdbx.CIFFile.read(CIF), model=1); c=c[c.element!="H"]
ch=sorted(set(c.chain_id))[0]; c=c[c.chain_id==ch]
cry={}; cresname={}
for r,n,x,rn in zip(c.res_id,c.atom_name,c.coord,c.res_name):
    cry[(int(r),n)]=x; cresname[int(r)]=str(rn).strip()[-1]

# seq.csv (full target sequence)
with open(os.path.join(OUT,"seq.csv"),"w") as f:
    f.write("target_id,sequence,temporal_cutoff,description,source,pdb_id\n")
    f.write(f"R2351,{SEQ},2026-06-08,corrected SWM R1 motif overfit R2351,overfit,R2351\n")

# coords_motif.csv (ROI residues, SWM-prediction coords, target-numbered)
hdr=["ID","resname","resid"]+[f"{nm}_{ax}_1" for nm in ATOM_NAMES for ax in ("x","y","z")]
print(f"{'tgt':>4} {'qbase':>5} {'cry':>4} {'cbase':>5}  match  n_atoms")
bad=0
with open(os.path.join(OUT,"coords_motif.csv"),"w") as f:
    f.write(",".join(hdr)+"\n")
    for t in MOTIF:
        cr=RMAP[t]; qb=SEQ[t-1]; cb=cresname[cr]
        match = qb==cb; bad += (not match)
        row=[f"R2351_{t}", qb, str(t)]; na=0
        for nm in ATOM_NAMES:
            if (cr,nm) in cry:
                x,y,z=cry[(cr,nm)]; row+=[f"{x:.3f}",f"{y:.3f}",f"{z:.3f}"]; na+=1
            else:
                row+=["","",""]
        f.write(",".join(row)+"\n")
        print(f"{t:>4} {qb:>5} {cr:>4} {cb:>5}  {'OK' if match else 'MISMATCH':>5}  {na}")
print(f"\nbase-identity mismatches: {bad} (must be 0); motif residues: {len(MOTIF)}; bulged U={BULGE}")

# ---- geometry sanity: docked TLR + bulged U227 ----
def cc(t,nm): return cry[(RMAP[t],nm)]
loop=[129,130,131,132]; rec=[203,204,205,206,207,208,226,227,228,229,230,231]
L=np.array([cc(t,"C1'") for t in loop]); R=np.array([cc(t,"C1'") for t in rec])
print(f"\ngeometry: loop<->receptor min C1' = {np.linalg.norm(L[:,None]-R[None],axis=-1).min():.1f} A (docked)")
base=["N1","C2","N3","C4","C5","C6","O2","O4"]
have=[b for b in base if (RMAP[BULGE],b) in cry]
print(f"U227 base atoms supervised: {have}  ({len(have)}/8 -> bulged-base angle enforced)")
print(f"wrote {OUT}/seq.csv + coords_motif.csv")
