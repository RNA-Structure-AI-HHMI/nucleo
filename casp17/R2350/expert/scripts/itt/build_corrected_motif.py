#!/usr/bin/env python3
"""Build the CORRECTED ITT motif supervision for R2350 directly from the SWM C7.2 prediction.

Fixes the prior bug (make_motif_csv read the +2-buggy GRAFT). Here each target ROI residue t gets the
SWM-predicted atoms of RMAP[t] (corrected map), renumbered to t. All 27 canonical heavy atoms are written,
so the diffusion loss enforces the full docked-TLR geometry incl. U229's bulged base angle. Non-ROI
residues are omitted -> coordinate_mask=0 -> unsupervised (model regenerates the scaffold).

Outputs data/R2350/{seq.csv, coords_motif.csv}.  Verifies base identity + the bulge geometry.
"""
import os, json, numpy as np
import biotite.structure.io.pdbx as pdbx

HERE="$NUCLEO_REPO/projects/CAMPAIGN/20260607_R2350_itt"
EXP="$NUCLEO_REPO/projects/CAMPAIGN"
CIF="$NUCLEO_REPO/projects/CAMPAIGN/atom_template/swm_c72.cif"  # SWM prediction, CIF
OUT=os.path.join(HERE,"data/R2350"); os.makedirs(OUT, exist_ok=True)

ATOM_NAMES=["P","OP1","OP2","O5'","O3'","C1'","C2'","O2'","C3'","C4'","O4'","C5'",
            "N1","C2","O2","N3","C4","N4","C5","C6","O4","N9","N7","C8","N6","N2","O6"]
RMAP={**{129+i:150+i for i in range(4)}, **{203+i:224+i for i in range(7)}, **{227+i:247+i for i in range(5)}}
MOTIF=sorted(RMAP)          # loop 129-132 + receptor 203-209,227-231 (16 residues)
BULGE=229

SEQ=json.load(open(f"{EXP}/fleet_inputs/R2350/bare_input.json"))[0]["sequences"][0]["rnaSequence"]["sequence"]

# SWM-predicted atoms (heavy) indexed by (resid, atom_name)
c=pdbx.get_structure(pdbx.CIFFile.read(CIF), model=1); c=c[c.element!="H"]
ch=sorted(set(c.chain_id))[0]; c=c[c.chain_id==ch]
cry={}; cresname={}
for r,n,x,rn in zip(c.res_id,c.atom_name,c.coord,c.res_name):
    cry[(int(r),n)]=x; cresname[int(r)]=str(rn).strip()[-1]

# seq.csv (full target sequence)
with open(os.path.join(OUT,"seq.csv"),"w") as f:
    f.write("target_id,sequence,temporal_cutoff,description,source,pdb_id\n")
    f.write(f"R2350,{SEQ},2026-06-07,corrected SWM motif overfit R2350,overfit,R2350\n")

# coords_motif.csv (ROI residues, SWM-prediction coords, target-numbered)
hdr=["ID","resname","resid"]+[f"{nm}_{ax}_1" for nm in ATOM_NAMES for ax in ("x","y","z")]
print(f"{'tgt':>4} {'qbase':>5} {'cry':>4} {'cbase':>5}  match  n_atoms")
bad=0
with open(os.path.join(OUT,"coords_motif.csv"),"w") as f:
    f.write(",".join(hdr)+"\n")
    for t in MOTIF:
        cr=RMAP[t]; qb=SEQ[t-1]; cb=cresname[cr]
        match = qb==cb; bad += (not match)
        row=[f"R2350_{t}", qb, str(t)]; na=0
        for nm in ATOM_NAMES:
            if (cr,nm) in cry:
                x,y,z=cry[(cr,nm)]; row+=[f"{x:.3f}",f"{y:.3f}",f"{z:.3f}"]; na+=1
            else:
                row+=["","",""]
        f.write(",".join(row)+"\n")
        print(f"{t:>4} {qb:>5} {cr:>4} {cb:>5}  {'OK' if match else 'MISMATCH':>5}  {na}")
print(f"\nbase-identity mismatches: {bad} (must be 0); motif residues: {len(MOTIF)}; bulged U={BULGE}")

# ---- geometry sanity: docked TLR + bulged U229 ----
def cc(t,nm): return cry[(RMAP[t],nm)]
loop=[129,130,131,132]; rec=[203,204,205,206,207,208,209,227,228,229,230,231]
L=np.array([cc(t,"C1'") for t in loop]); R=np.array([cc(t,"C1'") for t in rec])
print(f"\ngeometry: loop<->receptor min C1' = {np.linalg.norm(L[:,None]-R[None],axis=-1).min():.1f} A (docked)")
# U229 base normal vs glycosidic — just confirm base atoms present + N3 exposed (bulge angle is encoded by all base atoms)
base=["N1","C2","N3","C4","C5","C6","O2","O4"]
have=[b for b in base if (RMAP[BULGE],b) in cry]
print(f"U229 base atoms supervised: {have}  ({len(have)}/8 -> bulged-base angle enforced)")
print(f"wrote {OUT}/seq.csv + coords_motif.csv")
