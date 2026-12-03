"""v39: bootstrap TTT. Use the ENGINEERED connected structure (FINAL_v2: 0 breaks, all artifacts,
bound ligand) as the synthetic supervision target. Overfit a fleet checkpoint on it so the model
learns to produce the CONNECTED fold natively (instead of the 2-break raw output), then sample for
local diversity. Supervises ALL 34 residues + NMN at FINAL_v2 coords + atom-template + contacts."""
import csv, json, numpy as np
from pathlib import Path
from Bio.PDB import PDBParser
import biotite.structure as struc, biotite.structure.io.pdbx as pdbx
PROJ=Path("$NUCLEO_REPO/projects/CAMPAIGN")
SRC=PROJ/"best5_v38c/R2390_v38c_FINAL_v2.pdb"
SEQ="GGUGGGUUCUUCCUCGCCACGGUAAAAACAAGGA"
RNA=["P","OP1","OP2","O5'","O3'","C1'","C2'","O2'","C3'","C4'","O4'","C5'","N1","C2","O2","N3","C4","N4","C5","C6","O4","N9","N7","C8","N6","N2","O6"]
NMN=["P","O3P","O1P","O2P","O5R","C5R","C4R","O4R","C3R","O3R","C2R","O2R","C1R","N1","C2","C3","C7","O7","N7","C4","C5","C6"]
BR={"C1'","C2'","O2'","C3'","O3'","C4'","O4'","C5'","N1","C2","O2","N3","C4","N4","C5","C6","O4","N9","C8","N7","N6","N2","O6"}
ALL=list(dict.fromkeys(RNA+NMN)); HDR=["ID","resname","resid"]+[f"{a}_{ax}_1" for a in ALL for ax in("x","y","z")]
p=PDBParser(QUIET=True)
s=p.get_structure("x",str(SRC))[0]; d={}
for ch in s:
    for r in ch:
        rn=r.resname.strip()
        if rn in"AUGC": d[r.id[1]]={a.name:a.coord.astype(float) for a in r if not a.name.startswith('H')}
allQ=sorted(d)
# FINAL_v2's NMN has GAFF-scrambled names but PRESERVES atom order = nmn_template (CCD) order.
# Remap by file order to recover CCD names.
TPL=PROJ/"holo_relax/nmn_template.pdb"
ccd=[l[12:16].strip() for l in open(TPL) if l.startswith(("ATOM","HETATM"))]
fv2=[(l[12:16].strip(),np.array([float(l[30:38]),float(l[38:46]),float(l[46:54])])) for l in open(SRC) if l.startswith(("ATOM","HETATM")) and l[17:20].strip()=="NMN"]
assert len(ccd)==len(fv2), f"NMN atom count mismatch {len(ccd)} vs {len(fv2)}"
nmn={ccd[i]:fv2[i][1] for i in range(len(ccd))}
print(f"remapped NMN to CCD names (e.g. {fv2[13][0]}->{ccd[13]} N1)")
print(f"FINAL_v2 source: {len(allQ)} residues {allQ[0]}-{allQ[-1]} + NMN ({len(nmn)} atoms)")
def row(tag,res,rid,ad):
    rr={"ID":tag,"resname":res,"resid":rid}
    for a in ALL:
        if a in ad: x,y,z=ad[a];rr[f"{a}_x_1"]=round(float(x),3);rr[f"{a}_y_1"]=round(float(y),3);rr[f"{a}_z_1"]=round(float(z),3)
    return rr
od=PROJ/"alt_register_hedge_pk/fullatom_scaffold_v39"; (od/"atom_templates").mkdir(parents=True,exist_ok=True)
rows=[row(f"R2390_v39_{q}",SEQ[q-1],q,d[q]) for q in allQ]+[row("R2390_v39_ligand","NMN","",nmn)]
with open(od/"coords_motif.csv","w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=HDR);w.writeheader()
    for r in rows: w.writerow({k:r.get(k,"") for k in HDR})
open(od/"seq.csv","w").write("target_id,sequence,ligand_ccd,temporal_cutoff,description,source,pdb_id\n"
    f"R2390_v39,{SEQ},NMN,2026-06-25,v39 TTT on engineered FINAL_v2,overfit,R2390\n")
# atom template: all RNA (BR) + NMN
tmpl=[(q,SEQ[q-1],a,c,"A") for q in allQ for a,c in d[q].items() if a in BR]+[(1,"NMN",a,c,"B") for a,c in nmn.items()]
arr=struc.AtomArray(len(tmpl))
for i,(rid,rn,a,c,chh) in enumerate(tmpl): arr.res_id[i]=rid;arr.res_name[i]=rn;arr.atom_name[i]=a;arr.coord[i]=c;arr.chain_id[i]=chh;arr.element[i]=a[0] if a[0].isalpha() else a[1]
cif=od/"atom_templates/v39_combined.cif"
cf=pdbx.CIFFile();pdbx.set_structure(cf,arr);cf.write(str(cif))
contacts=[[2,20],[3,19],[4,18],[5,17],[6,15],[11,34],[12,33],[13,32],[24,2],[27,18],[28,5],
          {"chain_i":"A","res_i":29,"chain_j":"B","res_j":1,"atom_j":"N7","weight":1.5},
          {"chain_i":"A","res_i":5,"chain_j":"B","res_j":1,"weight":1.0},
          {"chain_i":"A","res_i":6,"chain_j":"B","res_j":1,"weight":1.0}]
obj=[{"name":"R2390","sequences":[{"rnaSequence":{"sequence":SEQ,"count":1}},{"ligand":{"ligand":"CCD_NMN","count":1}}],
     "conditioning":{"contact_pairs":contacts,"atom_template_cif":str(cif),
     "atom_template_mappings":[{"template_chain":"A","template_res":q,"query_chain":"A","query_res":q} for q in allQ]+[{"template_chain":"B","template_res":1,"query_chain":"B","query_res":1}],"atom_template_repeat_slots":True}}]
(PROJ/"alt_register_hedge_pk/infer_v39.json").write_text(json.dumps(obj,indent=1))
print("wrote v39 coords_motif (34 res + NMN), atom template, infer_v39.json")
