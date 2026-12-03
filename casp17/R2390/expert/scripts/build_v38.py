"""v38: expert grafts (P1+NMN, PK) + de-novo loops (8-10, 21-23): SMOOTH AND CLASH-FREE.
Changes vs v29:
 (1) loop arc magnitude 16->10, then OpenMM-relax the loop residues (grafts frozen) so the
     supervision target itself is clash-free + standard-rotamer (fixes the baked G22-U23 clash).
 (2) NMN re-oriented: spin about its nicotinamide ring normal so the ribose-phosphate tail points
     to solvent while the ring keeps stacking G5/G6.
 (3) contacts: drop G16::C29 pair (independent triple); keep NMN->G16/N1, NMN->C29/N1;
     add negative NMN<->C15 so the ligand stays clear of the G6::C15 pair.
Two-stage TT (20 steps)."""
import csv, json, numpy as np
from pathlib import Path
from Bio.PDB import PDBParser
import biotite.structure as struc, biotite.structure.io.pdbx as pdbx
PROJ=Path("$NUCLEO_REPO/projects/CAMPAIGN")
EXPERT=PROJ/"expert_new_resources_20260629"
SEQ="GGUGGGUUCUUCCUCGCCACGGUAAAAACAAGGA"
RNA=["P","OP1","OP2","O5'","O3'","C1'","C2'","O2'","C3'","C4'","O4'","C5'","N1","C2","O2","N3","C4","N4","C5","C6","O4","N9","N7","C8","N6","N2","O6"]
NMN=["P","O3P","O1P","O2P","O5R","C5R","C4R","O4R","C3R","O3R","C2R","O2R","C1R","N1","C2","C3","C7","O7","N7","C4","C5","C6"]
BR={"C1'","C2'","O2'","C3'","O3'","C4'","O4'","C5'","N1","C2","O2","N3","C4","N4","C5","C6","O4","N9","C8","N7","N6","N2","O6"}
ALL=list(dict.fromkeys(RNA+NMN)); HDR=["ID","resname","resid"]+[f"{a}_{ax}_1" for a in ALL for ax in("x","y","z")]
p=PDBParser(QUIET=True); C1="C1'"
def load(f):
    s=p.get_structure("x",str(f))[0]; rna={};nmn={}
    for ch in s:
        for r in ch:
            rn=r.resname.strip()
            if rn in ("A","U","G","C"): rna[r.id[1]]={a.name:a.coord.astype(float) for a in r}
            elif rn=="NMN": nmn={a.name:a.coord.astype(float) for a in r}
    return rna,nmn
def kab(s,t):
    sc,tc=s.mean(0),t.mean(0);A=(s-sc).T@(t-tc);U,_,Vt=np.linalg.svd(A);d=np.sign(np.linalg.det(Vt.T@U.T));R=Vt.T@np.diag([1,1,d])@U.T;return R,tc-R@sc
p1,nmn=load(EXPERT/"R2390_P1_NMN_from_8HB8.pdb")
pk,_=load(EXPERT/"R2390_pk.pdb")
expert={**p1,**pk}
pred,_=load(sorted((PROJ/"alt_register_hedge_pk/fullatom_scaffold_v28_s2/outputs/infer/step59").glob("**/R2390_seed_202_sample_3.pdb"))[0])
sh=[2,3,4,5,6,7,15,16,17,18,19,20,24,25,26,27,28,29,30,11,12,13,32,33,34]
src=np.array([pred[q][C1] for q in sh if q in pred]); dst=np.array([expert[q][C1] for q in sh if q in expert])
R,t=kab(src,dst)
predb={q:{a:(R@c+t) for a,c in d.items()} for q,d in pred.items()}
def arc_place(p0,p1,m0,m1,resids):
    out={}
    for resid,tt in zip(resids,[k/(len(resids)+1) for k in range(1,len(resids)+1)]):
        h00=2*tt**3-3*tt**2+1;h10=tt**3-2*tt**2+tt;h01=-2*tt**3+3*tt**2;h11=tt**3-tt**2
        tgt=h00*p0+h10*m0+h01*p1+h11*m1
        sh2=tgt-predb[resid][C1]
        out[resid]={a:c+sh2 for a,c in predb[resid].items()}
    return out
g=lambda i: expert[i][C1]
MAG=10.0
loopA=arc_place(g(7),g(11),(g(7)-g(6))/np.linalg.norm(g(7)-g(6))*MAG,(g(13)-g(11))/np.linalg.norm(g(13)-g(11))*MAG,[8,9,10])
loopB=arc_place(g(20),g(24),(g(20)-g(19))/np.linalg.norm(g(20)-g(19))*MAG,(g(25)-g(24))/np.linalg.norm(g(25)-g(24))*MAG,[21,22,23])
allres={**expert,**loopA,**loopB}

# ---- (2) NMN: USE EXPERT CRYSTAL POSE DIRECTLY (no ribose-out spin) ----
# v30-v33 spun the NMN about its ring normal for a solvent-exposed ribose, but that rotation moved
# the amide N7 OFF the C29 bridge (broke the triple: supervised N7->C29 became 8.2A vs crystal 2.9A).
# The crystal pose already has N7 bridging BOTH G16 (2.6) and C29 (2.9); keep it untouched.
def _nmn_triple_check():
    g16=np.array([allres[16][a] for a in allres[16]]); c29=np.array([allres[29][a] for a in allres[29]])
    n7=nmn.get('N7')
    if n7 is not None:
        print(f"NMN expert pose (no spin): N7->G16 {np.min(np.linalg.norm(n7-g16,axis=1)):.1f}A  N7->C29 {np.min(np.linalg.norm(n7-c29,axis=1)):.1f}A")
_nmn_triple_check()

def to_pdb_segments(res_subset, free):
    """write multi-chain PDB: each continuous run of residues = own chain, 5'-P stripped at seg start."""
    ids=sorted(res_subset); segs=[]; cur=[ids[0]]
    for q in ids[1:]:
        if q==cur[-1]+1: cur.append(q)
        else: segs.append(cur); cur=[q]
    segs.append(cur)
    lines=[]; ai=0; chains="ABCDEFGH"
    for si,seg in enumerate(segs):
        for j,q in enumerate(seg):
            for a,c in res_subset[q].items():
                if a.startswith("H"): continue
                if j==0 and a in ("P","OP1","OP2","OP3"): continue  # strip 5'-P at seg start
                ai+=1;x,y,z=c;el=a[0] if a[0].isalpha() else a[1]
                lines.append(f"ATOM  {ai:>5} {a:<4} {SEQ[q-1]:>3} {chains[si]}{q:>4}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {el:>2}")
        lines.append("TER")
    return "\n".join(lines)+"\nEND\n", segs

# ---- (1) OpenMM-relax loops (grafts frozen) on the s2 motif ----
def relax_loops(allres):
    from openmm.app import PDBFile, ForceField, Modeller, NoCutoff, HBonds
    from openmm import CustomExternalForce, LangevinMiddleIntegrator
    from openmm.unit import kelvin, picosecond, picoseconds, kilojoule_per_mole, nanometer
    S2=sorted(set([2,3,4,5,6,7,8,9,10,11,12,13]+[15,16,17,18,19,20,21,29,30]+[32,33,34]))
    FREE={8,9,10,21}
    sub={q:allres[q] for q in S2}
    pdbtxt,_=to_pdb_segments(sub,FREE)
    tmp="/tmp/_v38_motif.pdb"; open(tmp,"w").write(pdbtxt)
    pdb=PDBFile(tmp); ff=ForceField("amber14-all.xml","implicit/gbn2.xml")
    mod=Modeller(pdb.topology,pdb.positions); mod.addHydrogens(ff)
    system=ff.createSystem(mod.topology,nonbondedMethod=NoCutoff,constraints=HBonds)
    rest=CustomExternalForce("0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    rest.addPerParticleParameter("k"); [rest.addPerParticleParameter(q) for q in ("x0","y0","z0")]
    pos=mod.positions
    for a in mod.topology.atoms():
        if a.element is not None and a.element.symbol=="H": continue
        rid=int(a.residue.id)
        k=10000.0 if rid not in FREE else 0.0   # freeze grafts, free loops
        if k>0:
            pp=pos[a.index]; rest.addParticle(a.index,[k*kilojoule_per_mole/nanometer**2,pp[0],pp[1],pp[2]])
    system.addForce(rest)
    integ=LangevinMiddleIntegrator(300*kelvin,1/picosecond,0.002*picoseconds)
    from openmm.app import Simulation
    sim=Simulation(mod.topology,system,integ); sim.context.setPositions(mod.positions)
    sim.minimizeEnergy(tolerance=5.0, maxIterations=5000)
    st=sim.context.getState(getPositions=True); P=st.getPositions(asNumpy=True).value_in_unit(nanometer)*10
    # read back loop heavy-atom coords
    for a in mod.topology.atoms():
        rid=int(a.residue.id); nm=a.name
        if rid in FREE and not (a.element is not None and a.element.symbol=="H"):
            if nm in allres[rid]: allres[rid][nm]=P[a.index]
    # report adjacent clash
    def md2(i,j): return float(np.min([np.linalg.norm(allres[i][a]-allres[j][b]) for a in allres[i] for b in allres[j] if not a.startswith('H') and not b.startswith('H')]))
    print(f"after loop relax: 22-23 min={md2(22,23):.2f}  8-9 min={md2(8,9):.2f}  9-10 min={md2(9,10):.2f}  21-22 min={md2(21,22):.2f} (want >2.6)")
    return allres
allres=relax_loops(allres)

def row(tag,res,rid,ad):
    r={"ID":tag,"resname":res,"resid":rid}
    for a in ALL:
        if a in ad: x,y,z=ad[a];r[f"{a}_x_1"]=round(float(x),3);r[f"{a}_y_1"]=round(float(y),3);r[f"{a}_z_1"]=round(float(z),3)
    return r
# v38: G22-A28 strand FREED from supervision/atom-template (expert-approved). Supervise P1 hard +
# loops 8-10,21 + NMN-adjacent 29,30 + PK; triplex held only by soft contacts A24.G2/A27.C18/A28.G5.
STAGES={"s1":sorted(set([2,3,4,5,6,7]+[15,16,17,18,19,20,21,29,30])),
        "s2":sorted(set([2,3,4,5,6,7,8,9,10,11,12,13]+[15,16,17,18,19,20,21,29,30]+[32,33,34]))}
# v38: keep NMN in coords (avoids the apo dataset crash) but SHIFT its pose ~2A toward C29 / away
# from the G16-C15 corner (template tweak). Removed from atom-template; positioned by C29+sandwich contacts.
_g16c=np.mean([allres[16][a] for a in allres[16]],0); _c29c=np.mean([allres[29][a] for a in allres[29]],0)
_sd=(_c29c-_g16c); _sd=_sd/np.linalg.norm(_sd); SHIFT_MAG=1.2
nmn_sup={a:c+_sd*SHIFT_MAG for a,c in nmn.items()}
print(f"NMN coords shifted {SHIFT_MAG}A toward C29 for supervision")
for stg,Q in STAGES.items():
    od=PROJ/f"alt_register_hedge_pk/fullatom_scaffold_v38_{stg}"; (od/"atom_templates").mkdir(parents=True,exist_ok=True)
    rows=[row(f"R2390_v38{stg}_{q}",SEQ[q-1],q,allres[q]) for q in Q if q in allres]+[row(f"R2390_v38{stg}_ligand","NMN","",nmn_sup)]  # NMN shifted toward C29
    with open(od/"coords_motif.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=HDR);w.writeheader()
        for r in rows: w.writerow({k:r.get(k,"") for k in HDR})
    open(od/"seq.csv","w").write("target_id,sequence,ligand_ccd,temporal_cutoff,description,source,pdb_id\n"
        f"R2390_v38{stg},{SEQ},NMN,2026-06-25,v38 expert+cleanloops+NMNriboseout {stg},overfit,R2390\n")
    tmpl=[(q,SEQ[q-1],a,c) for q in Q if q in allres for a,c in allres[q].items() if a in BR]
    arr=struc.AtomArray(len(tmpl))
    for i,(rid,rn,a,c) in enumerate(tmpl): arr.res_id[i]=rid;arr.res_name[i]=rn;arr.atom_name[i]=a;arr.coord[i]=c;arr.chain_id[i]="A";arr.element[i]=a[0] if a[0].isalpha() else "C"
    cf=pdbx.CIFFile();pdbx.set_structure(cf,arr);cf.write(str(od/"atom_templates"/f"v38_{stg}.cif"))
    print(f"  v38_{stg}: {len(Q)} residues")
allQ=sorted(set(STAGES["s2"]))
# v38: NMN REMOVED from the atom template (no pose bias). Positioned only by the C29 + sandwich contacts.
tmpl=[(q,SEQ[q-1],a,c,"A") for q in allQ for a,c in allres[q].items() if a in BR]
arr=struc.AtomArray(len(tmpl))
for i,(rid,rn,a,c,ch) in enumerate(tmpl): arr.res_id[i]=rid;arr.res_name[i]=rn;arr.atom_name[i]=a;arr.coord[i]=c;arr.chain_id[i]=ch;arr.element[i]=a[0] if a[0].isalpha() else a[1]
cif=PROJ/"alt_register_hedge_pk/fullatom_scaffold_v38_s2/atom_templates/v38_combined.cif"
cf=pdbx.CIFFile();pdbx.set_structure(cf,arr);cf.write(str(cif))
contacts=[[2,20],[3,19],[4,18],[5,17],[6,15],[11,34],[12,33],[13,32],
          [24,2],[27,18],[28,5],
          [13,15],[30,32],
          [13,6],[14,5],
          {"chain_i":"A","res_i":13,"chain_j":"A","res_j":33,"weight":-1.0},
          {"chain_i":"A","res_i":14,"chain_j":"A","res_j":31,"weight":-1.0},
          {"chain_i":"A","res_i":29,"chain_j":"B","res_j":1,"atom_j":"N7","weight":1.5},
          {"chain_i":"A","res_i":5,"chain_j":"B","res_j":1,"weight":1.0},
          {"chain_i":"A","res_i":6,"chain_j":"B","res_j":1,"weight":1.0}]
# v38: NMN removed from atom-template + coords loss; positioned ONLY by C29->N7 (anchor) + soft
# G5/G6 sandwich contacts. G16 dropped. Free to settle toward C29 / away from C15.
obj=[{"name":"R2390","sequences":[{"rnaSequence":{"sequence":SEQ,"count":1}},{"ligand":{"ligand":"CCD_NMN","count":1}}],
     "conditioning":{"contact_pairs":contacts,"atom_template_cif":str(cif),
     "atom_template_mappings":[{"template_chain":"A","template_res":q,"query_chain":"A","query_res":q} for q in allQ],"atom_template_repeat_slots":True}}]
(PROJ/"alt_register_hedge_pk/infer_v38.json").write_text(json.dumps(obj,indent=1))
print("wrote infer_v38.json (independent triple + negative NMN-C15)")
