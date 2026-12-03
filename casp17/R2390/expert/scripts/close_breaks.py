"""Close the U14-C15 and A31-G32 backbone breaks by freeing the junction region + P1 top + sandwich
and letting amber's bond force pull the stretched O3'-P bonds shut. RNA-only (NMN re-attached after).
Everything else restrained hard. Usage: python close_breaks.py IN_holo.pdb OUT_holo.pdb"""
import sys, numpy as np
from openmm.app import *
from openmm import *
from openmm.unit import *
inp,out=sys.argv[1],sys.argv[2]
# optional 3rd arg: comma-separated residues to free (target ONE junction at a time)
FREE=set(int(x) for x in sys.argv[3].split(",")) if len(sys.argv)>3 else {5,6,13,14,15,16,30,31,32}
# split RNA / NMN; strip 5'-P res1 + H from RNA
rna=[];nmn=[]
for l in open(inp):
    if l.startswith(("ATOM","TER")) and l[17:20].strip() in ("A","U","G","C",""):
        if l[22:26].strip()=="1" and l[12:16].strip() in ("P","OP1","OP2","OP3"): continue
        if l[76:78].strip()=="H" or l[12:16].strip().startswith("H"): continue
        rna.append(l)
    elif l.startswith(("ATOM","HETATM")) and l[17:20].strip()=="NMN":
        nmn.append(l)
open("/tmp/_cb_rna.pdb","w").write("".join(rna)+"END\n")
pdb=PDBFile("/tmp/_cb_rna.pdb")
ff=ForceField("amber14-all.xml","implicit/gbn2.xml")
mod=Modeller(pdb.topology,pdb.positions); mod.addHydrogens(ff)
system=ff.createSystem(mod.topology,nonbondedMethod=NoCutoff,constraints=HBonds)
# restrain heavy atoms of NON-free residues hard; free residues move to close the breaks
rest=CustomExternalForce("0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
rest.addPerParticleParameter("k"); [rest.addPerParticleParameter(q) for q in ("x0","y0","z0")]
pos=mod.positions; nfix=0
for a in mod.topology.atoms():
    if a.element is not None and a.element.symbol=="H": continue
    if int(a.residue.id) not in FREE:
        p=pos[a.index]; rest.addParticle(a.index,[10000.0*kilojoule_per_mole/nanometer**2,p[0],p[1],p[2]]); nfix+=1
system.addForce(rest)
# report break distances before
def od(top,positions,i,nm1,j,nm2):
    idx={}
    for a in top.atoms(): idx[(int(a.residue.id),a.name)]=a.index
    if (i,nm1) in idx and (j,nm2) in idx:
        return np.linalg.norm(np.array(positions[idx[(i,nm1)]].value_in_unit(nanometer))-np.array(positions[idx[(j,nm2)]].value_in_unit(nanometer)))*10
    return -1
print(f"before: O3'(14)-P(15)={od(mod.topology,mod.positions,14,chr(79)+chr(51)+chr(39),15,'P'):.1f}A  O3'(31)-P(32)={od(mod.topology,mod.positions,31,chr(79)+chr(51)+chr(39),32,'P'):.1f}A")
integ=LangevinMiddleIntegrator(300*kelvin,1/picosecond,0.002*picoseconds)
sim=Simulation(mod.topology,system,integ); sim.context.setPositions(mod.positions)
sim.minimizeEnergy(maxIterations=3000)
st=sim.context.getState(getPositions=True)
print(f"after:  O3'(14)-P(15)={od(mod.topology,st.getPositions(),14,chr(79)+chr(51)+chr(39),15,'P'):.1f}A  O3'(31)-P(32)={od(mod.topology,st.getPositions(),31,chr(79)+chr(51)+chr(39),32,'P'):.1f}A")
# write RNA + re-append NMN
with open("/tmp/_cb_out_rna.pdb","w") as fh: PDBFile.writeFile(mod.topology,st.getPositions(),fh)
rlines=[l for l in open("/tmp/_cb_out_rna.pdb") if l.startswith(("ATOM","TER")) and not (l[76:78].strip()=="H")]
open(out,"w").write("".join(rlines)+"".join(nmn)+"END\n")
print(f"restrained {nfix} atoms; freed residues {sorted(FREE)}; wrote {out}")
