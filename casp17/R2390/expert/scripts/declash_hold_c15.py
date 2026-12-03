"""Declash the U14<->C15:N4 contact created by tipping C15 coplanar, WITHOUT letting the
coplanarity spring back. Hold EVERY heavy atom hard (k=100000) at its tipped position EXCEPT
free the U14 connector so its backbone slides off C15:N4. RNA-only (NMN re-appended unchanged).
Usage: python declash_hold_c15.py IN.pdb OUT.pdb [free_resids_csv]
"""
import sys
from openmm.app import *
from openmm import *
from openmm.unit import *
inp,out=sys.argv[1],sys.argv[2]
FREE=set(int(x) for x in sys.argv[3].split(",")) if len(sys.argv)>3 else {14}
rna=[]; nmn=[]
for l in open(inp):
    if l.startswith(("ATOM","TER")) and l[17:20].strip() in ("A","U","G","C",""):
        if l[22:26].strip()=="1" and l[12:16].strip() in ("P","OP1","OP2","OP3"): continue
        if l[76:78].strip()=="H" or l[12:16].strip().startswith("H"): continue
        rna.append(l)
    elif l.startswith(("ATOM","HETATM")) and l[17:20].strip()=="NMN":
        nmn.append(l)
open("/tmp/_dc_rna.pdb","w").write("".join(rna)+"END\n")
pdb=PDBFile("/tmp/_dc_rna.pdb"); ff=ForceField("amber14-all.xml","implicit/gbn2.xml")
mod=Modeller(pdb.topology,pdb.positions); mod.addHydrogens(ff)
system=ff.createSystem(mod.topology,nonbondedMethod=NoCutoff,constraints=HBonds)
rest=CustomExternalForce("0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
rest.addPerParticleParameter("k"); [rest.addPerParticleParameter(q) for q in ("x0","y0","z0")]
pos=mod.positions; nfix=0
for a in mod.topology.atoms():
    if a.element is not None and a.element.symbol=="H": continue
    if int(a.residue.id) not in FREE:
        p=pos[a.index]; rest.addParticle(a.index,[100000.0*kilojoule_per_mole/nanometer**2,p[0],p[1],p[2]]); nfix+=1
system.addForce(rest)
integ=LangevinMiddleIntegrator(300*kelvin,1/picosecond,0.002*picoseconds)
sim=Simulation(mod.topology,system,integ); sim.context.setPositions(mod.positions)
sim.minimizeEnergy(maxIterations=3000)
st=sim.context.getState(getPositions=True)
with open("/tmp/_dc_out.pdb","w") as fh: PDBFile.writeFile(mod.topology,st.getPositions(),fh)
rlines=[l for l in open("/tmp/_dc_out.pdb") if l.startswith(("ATOM","TER")) and l[76:78].strip()!="H"]
open(out,"w").write("".join(rlines)+"".join(nmn)+"END\n")
print(f"  froze {nfix} atoms hard, freed {sorted(FREE)}; wrote {out}")
