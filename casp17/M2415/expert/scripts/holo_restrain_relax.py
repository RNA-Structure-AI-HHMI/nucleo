#!/usr/bin/env python3
"""Holo minimization WITH pocket restraints: re-dock the ligand from the ENGAGED (pre-relax) pose so the
OpenMM min relieves the ligand-RNA over-insertion WITHOUT the ligand disengaging (the failure of the plain
free-relax, which broke R1 + the G-2.C11 register). Adds flat-bottom harmonic distance restraints (pull only
if too far, so the vdW still prevents over-insertion) for: R1 (phenol O1 -> -1A N6), R2 (triazine C12 wedge
-> U1 C10/C11), R3 (piperidine N2 -> U1 C11 phosphate), and the G-2.C11 WC pair. Per-model restraint sets.
Pred frame: A=U1, B=5'SS (-1A=B:3), M=ligand. Usage: holo_restrain_relax.py <in.pdb> <out.pdb> <model_key> [iter]"""
import sys, tempfile, os
from pathlib import Path
SMILES = "CN(C1CC(C)(C)NC(C)(C)C1)c1ncc(nn1)-c1ccc(cc1O)-n1nccn1"
LIGCH="M"; RNA_RES={"A","U","G","C"}
BB_PROT={"N","CA","C","O","OXT"}; BB_RNA={"P","OP1","OP2","O5'","C5'","C4'","C3'","O3'","C1'"}
K_BB=10.0; K_R=15.0   # restraint force constant kcal/mol/A^2

def restraints_for(m):
    reg=[(('RNA','B',2,'N1'),('RNA','A',11,'N3'),2.9),(('RNA','B',2,'O6'),('RNA','A',11,'N4'),2.9),(('RNA','B',2,'N2'),('RNA','A',11,'O2'),2.9)]
    r2=[(('LIG','C12'),('RNA','A',10,'N3'),3.3),(('LIG','C12'),('RNA','A',11,'N3'),3.3)]
    r3=[(('LIG','N2'),('RNA','A',11,'OP2'),3.0)]
    if m in ('m1_primary_engaged','m2_clean_engaged','m6_isolated'):
        return [(('LIG','O1'),('RNA','B',3,'N6'),3.0)]+r2+r3+reg
    if m=='m3_hedgeA_flip_hbond':
        # HEDGE A = N4-inward flip: the -1A contact is the triazine N4, NOT the phenol.
        # Restraining O1(phenol)->-1A here (earlier bug) competed with N4->-1A and rotated the ring
        # back to N3-in. Enforce N4->-1A only (strong); the phenol settles wherever the flip puts it.
        return [(('LIG','N4'),('RNA','B',3,'N6'),2.85)]+r2+r3+reg
    return r2+r3+reg   # m4/m5 extrahelical: no R1

def lig_order(in_pdb):
    names=[]
    for ln in open(in_pdb):
        if ln[:6].strip() in ("ATOM","HETATM") and ln[21]==LIGCH:
            el=(ln[76:78].strip() or ln[12:16].strip()[0])
            if el!='H': names.append(ln[12:16].strip())
    return {n:i for i,n in enumerate(names)}

def split(in_pdb):
    import gemmi
    s=gemmi.read_structure(str(in_pdb)); s.setup_entities()
    poly=gemmi.Structure(); poly.add_model(gemmi.Model("1")); lig_coords=[]
    for chain in s[0]:
        if chain.name==LIGCH:
            for res in chain:
                for a in res: lig_coords.append((a.pos.x,a.pos.y,a.pos.z))
            continue
        pc=gemmi.Chain(chain.name)
        for res in chain: pc.add_residue(res)
        if len(pc) and pc[0].name in RNA_RES:
            first=pc[0]
            for i in range(len(first)-1,-1,-1):
                if first[i].name in {"P","OP1","OP2","OP3"}: del first[i]
        poly[0].add_chain(pc)
    pp=Path(tempfile.NamedTemporaryFile(suffix="_poly.pdb",delete=False).name); poly.write_pdb(str(pp))
    return pp,lig_coords

def ligand_mol(lig_coords):
    from openff.toolkit import Molecule
    from rdkit import Chem
    from rdkit.Geometry import Point3D
    rd=Chem.MolFromSmiles(SMILES); assert rd.GetNumAtoms()==len(lig_coords)
    conf=Chem.Conformer(rd.GetNumAtoms())
    for i,xyz in enumerate(lig_coords): conf.SetAtomPosition(i,Point3D(*xyz))
    rd.AddConformer(conf); Chem.SanitizeMol(rd); rd=Chem.AddHs(rd,addCoords=True)
    mol=Molecule.from_rdkit(rd,allow_undefined_stereo=True)
    for a in mol.atoms:
        a.metadata["residue_name"]="l01"; a.metadata["residue_number"]=1; a.metadata["chain_id"]="M"
    return mol

def relax(in_pdb,out_pdb,mkey,max_iter=3000):
    from openmm.app import ForceField,Modeller,PDBFile,Simulation,CutoffNonPeriodic,HBonds,element as elem
    from openmm import CustomExternalForce,CustomBondForce,LangevinIntegrator,Platform
    from openmm.unit import kelvin,kilojoules_per_mole,kilocalories_per_mole,nanometer,angstrom,picoseconds,picosecond
    from openmmforcefields.generators import GAFFTemplateGenerator
    from pdbfixer import PDBFixer
    lord=lig_order(in_pdb)
    poly_pdb,lig_coords=split(in_pdb); lig=ligand_mol(lig_coords)
    ff=ForceField("amber14-all.xml","implicit/gbn2.xml"); ff.registerTemplateGenerator(GAFFTemplateGenerator(molecules=[lig]).generator)
    fixer=PDBFixer(filename=str(poly_pdb)); fixer.findMissingResidues(); fixer.missingResidues={}
    fixer.findMissingAtoms(); fixer.addMissingAtoms(); fixer.addMissingHydrogens(7.0)
    modeller=Modeller(fixer.topology,fixer.positions)
    modeller.add(lig.to_topology().to_openmm(),lig.conformers[0].to_openmm())
    system=ff.createSystem(modeller.topology,nonbondedMethod=CutoffNonPeriodic,nonbondedCutoff=1.0*nanometer,constraints=HBonds)
    # backbone restraint
    k=K_BB*kilocalories_per_mole/angstrom**2
    f=CustomExternalForce("k_bb*((x-x0)^2+(y-y0)^2+(z-z0)^2)"); f.addGlobalParameter("k_bb",k)
    for p in ("x0","y0","z0"): f.addPerParticleParameter(p)
    pos=modeller.positions
    for atom in modeller.topology.atoms():
        if atom.element is not None and atom.element==elem.hydrogen: continue
        rn=atom.residue.name
        keep=(atom.name in BB_RNA) if rn in RNA_RES else (rn!="l01" and atom.name in BB_PROT)
        if keep:
            p=pos[atom.index].value_in_unit(nanometer); f.addParticle(atom.index,[float(p[0]),float(p[1]),float(p[2])])
    system.addForce(f)
    # ---- anchor + register restraints (flat-bottom: pull only if dist > target) ----
    lig_heavy=[a.index for a in modeller.topology.atoms() if a.residue.name=="l01" and not(a.element is not None and a.element==elem.hydrogen)]
    rna_idx={}
    for a in modeller.topology.atoms():
        if a.residue.name in RNA_RES:
            rna_idx[(a.residue.chain.id,int(a.residue.id),a.name)]=a.index
    def resolve(spec):
        if spec[0]=='LIG': return lig_heavy[lord[spec[1]]]
        return rna_idx.get((spec[1],spec[2],spec[3]))
    kr=K_R*kilocalories_per_mole/angstrom**2
    rf=CustomBondForce("kr*max(0, r-r0)^2"); rf.addGlobalParameter("kr",kr); rf.addPerBondParameter("r0")
    nres=0
    for si,sj,tgt in restraints_for(mkey):
        i,j=resolve(si),resolve(sj)
        if i is None or j is None: print(f"  WARN restraint atom missing: {si} {sj}"); continue
        rf.addBond(i,j,[tgt*0.1]); nres+=1   # nm
    system.addForce(rf)
    integ=LangevinIntegrator(300*kelvin,1/picosecond,0.002*picoseconds)
    try: sim=Simulation(modeller.topology,system,integ,Platform.getPlatformByName("CUDA"))
    except Exception:
        try: sim=Simulation(modeller.topology,system,integ,Platform.getPlatformByName("CPU"))
        except Exception: sim=Simulation(modeller.topology,system,integ)
    sim.context.setPositions(modeller.positions)
    e0=sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(kilojoules_per_mole)
    sim.minimizeEnergy(maxIterations=max_iter)
    e1=sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(kilojoules_per_mole)
    final=sim.context.getState(getPositions=True).getPositions()
    tmp=Path(tempfile.NamedTemporaryFile(suffix=".pdb",delete=False).name)
    with open(tmp,"w") as fh: PDBFile.writeFile(modeller.topology,final,fh)
    with open(tmp) as fin,open(out_pdb,"w") as fout:
        for l in fin:
            if l.startswith(("ATOM","HETATM")):
                el=l[76:78].strip(); nm=l[12:16].strip()
                if el=="H" or (not el and nm.startswith("H")): continue
            fout.write(l)
    for p in (poly_pdb,tmp):
        try: p.unlink()
        except Exception: pass
    print(f"  {mkey}: {nres} restraints | E {e0:.0f} -> {e1:.0f} kJ/mol | {sim.context.getPlatform().getName()}")

if __name__=="__main__":
    relax(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]) if len(sys.argv)>4 else 3000)
