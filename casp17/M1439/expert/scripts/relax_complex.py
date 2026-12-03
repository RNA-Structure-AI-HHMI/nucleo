#!/usr/bin/env python3
"""Full-complex backbone-restrained OpenMM relax for M2415 (protein + RNA + branaplam-class ligand).
Splits polymer (chains != M) from the ligand (chain M); strips each RNA chain's 5'-phosphate for amber14;
builds the ligand robustly from SMILES + the docked heavy-atom coords (index-matched, addCoords H); amber14-all
+ gbn2 implicit + GAFF; restrains protein N/CA/C/O + RNA sugar-phosphate backbone (hold the fold), FREES all
sidechains/bases/ligand so clashes relax; minimizes. Usage: relax_complex.py <in.pdb> <out.pdb> [max_iter]."""
import sys, tempfile, os
from pathlib import Path
SMILES = "CN(C1CC(C)(C)NC(C)(C)C1)c1ncc(nn1)-c1ccc(cc1O)-n1nccn1"
LIGCH = "M"
RNA_RES = {"A", "U", "G", "C"}
BB_PROT = {"N", "CA", "C", "O", "OXT"}
BB_RNA = {"P", "OP1", "OP2", "O5'", "C5'", "C4'", "C3'", "O3'", "C1'"}   # sugar-phosphate backbone (hold fold)
K_BB = float(os.environ.get("K_BB", "10"))   # kcal/mol/A^2 backbone restraint (lower to let a jammed interface declash)
K_LIG = float(os.environ.get("K_LIG", "0"))   # soft ligand tether (kcal/mol/A^2); 0=free (default, e.g. BASE)
FREEZE_LIG = os.environ.get("FREEZE_LIG", "0") == "1"   # hold ligand rigid (mass=0), declash environment around its docked pose

def split(in_pdb):
    import gemmi
    s = gemmi.read_structure(str(in_pdb)); s.setup_entities()
    poly = gemmi.Structure(); poly.add_model(gemmi.Model("1"))
    lig_coords = []
    for chain in s[0]:
        if chain.name == LIGCH:
            for res in chain:
                for a in res:
                    lig_coords.append((a.pos.x, a.pos.y, a.pos.z))
            continue
        pc = gemmi.Chain(chain.name)
        for res in chain:
            pc.add_residue(res)
        # strip the 5'-phosphate of the first residue if this is an RNA chain
        if len(pc) and pc[0].name in RNA_RES:
            first = pc[0]
            for i in range(len(first) - 1, -1, -1):
                if first[i].name in {"P", "OP1", "OP2", "OP3"}:
                    del first[i]
        poly[0].add_chain(pc)
    pp = Path(tempfile.NamedTemporaryFile(suffix="_poly.pdb", delete=False).name)
    poly.write_pdb(str(pp))
    return pp, lig_coords

def ligand_mol(lig_coords):
    from openff.toolkit import Molecule
    from rdkit import Chem
    from rdkit.Geometry import Point3D
    rd = Chem.MolFromSmiles(SMILES)                    # heavy atoms, SMILES order == declashed write order
    assert rd.GetNumAtoms() == len(lig_coords), f"ligand atom count {rd.GetNumAtoms()} != {len(lig_coords)}"
    conf = Chem.Conformer(rd.GetNumAtoms())
    for i, xyz in enumerate(lig_coords):
        conf.SetAtomPosition(i, Point3D(*xyz))
    rd.AddConformer(conf); Chem.SanitizeMol(rd)
    rd = Chem.AddHs(rd, addCoords=True)                # place H from the docked heavy-atom geometry
    mol = Molecule.from_rdkit(rd, allow_undefined_stereo=True)
    for a in mol.atoms:
        a.metadata["residue_name"] = "l01"; a.metadata["residue_number"] = 1; a.metadata["chain_id"] = "M"
    return mol

def relax(in_pdb, out_pdb, max_iter=3000):
    from openmm.app import ForceField, Modeller, PDBFile, Simulation, CutoffNonPeriodic, HBonds, element as elem
    from openmm import CustomExternalForce, LangevinIntegrator, Platform
    from openmm.unit import kelvin, kilojoules_per_mole, kilocalories_per_mole, nanometer, angstrom, picoseconds, picosecond
    from pdbfixer import PDBFixer
    poly_pdb, lig_coords = split(in_pdb)
    lig = ligand_mol(lig_coords) if lig_coords else None
    ff = ForceField("amber14-all.xml", "implicit/gbn2.xml")
    if lig is not None:
        from openmmforcefields.generators import GAFFTemplateGenerator
        ff.registerTemplateGenerator(GAFFTemplateGenerator(molecules=[lig]).generator)
    fixer = PDBFixer(filename=str(poly_pdb))
    fixer.findMissingResidues(); fixer.missingResidues = {}
    fixer.findMissingAtoms(); fixer.addMissingAtoms(); fixer.addMissingHydrogens(7.0)
    modeller = Modeller(fixer.topology, fixer.positions)
    if lig is not None:
        modeller.add(lig.to_topology().to_openmm(), lig.conformers[0].to_openmm())
    system = ff.createSystem(modeller.topology, nonbondedMethod=CutoffNonPeriodic,
                             nonbondedCutoff=1.0 * nanometer, constraints=HBonds)
    if FREEZE_LIG:                      # freeze ligand at its docked pose; only the environment relaxes to declash
        for atom in modeller.topology.atoms():
            if atom.residue.name == "l01":
                system.setParticleMass(atom.index, 0.0)
    k = K_BB * kilocalories_per_mole / angstrom ** 2
    f = CustomExternalForce("k_bb*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    f.addGlobalParameter("k_bb", k)
    for p in ("x0", "y0", "z0"):
        f.addPerParticleParameter(p)
    pos = modeller.positions; n = 0
    for atom in modeller.topology.atoms():
        if atom.element is not None and atom.element == elem.hydrogen:
            continue
        rn = atom.residue.name
        keep = (atom.name in BB_RNA) if rn in RNA_RES else (rn != "l01" and atom.name in BB_PROT)
        if keep:
            p = pos[atom.index].value_in_unit(nanometer)
            f.addParticle(atom.index, [float(p[0]), float(p[1]), float(p[2])]); n += 1
    system.addForce(f)
    nl = 0
    if K_LIG > 0:                       # soft-tether the ligand so a seated-but-clashy pose declashes without escaping the pocket
        klig = K_LIG * kilocalories_per_mole / angstrom ** 2
        fl = CustomExternalForce("k_lig*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
        fl.addGlobalParameter("k_lig", klig)
        for p in ("x0", "y0", "z0"):
            fl.addPerParticleParameter(p)
        for atom in modeller.topology.atoms():
            if atom.element is not None and atom.element == elem.hydrogen:
                continue
            if atom.residue.name == "l01":
                pl = pos[atom.index].value_in_unit(nanometer)
                fl.addParticle(atom.index, [float(pl[0]), float(pl[1]), float(pl[2])]); nl += 1
        system.addForce(fl)
    integ = LangevinIntegrator(300 * kelvin, 1 / picosecond, 0.002 * picoseconds)
    try:
        sim = Simulation(modeller.topology, system, integ, Platform.getPlatformByName("CUDA"))
    except Exception:
        try: sim = Simulation(modeller.topology, system, integ, Platform.getPlatformByName("CPU"))
        except Exception: sim = Simulation(modeller.topology, system, integ)
    sim.context.setPositions(modeller.positions)
    e0 = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(kilojoules_per_mole)
    sim.minimizeEnergy(maxIterations=max_iter)
    e1 = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(kilojoules_per_mole)
    final = sim.context.getState(getPositions=True).getPositions()
    tmp = Path(tempfile.NamedTemporaryFile(suffix=".pdb", delete=False).name)
    with open(tmp, "w") as fh:
        PDBFile.writeFile(modeller.topology, final, fh)
    with open(tmp) as fin, open(out_pdb, "w") as fout:
        for l in fin:
            if l.startswith(("ATOM", "HETATM")):
                el = l[76:78].strip(); nm = l[12:16].strip()
                if el == "H" or (not el and nm.startswith("H")): continue
            fout.write(l)
    for p in (poly_pdb, tmp):
        try: p.unlink()
        except Exception: pass
    print(f"  restrained {n} backbone atoms | E {e0:.0f} -> {e1:.0f} kJ/mol | platform {sim.context.getPlatform().getName()}")

if __name__ == "__main__":
    relax(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 3000)
