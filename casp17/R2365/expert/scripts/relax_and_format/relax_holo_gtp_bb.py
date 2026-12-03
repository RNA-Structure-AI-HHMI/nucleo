#!/usr/bin/env python3
"""GTP-aware OpenMM relaxation with BACKBONE-ONLY restraints.

Variant of relax_holo_gtp.py. The production protocol restrains ALL heavy atoms, which
holds the global pose but leaves the aromatic bases mildly non-planar (the amber base
improper terms never fully converge against the restraint) -- the artifact the expert
flagged (non-planar bases). Here we restrain only the RNA sugar-phosphate
BACKBONE (+ all GTP atoms, to hold the dock), freeing the base rings so amber planarizes
them while the scaffold + WC pair stay put.

Run in the openmm env:  mamba run -n nucleo_openmm python relax_holo_gtp_bb.py IN.pdb OUT.pdb [max_iter]
"""
import sys, tempfile
from pathlib import Path
import numpy as np

GTP_SMILES = "NC1=Nc2n(cnc2C(=O)N1)[C@@H]3O[C@H](CO[P](O)(=O)O[P](O)(=O)O[P](O)(O)=O)[C@@H](O)[C@H]3O"
K_REST_KCAL = 10.0   # kcal/mol/A^2 positional restraint
RNA_RESNAMES = {"A", "G", "C", "U"}
BACKBONE = {"P", "OP1", "OP2", "OP3", "O5'", "C5'", "C4'", "C3'", "O3'",
            "C2'", "C1'", "O4'", "O2'"}


def _split_strip(in_pdb):
    import gemmi
    s = gemmi.read_structure(str(in_pdb)); s.setup_entities()
    rna = gemmi.Structure(); rna.add_model(gemmi.Model("1"))
    gtp = gemmi.Structure(); gtp.add_model(gemmi.Model("1"))
    for chain in s[0]:
        rc = gemmi.Chain(chain.name); gc = gemmi.Chain(chain.name)
        for res in chain:
            (gc if res.name == "GTP" else rc).add_residue(res)
        if len(rc):
            first = rc[0]
            for i in range(len(first) - 1, -1, -1):
                if first[i].name in {"P", "OP1", "OP2", "OP3"}:
                    del first[i]
            rna[0].add_chain(rc)
        if len(gc):
            gtp[0].add_chain(gc)
    rp = Path(tempfile.NamedTemporaryFile(suffix="_rna.pdb", delete=False).name)
    gp = Path(tempfile.NamedTemporaryFile(suffix="_gtp.pdb", delete=False).name)
    rna.write_pdb(str(rp)); gtp.write_pdb(str(gp))
    return rp, gp


def relax(in_pdb, out_pdb, max_iter=1000):
    from openmm.app import (ForceField, Modeller, PDBFile, Simulation,
                            CutoffNonPeriodic, HBonds, element as elem)
    from openmm import CustomExternalForce, LangevinIntegrator, Platform
    from openmm.unit import (kelvin, kilojoules_per_mole, kilocalories_per_mole,
                             nanometer, angstrom, picoseconds, picosecond)
    from openmmforcefields.generators import GAFFTemplateGenerator
    from openff.toolkit import Molecule
    from rdkit import Chem
    from rdkit.Chem import AllChem

    rna_pdb, gtp_pdb = _split_strip(in_pdb)
    pm = Chem.MolFromPDBFile(str(gtp_pdb), removeHs=False, sanitize=False)
    pm = AllChem.AssignBondOrdersFromTemplate(Chem.MolFromSmiles(GTP_SMILES), pm)
    gtp_mol = Molecule.from_rdkit(pm, allow_undefined_stereo=True)
    for a in gtp_mol.atoms:
        a.metadata["residue_name"] = "GTP"
        a.metadata["residue_number"] = 1
        a.metadata["chain_id"] = "B"

    ff = ForceField("amber14-all.xml", "implicit/gbn2.xml")
    gaff = GAFFTemplateGenerator(molecules=[gtp_mol])
    ff.registerTemplateGenerator(gaff.generator)

    rna = PDBFile(str(rna_pdb))
    modeller = Modeller(rna.topology, rna.positions)
    modeller.addHydrogens(ff)
    modeller.add(gtp_mol.to_topology().to_openmm(), gtp_mol.conformers[0].to_openmm())
    system = ff.createSystem(modeller.topology, nonbondedMethod=CutoffNonPeriodic,
                             nonbondedCutoff=1.0 * nanometer, constraints=HBonds)

    # restrain RNA backbone + ALL GTP heavy atoms; FREE the RNA base rings
    k = K_REST_KCAL * kilocalories_per_mole / angstrom ** 2
    force = CustomExternalForce("k_rest*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    force.addGlobalParameter("k_rest", k)
    for p in ("x0", "y0", "z0"):
        force.addPerParticleParameter(p)
    pos = modeller.positions
    n_rest = 0
    for atom in modeller.topology.atoms():
        if atom.element is not None and atom.element == elem.hydrogen:
            continue
        resn = atom.residue.name
        if resn in RNA_RESNAMES and atom.name not in BACKBONE:
            continue                     # free RNA base atoms
        p = pos[atom.index].value_in_unit(nanometer)
        force.addParticle(atom.index, [float(p[0]), float(p[1]), float(p[2])])
        n_rest += 1
    system.addForce(force)

    integrator = LangevinIntegrator(300 * kelvin, 1 / picosecond, 0.002 * picoseconds)
    try:
        sim = Simulation(modeller.topology, system, integrator, Platform.getPlatformByName("CPU"))
    except Exception:
        sim = Simulation(modeller.topology, system, integrator)
    sim.context.setPositions(modeller.positions)
    e0 = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(kilojoules_per_mole)
    sim.minimizeEnergy(maxIterations=max_iter)
    e1 = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(kilojoules_per_mole)

    final = sim.context.getState(getPositions=True).getPositions()
    tmp = Path(tempfile.NamedTemporaryFile(suffix=".pdb", delete=False).name)
    with open(tmp, "w") as fh:
        PDBFile.writeFile(modeller.topology, final, fh)
    with open(tmp) as fin, open(out_pdb, "w") as fout:
        for line in fin:
            if line.startswith(("ATOM", "HETATM")):
                el = line[76:78].strip(); nm = line[12:16].strip()
                if el == "H" or (not el and nm.startswith("H")):
                    continue
            fout.write(line)
    for p in (rna_pdb, gtp_pdb, tmp):
        try: p.unlink()
        except Exception: pass
    print(f"  restrained {n_rest} atoms (backbone+GTP)  E {e0:.0f} -> {e1:.0f} kJ/mol")
    return out_pdb


if __name__ == "__main__":
    relax(Path(sys.argv[1]), Path(sys.argv[2]),
          max_iter=int(sys.argv[3]) if len(sys.argv) > 3 else 1000)
