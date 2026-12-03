#!/usr/bin/env python3
"""NMN-aware OpenMM holo relaxation with BACKBONE-ONLY restraints.

Adapted from R2387 scripts/relax_holo_nad_bb.py for R2390 (NMN ligand = the nicotinamide
half of NAD+). Parametrizes NMN from its SMILES via GAFF (openmmforcefields + openff +
rdkit), builds an amber14 + GBN2 implicit-solvent system, restrains the RNA sugar-phosphate
BACKBONE (k=10) + ALL NMN atoms (soft k=3, holds the docked pose), and frees the RNA base
rings so the minimizer resolves the NMN<->RNA steric clashes (the gap from relaxing RNA-only
and re-attaching the raw ligand). The NMN shifts locally to declash but stays in its pocket.

Run in the openmm env:  mamba run -n nucleo_openmm python relax_holo_nmn_bb.py IN.pdb OUT.pdb [max_iter]
IN.pdb = RNA chain A (ATOM) + NMN chain B (HETATM, CCD names). OUT = heavy-atom relaxed complex.
"""
import sys, tempfile
from pathlib import Path
import numpy as np

NMN_SMILES = "NC(=O)c1ccc[n+](c1)[C@@H]2O[C@H](CO[P](O)(O)=O)[C@@H](O)[C@H]2O"
# Feed an ALREADY-CLEAN RNA (OpenMM-relaxed) + the raw NMN: restrain the RNA backbone HARD
# (keep its clean geometry / the RNA TS score) and the NMN softer (let it shift locally to
# declash against the held RNA, preserving the docked pose). Steric repulsion at the overlaps
# overrides the soft NMN restraint, so the ligand declashes without re-folding.
K_BB_KCAL = 10.0     # kcal/mol/A^2 -- hold the RNA sugar-phosphate BACKBONE (global fold)
K_LIG_KCAL = 3.0     # kcal/mol/A^2 -- soft NMN tether: lets the ligand escape deep overlaps
RNA_RESNAMES = {"A", "G", "C", "U"}
BACKBONE = {"P", "OP1", "OP2", "OP3", "O5'", "C5'", "C4'", "C3'", "O3'",
            "C2'", "C1'", "O4'", "O2'"}
LIG = "NMN"


def _split_strip(in_pdb):
    import gemmi
    s = gemmi.read_structure(str(in_pdb)); s.setup_entities()
    rna = gemmi.Structure(); rna.add_model(gemmi.Model("1"))
    lig = gemmi.Structure(); lig.add_model(gemmi.Model("1"))
    for chain in s[0]:
        rc = gemmi.Chain(chain.name); gc = gemmi.Chain(chain.name)
        for res in chain:
            (gc if res.name == LIG else rc).add_residue(res)
        if len(rc):
            first = rc[0]
            for i in range(len(first) - 1, -1, -1):
                if first[i].name in {"P", "OP1", "OP2", "OP3"}:
                    del first[i]
            rna[0].add_chain(rc)
        if len(gc):
            lig[0].add_chain(gc)
    rp = Path(tempfile.NamedTemporaryFile(suffix="_rna.pdb", delete=False).name)
    gp = Path(tempfile.NamedTemporaryFile(suffix="_nmn.pdb", delete=False).name)
    rna.write_pdb(str(rp)); lig.write_pdb(str(gp))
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

    rna_pdb, nmn_pdb = _split_strip(in_pdb)
    # ROBUST ligand prep: perceive bonds from the CLEAN 8HB8 NMN (good crystal geometry),
    # then transfer the predicted coordinates by atom name. Bond-perceiving from a distorted
    # predicted pose can throw rdkit valence errors.
    nmn_template = str(Path(__file__).resolve().parent.parent / "holo_relax" / "nmn_template.pdb")
    ref = Chem.MolFromPDBFile(nmn_template, removeHs=False, sanitize=False)
    ref = AllChem.AssignBondOrdersFromTemplate(Chem.MolFromSmiles(NMN_SMILES), ref)
    pred = {}
    for l in open(nmn_pdb):
        if l.startswith(("ATOM", "HETATM")):
            pred[l[12:16].strip()] = (float(l[30:38]), float(l[38:46]), float(l[46:54]))
    conf = ref.GetConformer()
    from rdkit.Geometry import Point3D
    for i, atom in enumerate(ref.GetAtoms()):
        nm = atom.GetPDBResidueInfo().GetName().strip()
        if nm in pred:
            conf.SetAtomPosition(i, Point3D(*pred[nm]))
    nmn_mol = Molecule.from_rdkit(ref, allow_undefined_stereo=True)
    for a in nmn_mol.atoms:
        a.metadata["residue_name"] = LIG
        a.metadata["residue_number"] = 1
        a.metadata["chain_id"] = "B"

    ff = ForceField("amber14-all.xml", "implicit/gbn2.xml")
    gaff = GAFFTemplateGenerator(molecules=[nmn_mol])
    ff.registerTemplateGenerator(gaff.generator)

    rna = PDBFile(str(rna_pdb))
    modeller = Modeller(rna.topology, rna.positions)
    modeller.addHydrogens(ff)
    modeller.add(nmn_mol.to_topology().to_openmm(), nmn_mol.conformers[0].to_openmm())
    system = ff.createSystem(modeller.topology, nonbondedMethod=CutoffNonPeriodic,
                             nonbondedCutoff=1.0 * nanometer, constraints=HBonds)

    def make_force(k_kcal, kname):
        k = k_kcal * kilocalories_per_mole / angstrom ** 2
        f = CustomExternalForce(f"{kname}*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
        f.addGlobalParameter(kname, k)
        for p in ("x0", "y0", "z0"):
            f.addPerParticleParameter(p)
        return f
    f_bb, f_lig = make_force(K_BB_KCAL, "k_bb"), make_force(K_LIG_KCAL, "k_lig")
    pos = modeller.positions
    n_bb = n_lig = 0
    for atom in modeller.topology.atoms():
        if atom.element is not None and atom.element == elem.hydrogen:
            continue
        p = pos[atom.index].value_in_unit(nanometer)
        coords = [float(p[0]), float(p[1]), float(p[2])]
        if atom.residue.name in RNA_RESNAMES:
            if atom.name not in BACKBONE:
                continue                 # FREE the RNA base rings (let them give way to declash)
            f_bb.addParticle(atom.index, coords); n_bb += 1
        else:
            f_lig.addParticle(atom.index, coords); n_lig += 1   # NMN soft tether
    system.addForce(f_bb); system.addForce(f_lig)
    n_rest = n_bb + n_lig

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
    for p in (rna_pdb, nmn_pdb, tmp):
        try: p.unlink()
        except Exception: pass
    print(f"  restrained {n_rest} atoms (backbone+NMN)  E {e0:.0f} -> {e1:.0f} kJ/mol")
    return out_pdb


if __name__ == "__main__":
    relax(Path(sys.argv[1]), Path(sys.argv[2]),
          max_iter=int(sys.argv[3]) if len(sys.argv) > 3 else 1000)
