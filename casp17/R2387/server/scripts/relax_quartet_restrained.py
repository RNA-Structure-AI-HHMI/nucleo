"""Quartet-preserving OpenMM relax (apo or holo) for R2387 v2.

The unrestrained / backbone-only relax breaks the expert-flagged non-canonical core
tetrad U8.G15.A19.A38 (the weak tertiary G15.A19 / U8.A38 H-bonds give way to amber14's
local optimization). This restrains the FOUR quartet residues' heavy atoms STRONGLY
(k_q, stiff but yielding so any minor internal overlap can still relieve) while letting
the rest of the RNA relax to clear clashes. For holo inputs the NAD+ is GAFF-parametrized
and soft-restrained (k_lig) so it declashes against the held RNA while keeping the pose.

Precondition (verified separately): the quartet must be internally clash-free, else the
restraint locks a clash. k_q is stiff-but-finite so a small residual overlap (e.g. a
slightly-tight H-bond) still relaxes.

Usage (openmm env):  python relax_quartet_restrained.py IN.pdb OUT.pdb [max_iter]
IN = RNA chain A (ATOM) [+ NAD chain B HETATM, CCD names]. OUT = relaxed complex (heavy atoms).
"""
import sys, tempfile
from pathlib import Path

NAD_SMILES = "NC(=O)c1ccc[n+](c1)[C@@H]2O[C@H](CO[P]([O-])(=O)O[P@](O)(=O)OC[C@H]3O[C@H]([C@H](O)[C@@H]3O)n4cnc5c(N)ncnc45)[C@@H](O)[C@H]2O"
QUARTET = {8, 15, 19, 38}     # R2387 core tetrad residues -- held rigid
K_Q_KCAL = 200.0              # quartet heavy atoms: stiff-but-yielding (preserve H-bond network)
K_BB_KCAL = 10.0             # non-quartet sugar-phosphate backbone: hold global fold
K_LIG_KCAL = 3.0            # NAD soft tether: lets the ligand escape deep overlaps
RNA_RESNAMES = {"A", "G", "C", "U"}
BACKBONE = {"P", "OP1", "OP2", "OP3", "O5'", "C5'", "C4'", "C3'", "O3'",
            "C2'", "C1'", "O4'", "O2'"}
LIG = "NAD"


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
    rna.write_pdb(str(rp))
    if len(lig[0]):
        gp = Path(tempfile.NamedTemporaryFile(suffix="_nad.pdb", delete=False).name)
        lig.write_pdb(str(gp)); return rp, gp
    return rp, None


def _nad_molecule(nad_pdb):
    from openff.toolkit import Molecule
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Geometry import Point3D
    nad_template = str(Path(__file__).resolve().parent.parent / "holo_relax" / "nad_template.pdb")
    ref = Chem.MolFromPDBFile(nad_template, removeHs=False, sanitize=False)
    ref = AllChem.AssignBondOrdersFromTemplate(Chem.MolFromSmiles(NAD_SMILES), ref)
    pred = {}
    for l in open(nad_pdb):
        if l.startswith(("ATOM", "HETATM")):
            pred[l[12:16].strip()] = (float(l[30:38]), float(l[38:46]), float(l[46:54]))
    conf = ref.GetConformer()
    for i, atom in enumerate(ref.GetAtoms()):
        nm = atom.GetPDBResidueInfo().GetName().strip()
        if nm in pred:
            conf.SetAtomPosition(i, Point3D(*pred[nm]))
    mol = Molecule.from_rdkit(ref, allow_undefined_stereo=True)
    for a in mol.atoms:
        a.metadata["residue_name"] = LIG
        a.metadata["residue_number"] = 1
        a.metadata["chain_id"] = "B"
    return mol


def relax(in_pdb, out_pdb, max_iter=3000):
    from openmm.app import (ForceField, Modeller, PDBFile, Simulation,
                            CutoffNonPeriodic, HBonds, element as elem)
    from openmm import CustomExternalForce, LangevinIntegrator, Platform
    from openmm.unit import (kelvin, kilojoules_per_mole, kilocalories_per_mole,
                             nanometer, angstrom, picosecond, picoseconds)

    rna_pdb, nad_pdb = _split_strip(in_pdb)
    ff = ForceField("amber14-all.xml", "implicit/gbn2.xml")
    nad_mol = None
    if nad_pdb is not None:
        from openmmforcefields.generators import GAFFTemplateGenerator
        nad_mol = _nad_molecule(nad_pdb)
        ff.registerTemplateGenerator(GAFFTemplateGenerator(molecules=[nad_mol]).generator)

    rna = PDBFile(str(rna_pdb))
    modeller = Modeller(rna.topology, rna.positions)
    modeller.addHydrogens(ff)
    if nad_mol is not None:
        modeller.add(nad_mol.to_topology().to_openmm(), nad_mol.conformers[0].to_openmm())
    system = ff.createSystem(modeller.topology, nonbondedMethod=CutoffNonPeriodic,
                             nonbondedCutoff=1.0 * nanometer, constraints=HBonds)

    def make_force(k_kcal, kname):
        k = k_kcal * kilocalories_per_mole / angstrom ** 2
        f = CustomExternalForce(f"{kname}*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
        f.addGlobalParameter(kname, k)
        for p in ("x0", "y0", "z0"):
            f.addPerParticleParameter(p)
        return f
    f_q, f_bb, f_lig = (make_force(K_Q_KCAL, "k_q"), make_force(K_BB_KCAL, "k_bb"),
                        make_force(K_LIG_KCAL, "k_lig"))
    pos = modeller.positions
    n_q = n_bb = n_lig = 0
    for atom in modeller.topology.atoms():
        if atom.element is not None and atom.element == elem.hydrogen:
            continue
        p = pos[atom.index].value_in_unit(nanometer)
        coords = [float(p[0]), float(p[1]), float(p[2])]
        if atom.residue.name in RNA_RESNAMES:
            try:
                rid = int(atom.residue.id)
            except (TypeError, ValueError):
                rid = -1
            if rid in QUARTET:
                f_q.addParticle(atom.index, coords); n_q += 1       # hold the tetrad
            elif atom.name in BACKBONE:
                f_bb.addParticle(atom.index, coords); n_bb += 1     # hold global fold
            # else: free non-quartet base ring (relax to declash)
        else:
            f_lig.addParticle(atom.index, coords); n_lig += 1       # NAD soft tether
    for f in (f_q, f_bb, f_lig):
        system.addForce(f)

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
    for p in (rna_pdb, nad_pdb, tmp):
        try:
            if p: p.unlink()
        except Exception:
            pass
    print(f"  quartet={n_q} backbone={n_bb} nad={n_lig}  E {e0:.0f} -> {e1:.0f} kJ/mol "
          f"({'holo' if nad_mol is not None else 'apo'})")
    return out_pdb


if __name__ == "__main__":
    relax(Path(sys.argv[1]), Path(sys.argv[2]),
          max_iter=int(sys.argv[3]) if len(sys.argv) > 3 else 3000)
