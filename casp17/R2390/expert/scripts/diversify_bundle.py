#!/usr/bin/env python3
"""Generate locally-diverse R2390 holo variants for a 5-model CASP bundle.

The model cannot sample connected R2390 natively (v39 TTT proved 25/25 broken), so we
diversify AROUND the one engineered clean structure (FINAL_v2). For each seed:
  - CORE heavy atoms (P1 / PK / triplex / pocket base pairs) are hard-restrained (k=100)
    at their FINAL_v2 positions -> every artifact + the binding site stays rigid.
  - NMN is softly tethered (k=3) -> ligand pose held, free to declash locally.
  - FREE residues (loops + connectors + tail) get Gaussian noise (sigma) then NO restraint
    -> the minimizer settles them into a slightly different clean local minimum.
FF bond force + the CORE anchors keep the chain connected. Output = clean diverse variant.

Run:  mamba run -n nucleo python diversify_bundle.py IN.pdb OUT.pdb SEED [sigma_A]
"""
import sys, tempfile
from pathlib import Path
import numpy as np

NMN_SMILES = "NC(=O)c1ccc[n+](c1)[C@@H]2O[C@H](CO[P](O)(O)=O)[C@@H](O)[C@H]2O"
K_CORE_KCAL = 100.0   # hard-hold artifact + pocket heavy atoms (rigid fold/pairs/site)
K_LIG_KCAL = 3.0      # soft NMN tether
RNA_RESNAMES = {"A", "G", "C", "U"}
LIG = "NMN"

# residues that define correctness -- held rigid
P1     = {2,3,4,5,6, 15,16,17,18,19,20}
PK     = {11,12,13, 32,33,34}
TRIPLEX= {2,5,18, 24,27,28}
POCKET = {5,6,15,16,29}
CORE   = P1 | PK | TRIPLEX | POCKET
# free to diversify: loops + connectors + tail (all 34 minus CORE)
FREE   = set(range(1,35)) - CORE   # {1,7,8,9,10,14,21,22,23,25,26,30,31}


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


def noise_free_residues(rna_pdb, seed, sigma):
    """Add Gaussian noise (sigma A) to heavy atoms of FREE residues; rewrite in place."""
    rng = np.random.default_rng(seed)
    lines = open(rna_pdb).read().splitlines()
    out = []
    for l in lines:
        if l.startswith(("ATOM", "HETATM")):
            resid = int(l[22:26])
            nm = l[12:16].strip()
            if resid in FREE and not nm.startswith("H"):
                x = float(l[30:38]) + rng.normal(0, sigma)
                y = float(l[38:46]) + rng.normal(0, sigma)
                z = float(l[46:54]) + rng.normal(0, sigma)
                l = f"{l[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{l[54:]}"
        out.append(l)
    open(rna_pdb, "w").write("\n".join(out) + "\n")


def relax(in_pdb, out_pdb, seed, sigma, max_iter=2000):
    from openmm.app import (ForceField, Modeller, PDBFile, Simulation,
                            CutoffNonPeriodic, HBonds, element as elem)
    from openmm import CustomExternalForce, LangevinIntegrator, Platform
    from openmm.unit import (kelvin, kilojoules_per_mole, kilocalories_per_mole,
                             nanometer, angstrom, picoseconds, picosecond)
    from openmmforcefields.generators import GAFFTemplateGenerator
    from openff.toolkit import Molecule
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Geometry import Point3D

    rna_pdb, nmn_pdb = _split_strip(in_pdb)
    noise_free_residues(rna_pdb, seed, sigma)

    nmn_template = str(Path(__file__).resolve().parent.parent / "holo_relax" / "nmn_template.pdb")
    # FINAL_v2's NMN has GAFF-scrambled atom names but PRESERVES CCD atom order.
    # Remap the split NMN's names to CCD (by order) so the coord-transfer below matches.
    ccd_names = [l[12:16] for l in open(nmn_template) if l.startswith(("ATOM", "HETATM"))]
    nmn_lines = [l for l in open(nmn_pdb) if l.startswith(("ATOM", "HETATM"))]
    assert len(ccd_names) == len(nmn_lines), f"NMN atom count {len(nmn_lines)} vs template {len(ccd_names)}"
    with open(nmn_pdb, "w") as fh:
        for cn, l in zip(ccd_names, nmn_lines):
            fh.write(f"{l[:12]}{cn}{l[16:]}")
    ref = Chem.MolFromPDBFile(nmn_template, removeHs=False, sanitize=False)
    ref = AllChem.AssignBondOrdersFromTemplate(Chem.MolFromSmiles(NMN_SMILES), ref)
    pred = {}
    for l in open(nmn_pdb):
        if l.startswith(("ATOM", "HETATM")):
            pred[l[12:16].strip()] = (float(l[30:38]), float(l[38:46]), float(l[46:54]))
    conf = ref.GetConformer()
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
    f_core, f_lig = make_force(K_CORE_KCAL, "k_core"), make_force(K_LIG_KCAL, "k_lig")
    pos = modeller.positions
    n_core = n_lig = 0
    for atom in modeller.topology.atoms():
        if atom.element is not None and atom.element == elem.hydrogen:
            continue
        p = pos[atom.index].value_in_unit(nanometer)
        coords = [float(p[0]), float(p[1]), float(p[2])]
        if atom.residue.name in RNA_RESNAMES:
            resid = atom.residue.id if isinstance(atom.residue.id, int) else int(atom.residue.id)
            if resid in CORE:
                f_core.addParticle(atom.index, coords); n_core += 1
            # FREE residues: no restraint -> settle to a nearby clean minimum
        else:
            f_lig.addParticle(atom.index, coords); n_lig += 1
    system.addForce(f_core); system.addForce(f_lig)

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
    print(f"  seed {seed} sigma {sigma}: restrained {n_core} core + {n_lig} NMN  E {e0:.0f} -> {e1:.0f} kJ/mol")
    return out_pdb


if __name__ == "__main__":
    relax(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]),
          float(sys.argv[4]) if len(sys.argv) > 4 else 0.6)
