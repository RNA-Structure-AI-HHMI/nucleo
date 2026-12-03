"""Restrained OpenMM refine: steer the U67/U204 uracil base onto its Cys137 SG.

Mirrors runner/_postprocess_openmm_worker.py (amber14-all + implicit/gbn2,
CutoffNonPeriodic 1 nm, LocalEnergyMinimizer, 5'-P stripped) but adds a
CustomCentroidBondForce pulling each aptamer base-ring centroid toward the
cognate Cys137 SG at a stacking distance, so the contact-driven proximity
becomes an actual base<->SG stack. Per-pick; preserves the HBD pose.

  group1 = U67 ring {N1,C2,N3,C4,C5,C6}  -> A:Cys137:SG   (arm1)
  group2 = U204 ring                     -> B:Cys137:SG   (arm2)
  E = 0.5*k_stack*(distance - d0)^2,  d0 ~ 0.37 nm

Two-stage min: (1) strong stack pull + light global positional restraint on
everything EXCEPT the two aptamer U's; (2) soften the stack restraint and
re-minimize to relieve any strain. Run in nucleo_openmm env.

Usage:
  python restrained_stack_refine.py --input pick.pdb --output out.pdb \
      [--k-stack 2000] [--d0 0.37] [--k-global 50] [--iter 500]
"""
from __future__ import annotations
import argparse, sys, tempfile
from pathlib import Path
import numpy as np

ARMS = [  # (rna_res, ring atoms, prot_chain, cys_res)
    (67, "C", "A"),
    (204, "C", "B"),
]
RING = ["N1", "C2", "N3", "C4", "C5", "C6"]
CYS_RES = 137


def _strip_5p(pdb_in: Path) -> Path:
    import gemmi
    s = gemmi.read_structure(str(pdb_in))
    for model in s:
        for chain in model:
            res = list(chain)
            if not res:
                continue
            first = res[0]
            for i in range(len(first) - 1, -1, -1):
                if first[i].name in {"P", "OP1", "OP2", "OP3"}:
                    del first[i]
    out = Path(tempfile.NamedTemporaryFile(suffix=".pdb", delete=False).name)
    s.write_pdb(str(out))
    return out


def _strip_h(pin: Path, pout: Path):
    with open(pin) as fi, open(pout, "w") as fo:
        for ln in fi:
            if ln.startswith(("ATOM", "HETATM")):
                an = ln[12:16].strip(); el = ln[76:78].strip() if len(ln) >= 78 else ""
                if el == "H" or (not el and an.startswith("H")):
                    continue
            fo.write(ln)


def refine(input_pdb, output_pdb, k_stack, d0, k_global, max_iter):
    from openmm import CustomExternalForce, CustomCentroidBondForce, LangevinIntegrator, Platform
    from openmm.app import ForceField, Modeller, PDBFile, Simulation, CutoffNonPeriodic
    from openmm.unit import kelvin, kilojoules_per_mole, nanometer, picoseconds, picosecond

    stripped = _strip_5p(Path(input_pdb))
    pdb = PDBFile(str(stripped))
    ff = ForceField("amber14-all.xml", "implicit/gbn2.xml")
    modeller = Modeller(pdb.topology, pdb.positions)
    modeller.addHydrogens(ff)
    system = ff.createSystem(modeller.topology, nonbondedMethod=CutoffNonPeriodic,
                             nonbondedCutoff=1.0 * nanometer, rigidWater=False)

    # index lookup
    def find(chain, resnum, name):
        for atom in modeller.topology.atoms():
            if atom.residue.chain.id == chain and int(atom.residue.id) == resnum and atom.name == name:
                return atom.index
        return None

    # build the stacking restraints
    stack = CustomCentroidBondForce(2, "0.5*k_stack*(distance(g1,g2)-d0)^2")
    stack.addGlobalParameter("k_stack", k_stack)
    stack.addGlobalParameter("d0", d0)
    moving_res = set()
    n_added = 0
    for rna_res, rna_chain, cys_chain in ARMS:
        ring_idx = [find(rna_chain, rna_res, a) for a in RING]
        ring_idx = [i for i in ring_idx if i is not None]
        sg = find(cys_chain, CYS_RES, "SG")
        if len(ring_idx) < 4 or sg is None:
            print(f"[warn] missing atoms for arm {rna_chain}:{rna_res}<->{cys_chain}:{CYS_RES}", file=sys.stderr)
            continue
        g1 = stack.addGroup(ring_idx)
        g2 = stack.addGroup([sg])
        stack.addBond([g1, g2], [])
        moving_res.add((rna_chain, rna_res))
        n_added += 1
    if n_added == 0:
        raise RuntimeError("no stacking restraints could be built")
    system.addForce(stack)

    # light global positional restraint on every heavy atom EXCEPT the moving U's
    if k_global > 0:
        ext = CustomExternalForce("k_g*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
        ext.addGlobalParameter("k_g", k_global * kilojoules_per_mole / nanometer ** 2)
        for p in ("x0", "y0", "z0"):
            ext.addPerParticleParameter(p)
        pos = modeller.positions
        for atom in modeller.topology.atoms():
            if atom.element is not None and atom.element.symbol == "H":
                continue
            if (atom.residue.chain.id, int(atom.residue.id)) in moving_res:
                continue
            pp = pos[atom.index]
            ext.addParticle(atom.index, [pp.x, pp.y, pp.z])
        system.addForce(ext)

    integ = LangevinIntegrator(300 * kelvin, 1 / picosecond, 0.002 * picoseconds)
    try:
        sim = Simulation(modeller.topology, system, integ, Platform.getPlatformByName("CPU"))
    except Exception:
        sim = Simulation(modeller.topology, system, integ)
    sim.context.setPositions(modeller.positions)

    # stage 1: strong pull
    sim.minimizeEnergy(tolerance=10.0 * kilojoules_per_mole / nanometer, maxIterations=max_iter)
    # stage 2: soften the stack restraint, relax strain
    sim.context.setParameter("k_stack", k_stack * 0.1)
    sim.minimizeEnergy(tolerance=10.0 * kilojoules_per_mole / nanometer, maxIterations=max_iter)

    state = sim.context.getState(getPositions=True)
    tmp = Path(tempfile.NamedTemporaryFile(suffix=".pdb", delete=False).name)
    with open(tmp, "w") as fh:
        PDBFile.writeFile(modeller.topology, state.getPositions(), fh, keepIds=True)
    _strip_h(tmp, Path(output_pdb))
    for p in (tmp, stripped):
        try:
            p.unlink()
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--k-stack", type=float, default=2000.0)
    ap.add_argument("--d0", type=float, default=0.37)
    ap.add_argument("--k-global", type=float, default=50.0)
    ap.add_argument("--iter", type=int, default=500)
    a = ap.parse_args()
    try:
        refine(a.input, a.output, a.k_stack, a.d0, a.k_global, a.iter)
    except Exception as e:
        print(f"FAILED: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
