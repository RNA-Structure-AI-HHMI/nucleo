#!/usr/bin/env python
"""CRIT-B model construction, step 2: close the 151-156 backbone around the grafted A152/A153.

Restrained OpenMM minimisation (amber14-all + implicit/gbn2, CutoffNonPeriodic 1.0 nm), in which
  - EVERY atom outside residues A:151-156 has mass 0            -> P4 receptor and the whole
    scaffold (RNA + protein) are literally immovable;
  - A152 (minus its 5'-phosphate) and A153 are harmonically restrained to the donor-derived
    coordinates with a strong force constant                     -> the grafted motif is held;
  - A151, A154, A155, A156 and A152's P/OP1/OP2/O5' are free    -> the chain closes.

Run inside nucleo_openmm (openmm + pdbfixer are not in nucleo).
"""
import argparse, os, sys, json
import numpy as np

MOBILE_RES = (151, 152, 153, 154, 155, 156)
FREE_ALL = (151, 154, 155, 156)
PHOS = ("P", "OP1", "OP2", "OP3", "O5'")


def parse_pdb(path):
    """ordered list of (chain, resid, resname, atomname, xyz, raw_line)"""
    rec = []
    for l in open(path):
        if l.startswith("ATOM"):
            rec.append((l[21], int(l[22:26]), l[17:20].strip(), l[12:16].strip(),
                        np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])]), l))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--k", type=float, default=418400.0,  # kJ/mol/nm^2 == 100 kcal/mol/A^2
                    help="restraint force constant on the grafted A152/A153 atoms")
    ap.add_argument("--iter", type=int, default=3000)
    a = ap.parse_args()

    from openmm import CustomExternalForce, LangevinIntegrator, Platform
    from openmm.app import ForceField, Modeller, PDBFile, Simulation, CutoffNonPeriodic
    from openmm.unit import kelvin, kilojoules_per_mole, nanometer, picoseconds, picosecond, angstrom

    src = parse_pdb(a.input)

    # --- strip the 5'-phosphate of RNA residue 1 (amber14 has no 5'-phosphate template) ---
    tmp = a.output + ".in.pdb"
    stripped = []
    with open(tmp, "w") as fh:
        for l in open(a.input):
            if l.startswith("ATOM") and l[21] == "A" and int(l[22:26]) == 1 and \
               l[12:16].strip() in ("P", "OP1", "OP2", "OP3"):
                stripped.append(l)
                continue
            fh.write(l)
    print(f"[prep] stripped {len(stripped)} 5'-phosphate atoms of A/1 for the force field")

    pdb = PDBFile(tmp)
    ff = ForceField("amber14-all.xml", "implicit/gbn2.xml")
    mod = Modeller(pdb.topology, pdb.positions)
    mod.addHydrogens(ff)
    system = ff.createSystem(mod.topology, nonbondedMethod=CutoffNonPeriodic,
                             nonbondedCutoff=1.0 * nanometer, rigidWater=False,
                             constraints=None)

    # --- classify every particle ---
    def mobile(atom):
        r = atom.residue
        if r.chain.id != "A":
            return False
        try:
            n = int(r.id)
        except ValueError:
            return False
        if n in FREE_ALL:
            return True
        if n == 152 and atom.name in PHOS:
            return True
        if n in (152, 153):
            return True          # restrained but mobile
        return False

    def restrained(atom):
        r = atom.residue
        if r.chain.id != "A":
            return False
        try:
            n = int(r.id)
        except ValueError:
            return False
        if n == 153:
            return True
        if n == 152 and atom.name not in PHOS:
            return True
        return False

    n_frozen = n_free = n_rest = 0
    force = CustomExternalForce("k_rest*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    force.addGlobalParameter("k_rest", a.k * kilojoules_per_mole / nanometer ** 2)
    for p in ("x0", "y0", "z0"):
        force.addPerParticleParameter(p)
    pos = mod.positions
    for atom in mod.topology.atoms():
        if not mobile(atom):
            system.setParticleMass(atom.index, 0.0)
            n_frozen += 1
            continue
        if restrained(atom) and atom.element is not None and atom.element.symbol != "H":
            v = pos[atom.index]
            force.addParticle(atom.index, [v.x, v.y, v.z])
            n_rest += 1
        n_free += 1
    system.addForce(force)
    print(f"[system] {n_frozen} frozen, {n_free} mobile ({n_rest} of them restrained to the graft)")

    # --- chirality guards on every mobile ribose stereocentre ---
    # amber has no improper at the sugar carbons, so a violent minimisation CAN invert C1'
    # (observed: A154 flipped its base to the wrong ribose face in the unguarded run).
    from openmm import CustomTorsionForce
    chir = CustomTorsionForce("0.5*kchi*dt^2; dt=min(abs(theta-theta0), 6.2831853-abs(theta-theta0))")
    chir.addGlobalParameter("kchi", 2000.0 * kilojoules_per_mole)
    chir.addPerTorsionParameter("theta0")
    idx = {}
    for atom in mod.topology.atoms():
        r = atom.residue
        if r.chain.id == "A" and r.id.isdigit() and int(r.id) in MOBILE_RES:
            idx[(int(r.id), atom.name)] = atom.index
    P0 = np.array([[v.x, v.y, v.z] for v in mod.positions])

    def dihedral(p0, p1, p2, p3):
        b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
        b1 /= np.linalg.norm(b1)
        v = b0 - np.dot(b0, b1) * b1
        w = b2 - np.dot(b2, b1) * b1
        return np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w))

    n_chir = 0
    for rr in MOBILE_RES:
        rn = next((x[2] for x in src if x[0] == "A" and x[1] == rr), "A")
        glyco = "N9" if rn in ("A", "G") else "N1"
        for quad in [("O4'", "C2'", "C1'", glyco), ("C1'", "C3'", "C2'", "O2'"),
                     ("C2'", "C4'", "C3'", "O3'"), ("C3'", "O4'", "C4'", "C5'")]:
            if all((rr, q) in idx for q in quad):
                a0, a1, a2, a3 = (idx[(rr, q)] for q in quad)
                th = dihedral(P0[a0], P0[a1], P0[a2], P0[a3])
                chir.addTorsion(a0, a1, a2, a3, [float(th)])
                n_chir += 1
    system.addForce(chir)
    print(f"[system] {n_chir} chirality-guard impropers on residues {MOBILE_RES}")

    integ = LangevinIntegrator(300 * kelvin, 1 / picosecond, 0.002 * picoseconds)
    try:
        sim = Simulation(mod.topology, system, integ, Platform.getPlatformByName("CPU"))
    except Exception:
        sim = Simulation(mod.topology, system, integ)
    sim.context.setPositions(mod.positions)
    e0 = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(kilojoules_per_mole)
    print(f"[min] E_initial = {e0:.1f} kJ/mol")
    sim.minimizeEnergy(tolerance=1.0 * kilojoules_per_mole / nanometer, maxIterations=a.iter)
    st = sim.context.getState(getEnergy=True, getPositions=True)
    e1 = st.getPotentialEnergy().value_in_unit(kilojoules_per_mole)
    print(f"[min] E_final   = {e1:.1f} kJ/mol")

    newpos = {}
    P = st.getPositions(asNumpy=True).value_in_unit(angstrom)
    for atom in mod.topology.atoms():
        if atom.element is not None and atom.element.symbol == "H":
            continue
        newpos[(atom.residue.chain.id, int(atom.residue.id), atom.name)] = P[atom.index]

    # --- write: mobile atoms from the minimiser, everything else byte-identical to the input ---
    nupd = 0
    with open(a.output, "w") as fh:
        for l in open(a.input):
            if l.startswith("ATOM"):
                c, r, n = l[21], int(l[22:26]), l[12:16].strip()
                if c == "A" and r in MOBILE_RES and (c, r, n) in newpos:
                    x, y, z = newpos[(c, r, n)]
                    l = f"{l[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{l[54:]}"
                    nupd += 1
            fh.write(l)
    os.remove(tmp)
    print(f"[write] {a.output}  ({nupd} mobile-atom coords updated)")


if __name__ == "__main__":
    main()
