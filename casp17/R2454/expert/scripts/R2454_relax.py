#!/usr/bin/env python3
"""Diagonal-restrained relax for R2454, and the release test.

QUESTION THIS ANSWERS: our models' 3'-outer tetrad channel is 4.06-4.66 A across the
O6...O6 diagonal, against a deposited reference of 3.53 +- 0.11 A. Can a force field be
made to hold it closed, or does it spring back the way R2390's base buckle did (0 -> 50 deg
under free settling)? If it springs back, ITT faces the same fight and we need to know
BEFORE building supervision targets.

Protocol
  stage A  restrained minimisation -- flat-bottom restraints on
             * the 24 cyclic Hoogsteen donor-acceptor distances (reference window)
             * the 2 cross-tetrad O6...O6 diagonals of EVERY layer (reference window)
           A flat bottom, not a pin: the minimiser may move freely inside the deposited
           range and is only penalised outside it.
  stage B  RELEASE -- unrestrained minimisation from stage A's output.
           This is the real test. Geometry that only exists while restrained is not a
           structure, it is a restraint artifact.

The 5'-phosphate (P/OP1/OP2/OP3 of residue 1) is stripped before parameterisation --
amber's 5'-terminal template has no phosphate -- and transplanted back afterwards by
superposing residue 1, so the output keeps the atoms CASP requires.
"""
from __future__ import annotations
import argparse, json, os, sys, tempfile
import numpy as np
import gemmi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import R2454_g4 as G

FIVE_P = ("P", "OP1", "OP2", "OP3")

# Reference windows, measured over the 60 deposited BCL2Q NMR frames.
# Diagonals are per LAYER because the reference stack tapers; a single window would
# either forbid the wide 5' face or permit a wide 3' face.
DIAG_WINDOW = {0: (4.70, 5.21), 1: (4.09, 4.72), 2: (3.31, 3.81)}   # observed min/max
HB_WINDOW = (2.73, 3.40)                                            # observed min .. cutoff


def strip_5p(inp, out):
    st = gemmi.read_structure(str(inp)); st.setup_entities()
    kept = {}
    r1 = st[0][0][0]
    for a in list(r1):
        if a.name in FIVE_P:
            kept[a.name] = np.array([a.pos.x, a.pos.y, a.pos.z])
    for nm in FIVE_P:
        while True:
            a = r1.find_atom(nm, "*")
            if a is None:
                break
            r1.remove_atom(nm, "*", gemmi.Element("X"))
    st.setup_entities()
    st.write_pdb(str(out))
    return kept


def restore_5p(pdb, kept, ref_pdb):
    """Put the 5'-phosphate back by rigid-superposing residue 1's surviving atoms."""
    if not kept:
        return
    st = gemmi.read_structure(str(pdb)); st.setup_entities()
    ref = gemmi.read_structure(str(ref_pdb)); ref.setup_entities()
    r_new, r_ref = st[0][0][0], ref[0][0][0]
    common = [a.name for a in r_new if r_ref.find_atom(a.name, "*") is not None
              and a.name not in FIVE_P]
    P = np.array([[(r_ref.find_atom(n, "*")).pos.x, (r_ref.find_atom(n, "*")).pos.y,
                   (r_ref.find_atom(n, "*")).pos.z] for n in common])
    Q = np.array([[(r_new.find_atom(n, "*")).pos.x, (r_new.find_atom(n, "*")).pos.y,
                   (r_new.find_atom(n, "*")).pos.z] for n in common])
    pc, qc = P.mean(0), Q.mean(0)
    V, S, W = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(V @ W))
    R = V @ np.diag([1, 1, d]) @ W
    for nm, xyz in kept.items():
        v = (xyz - pc) @ R + qc
        at = gemmi.Atom(); at.name = nm; at.element = gemmi.Element("P" if nm == "P" else "O")
        at.pos = gemmi.Position(*map(float, v)); at.b_iso = r_new[0].b_iso
        r_new.add_atom(at)
    st.write_pdb(str(pdb))


def restraint_specs(chain):
    """(atom-pair, lo, hi) triples in 1-based residue / atom-name form."""
    out = []
    for li, tet in enumerate(G.REGISTER):
        n, cyc, _ = G.count_hoogsteen(chain, tet)
        for k in range(4):
            i, j = cyc[k], cyc[(k + 1) % 4]
            out.append(((i, "N1"), (j, "O6"), *HB_WINDOW))
            out.append(((i, "N2"), (j, "N7"), *HB_WINDOW))
        lo, hi = DIAG_WINDOW[li]
        out.append(((cyc[0], "O6"), (cyc[2], "O6"), lo, hi))
        out.append(((cyc[1], "O6"), (cyc[3], "O6"), lo, hi))
    return out


def minimise(inp, out, specs=None, k=2000.0, iters=500, freeze_res=None,
             chiral_guard=True, chiral_k=1.0e9, freeze_atoms=None):
    """amber14-all + implicit/gbn2, CutoffNonPeriodic 1.0 nm, CAPPED iterations.

    All three matter. An earlier version of this probe used vacuum electrostatics with
    NoCutoff and minimised to convergence; the quadruplex exploded (tetrad areas 531 A^2,
    1/24 Hoogsteen) even with no restraints at all. A G4 has four O6 carbonyls pointing
    into a channel that is physically occupied by K+; with no ions AND no dielectric
    screening on a -21 chain, the only thing the minimiser can do is blow the channel
    open. The deployment recipe (runner/_postprocess_openmm_worker.py) uses gbn2 implicit
    solvent and stops at 100-500 iterations, which is what makes it stable.
    """
    from openmm import app, unit, CustomBondForce, LangevinIntegrator, Platform
    from openmm.unit import nanometer, kelvin, picosecond, picoseconds
    pdb = app.PDBFile(str(inp))
    ff = app.ForceField("amber14-all.xml", "implicit/gbn2.xml")
    mod = app.Modeller(pdb.topology, pdb.positions)
    mod.addHydrogens(ff)
    system = ff.createSystem(mod.topology, nonbondedMethod=app.CutoffNonPeriodic,
                             nonbondedCutoff=1.0 * nanometer, rigidWater=False)
    if freeze_atoms:
        # Atom-level freezing. Pinning base + C1' + O4' of a grafted syn residue fixes the
        # glycosidic torsion chi (= O4'-C1'-N9-C4) and the tetrad H-bond geometry, while
        # leaving C2'/C3'/C5'/O3'/P free so the amber bond force can pull a stretched
        # O3'(i)-P(i+1) linkage shut. Freezing the WHOLE residue would make the break
        # unclosable; freezing nothing lets the syn flip relax straight back to anti.
        nfa = 0
        for res in mod.topology.residues():
            rn = res.index + 1
            for at in res.atoms():
                if (rn, at.name) in freeze_atoms:
                    system.setParticleMass(at.index, 0.0); nfa += 1
        print(f"    froze {nfa} individual atoms", flush=True)

    if freeze_res:
        # Zero mass == immovable in OpenMM. Freezing the core outright (rather than
        # restraining it) is the right tool here: the raw predictions already carry a
        # reference-quality core, and every severe clash is a LOOP residue driven into
        # core backbone. Relaxing the whole molecule spends the good geometry to fix the
        # bad geometry. Frozen atoms also cannot be pushed open by the missing-K+ O6
        # repulsion that a no-ion force field sees down the channel.
        nfr = 0
        for res in mod.topology.residues():
            if (res.index + 1) in freeze_res:
                for at in res.atoms():
                    system.setParticleMass(at.index, 0.0)
                    nfr += 1
        print(f"    froze {nfr} atoms in {len(freeze_res)} residues", flush=True)

    if chiral_guard:
        # Preserve ribose stereochemistry explicitly.
        #
        # amber maintains the four ribose stereocentres through ring geometry alone --
        # there is no improper torsion pinning them -- so a minimiser resolving a SEVERE
        # overlap can push a centre through planarity and invert it. Observed here: the
        # core-frozen loop relax flipped A6's C1' ANOMERIC centre (chiral volume -2.36,
        # i.e. an alpha-anomer) while clearing a 1.5 A clash against G2/G3 backbone. The
        # same failure previously reached a shipped R2453 file undetected.
        #
        # Flat-bottom on the SIGNED chiral volume: zero penalty while the centre keeps its
        # handedness and a sane magnitude, harmonic as it collapses toward planarity.
        from openmm import CustomCompoundBondForce
        vol = ("((x2-x1)*((y3-y1)*(z4-z1)-(z3-z1)*(y4-y1))"
               " - (y2-y1)*((x3-x1)*(z4-z1)-(z3-z1)*(x4-x1))"
               " + (z2-z1)*((x3-x1)*(y4-y1)-(y3-y1)*(x4-x1)))")
        cf = CustomCompoundBondForce(4, f"kchi*step(vmin - s*{vol})*(vmin - s*{vol})^2")
        cf.addPerBondParameter("s"); cf.addPerBondParameter("vmin")
        cf.addGlobalParameter("kchi", chiral_k)
        pos = np.array([[v.x, v.y, v.z] for v in mod.positions])
        byres = {}
        for res in mod.topology.residues():
            byres[res.index + 1] = {at.name: at.index for at in res.atoms()}
        nch = 0
        for rnum, amap in byres.items():
            if freeze_res and rnum in freeze_res:
                continue
            glyco = "N9" if any(n in amap for n in ("N9",)) else "N1"
            for centre, (subs, sign) in G.CHIRAL.items():
                names = [glyco if x == "GLYCO" else x for x in subs]
                if centre not in amap or any(n not in amap for n in names):
                    continue
                idx = [amap[centre]] + [amap[n] for n in names]
                p = pos[idx]
                v = float(np.dot(np.cross(p[1] - p[0], p[2] - p[0]), p[3] - p[0]))
                s0 = 1.0 if v > 0 else -1.0
                cf.addBond(idx, [s0, min(abs(v) * 0.5, 1.0e-3)])
                nch += 1
        system.addForce(cf)
        print(f"    {nch} chiral-volume guards on mobile residues", flush=True)

    if specs:
        # index by (1-based residue, atom name)
        idx = {}
        for res in mod.topology.residues():
            for at in res.atoms():
                idx[(res.index + 1, at.name)] = at.index
        force = CustomBondForce("k*(step(lo-r)*(r-lo)^2 + step(r-hi)*(r-hi)^2)")
        force.addPerBondParameter("lo"); force.addPerBondParameter("hi")
        force.addGlobalParameter("k", k * unit.kilojoule_per_mole / unit.nanometer**2)
        added = 0
        for (ri, an), (rj, bn), lo, hi in specs:
            a, b = idx.get((ri, an)), idx.get((rj, bn))
            if a is None or b is None:
                continue
            force.addBond(a, b, [lo * 0.1, hi * 0.1])     # A -> nm
            added += 1
        system.addForce(force)
        print(f"    {added}/{len(specs)} restraints applied", flush=True)
    integ = LangevinIntegrator(300 * kelvin, 1 / picosecond, 0.002 * picoseconds)
    sim = app.Simulation(mod.topology, system, integ,
                         Platform.getPlatformByName("CPU"))
    sim.context.setPositions(mod.positions)
    sim.minimizeEnergy(tolerance=10.0 * unit.kilojoule_per_mole / nanometer,
                       maxIterations=iters)
    pos = sim.context.getState(getPositions=True).getPositions()
    with open(out, "w") as fh:
        app.PDBFile.writeFile(mod.topology, pos, fh, keepIds=True)
    # drop hydrogens for downstream measurement
    st = gemmi.read_structure(str(out)); st.setup_entities(); st.remove_hydrogens()
    st.write_pdb(str(out))


def measure(path, label):
    ch, _ = G.load_chain(path)
    stack = G.stack_geometry(ch)
    diag = []
    for tet in G.REGISTER:
        n, cyc, _ = G.count_hoogsteen(ch, tet)
        o6 = [G._atom(G._res(ch, r), "O6") for r in cyc]
        diag.append(float((np.linalg.norm(o6[0] - o6[2]) + np.linalg.norm(o6[1] - o6[3])) / 2))
    hb = G.register_check(ch)
    print(f"  {label:24s} HB {hb['total']}/24  areas "
          f"{'/'.join(f'{a:.1f}' for a in stack['areas'])}  taper {stack['taper_L1_L3']:5.2f}  "
          f"diag {'/'.join(f'{d:.2f}' for d in diag)}")
    return dict(label=label, hb=hb["total"], areas=stack["areas"],
                taper=stack["taper_L1_L3"], diag=diag)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("input"); ap.add_argument("--outdir", required=True)
    ap.add_argument("--k", type=float, default=2000.0)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    base = os.path.splitext(os.path.basename(a.input))[0]
    print(f"REFERENCE  L1 4.89+-0.11  L2 4.41+-0.12  L3 3.53+-0.11 | taper 10.63+-0.80\n")
    res = [measure(a.input, "input (raw)")]

    stripped = os.path.join(a.outdir, f"{base}.nop.pdb")
    kept = strip_5p(a.input, stripped)

    ch, _ = G.load_chain(a.input)
    specs = restraint_specs(ch)

    print("\n  stage A: RESTRAINED minimisation")
    sA = os.path.join(a.outdir, f"{base}.stageA.pdb")
    minimise(stripped, sA, specs=specs, k=a.k)
    restore_5p(sA, kept, a.input)
    res.append(measure(sA, "A: restrained"))

    print("\n  stage B: RELEASE (unrestrained minimisation from A)")
    sB = os.path.join(a.outdir, f"{base}.stageB.pdb")
    sA_nop = os.path.join(a.outdir, f"{base}.stageA.nop.pdb")
    k2 = strip_5p(sA, sA_nop)
    minimise(sA_nop, sB, specs=None)
    restore_5p(sB, k2, sA)
    res.append(measure(sB, "B: released"))

    print("\n  control: unrestrained minimisation from the INPUT")
    sC = os.path.join(a.outdir, f"{base}.control.pdb")
    minimise(stripped, sC, specs=None)
    restore_5p(sC, kept, a.input)
    res.append(measure(sC, "C: unrestrained"))

    json.dump(res, open(os.path.join(a.outdir, f"{base}.probe.json"), "w"), indent=1)
