#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Stanford University and Howard Hughes Medical Institute. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Atom-template donor for a nucleic-acid motif: superpose, trim, map by atom name; optionally graft and close.

build   Superpose a donor structure onto the target on receptor residues (--fit), using atoms that exist in every
        base type (C1' C2' O2' C3' O4', glycosidic N, minor-groove acceptor), so a receptor whose base type changed
        between donor and target still fits. Write the motif (--motif) and its partners (the --fit residues) in the
        target frame, chain letters and numbering, phosphate dropped (P OP1 OP2 OP3), as an atom-template CIF plus
        a JSON with atom_template_cif + identity atom_template_mappings. A residue whose base differs from the
        target keeps only its sugar atoms: matching is by atom name, and base-ring names of another base would land
        on the wrong geometry. --graft-into writes the target PDB with the motif atoms replaced by the placed donor.
close   Close the backbone around a graft by restrained OpenMM minimisation (amber14 + GBn2): every atom outside
        --graft / --free has mass 0 (immovable), graft atoms (phosphate excluded) are held to their placed
        coordinates, --free residues move, and all four ribose centres of every mobile residue are guarded by
        impropers so no sugar inverts. HETATM records are left out of the system (and of the minimisation).
check   Measure a closed graft: O3'-P bonds around the mobile segment, frozen-atom movement, graft drift from the
        placement, ribose chirality of every residue (exit 1 on an inverted centre), contacts < 2.6 A. Contacts are
        reported, not gated: exit 0 does not mean the graft is clash-free; read contacts_below_2.6A.

Residue specs are CHAIN:RES or CHAIN:START-END lists; --fit / --motif take DONOR=TARGET pairs. Target numbering is
the target's construct numbering (label_seq of an mmCIF, the residue number of a prediction PDB).

Example (public tutorial target; the ground truth donates residues 10-14 to a prediction):
  D=tutorial/examples/01_monomer_9OBM/groundtruth.cif; T=<a 9OBM prediction .pdb>
  python build_atom_template_donor.py build --donor $D --target $T --fit A:7-9=A:7-9,A:15-17=A:15-17 \\
      --motif A:10-14=A:10-14 --out-cif tpl.cif --out-json tpl.json --graft-into graft.pdb
  python build_atom_template_donor.py close --input graft.pdb --output closed.pdb --graft A:10-14 --free A:9,A:15
  python build_atom_template_donor.py check --closed closed.pdb --graft-pdb graft.pdb --scaffold $T \\
      --graft A:10-14 --free A:9,A:15
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from contact_satisfaction import load_residues  # noqa: E402

PUR = ("A", "G", "DA", "DG")
SUGAR = ["C1'", "C2'", "O2'", "C3'", "O4'"]
RIBOSE = {"C1'", "C2'", "O2'", "C3'", "O4'", "C4'", "C5'", "O3'", "O5'"}
PHOS = {"P", "OP1", "OP2", "OP3"}
BB = ["P", "O5'", "C5'", "C4'", "C3'", "O3'", "C1'"]
# Ribose chiral centres: (centre, a, b, c); signed volume (a-C).((b-C)x(c-C)) is + for C1'/C4', - for C2'/C3' in
# D-ribose (measured on the tutorial ground truths). "GLY" = the glycosidic N.
CHIRAL = [
    ("C1'", "O4'", "C2'", "GLY", 1),
    ("C2'", "C1'", "C3'", "O2'", -1),
    ("C3'", "C2'", "C4'", "O3'", -1),
    ("C4'", "C3'", "O4'", "C5'", 1),
]
IDEAL_O3P = 1.607


def is_pur(r):
    return r.name in PUR or r.one in ("A", "G") or "N9" in r.atoms


def glyco(r):
    return "N9" if is_pur(r) else "N1"


def fit_names(r, mode):
    if mode == "backbone":
        return BB
    if mode == "all":
        return sorted(r.atoms)
    return SUGAR + [glyco(r), "N3" if is_pur(r) else "O2"]


def spec_list(spec):
    """'A:7-9,B:3' -> [(A,7),(A,8),(A,9),(B,3)] in order."""
    out = []
    for tok in filter(None, (t.strip() for t in spec.split(","))):
        m = re.fullmatch(r"(\w+):(-?\d+)(?:-(-?\d+))?", tok)
        if not m:
            sys.exit(f"bad residue spec {tok!r}")
        lo, hi = int(m.group(2)), int(m.group(3) or m.group(2))
        out += [(m.group(1), n) for n in range(lo, hi + 1)]
    return out


def pair_list(spec):
    """'A:7-9=B:17-19,...' -> [((A,7),(B,17)), ...]; ranges must have equal length."""
    out = []
    for tok in filter(None, (t.strip() for t in re.split(r",(?=\w+:-?\d+(?:-\d+)?=)", spec))):
        if "=" not in tok:
            sys.exit(f"bad pair spec {tok!r}; want DONOR=TARGET")
        d, t = (spec_list(x) for x in tok.split("="))
        if len(d) != len(t):
            sys.exit(f"{tok}: donor and target ranges differ in length")
        out += list(zip(d, t))
    return out


def kabsch(P, Q):
    cp, cq = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - cp).T @ (Q - cq))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    t = cq - R @ cp
    return R, t, float(np.sqrt((((P @ R.T + t) - Q) ** 2).sum(1).mean()))


def index(path):
    return {(r.chain, r.num): r for r in load_residues(path) if r.polymer}


def get(res, key, what):
    if key not in res:
        sys.exit(f"{what} has no polymer residue {key[0]}:{key[1]}")
    return res[key]


def chirality(r):
    """[(centre, volume, ok)] for the ribose centres present in residue r."""
    out = []
    for c, a, b, d, sign in CHIRAL:
        d = glyco(r) if d == "GLY" else d
        if all(x in r.atoms for x in (c, a, b, d)):
            C = r.atoms[c]
            v = float(np.dot(r.atoms[a] - C, np.cross(r.atoms[b] - C, r.atoms[d] - C)))
            out.append((c, round(v, 2), v * sign > 0))
    return out


def pdb_lines(path):
    if not str(path).lower().endswith(".pdb"):
        sys.exit(f"{path}: graft / close work on PDB files (a prediction's .pdb)")
    return open(path).read().splitlines(keepends=True)


def atom_key(line):
    return line[21], int(line[22:26]), line[12:16].strip()


# ----------------------------------------------------------------------------- build
def cmd_build(a):
    donor, target = index(a.donor), index(a.target)
    fit, motif = pair_list(a.fit), pair_list(a.motif)
    P, Q = [], []
    for dk, tk in fit:
        dr, tr = get(donor, dk, "donor"), get(target, tk, "target")
        for x, y in zip(fit_names(dr, a.fit_atoms), fit_names(tr, a.fit_atoms)):
            if x in dr.atoms and y in tr.atoms:
                P.append(dr.atoms[x])
                Q.append(tr.atoms[y])
    if len(P) < 3:
        sys.exit("fewer than 3 fit atoms; check --fit")
    R, t, rmsd = kabsch(np.array(P), np.array(Q))
    print(f"[fit] {len(fit)} residues, {len(P)} atoms ({a.fit_atoms}), RMSD {rmsd:.3f} A")
    report = {"fit_rmsd": round(rmsd, 4), "fit_atoms": len(P), "residues": []}

    import gemmi

    st = gemmi.Structure()
    st.add_model(gemmi.Model("1"))
    per_chain, mappings, placed = {}, [], {}
    seen = set()
    for dk, tk in motif + fit:
        if tk in seen:
            continue
        seen.add(tk)
        dr, tr = get(donor, dk, "donor"), get(target, tk, "target")
        same = dr.one == tr.one
        keep = {n: v for n, v in dr.atoms.items() if (a.keep_phosphate or n not in PHOS) and (same or n in RIBOSE)}
        xyz = {n: R @ v + t for n, v in keep.items()}
        role = "motif" if (dk, tk) in motif else "partner"
        if role == "motif":
            placed[tk] = ({n: R @ v + t for n, v in dr.atoms.items()}, same)
        common = [n for n in xyz if n in tr.atoms]
        move = [float(np.linalg.norm(xyz[n] - tr.atoms[n])) for n in common]
        report["residues"].append(
            {
                "donor": f"{dk[0]}:{dr.name}{dk[1]}",
                "target": f"{tk[0]}:{tr.name}{tk[1]}",
                "role": role,
                "same_base": same,
                "atoms": len(xyz),
                "move_mean": round(float(np.mean(move)), 3) if move else None,
            }
        )
        print(
            f"[{role}] donor {dk[0]}:{dr.name}{dk[1]} -> target {tk[0]}:{tr.name}{tk[1]}: {len(xyz)} atoms"
            f"{'' if same else ' (base differs: sugar only)'}"
            + (f", moved {np.mean(move):.2f} A mean vs target" if move else "")
        )
        res = gemmi.Residue()
        res.name, res.seqid, res.het_flag = tr.name, gemmi.SeqId(tk[1], " "), "A"
        for n, v in xyz.items():
            at = gemmi.Atom()
            at.name, at.element, at.pos, at.occ = n, gemmi.Element(dr.elements[n]), gemmi.Position(*v), 1.0
            res.add_atom(at)
        per_chain.setdefault(tk[0], []).append(res)
        mappings.append({"template_chain": tk[0], "template_res": tk[1], "query_chain": tk[0], "query_res": tk[1]})
    for c in sorted(per_chain):
        ch = gemmi.Chain(c)
        for res in sorted(per_chain[c], key=lambda r: r.seqid.num):
            ch.add_residue(res)
        st[0].add_chain(ch)
    st.setup_entities()
    Path(a.out_cif).parent.mkdir(parents=True, exist_ok=True)
    st.make_mmcif_document().write_file(a.out_cif)
    cond = {"atom_template_cif": str(Path(a.out_cif).resolve()), "atom_template_mappings": mappings}
    if a.out_json:
        Path(a.out_json).write_text(json.dumps(cond, indent=1))
    print(f"[write] {a.out_cif}: {len(mappings)} residues" + (f"; {a.out_json}" if a.out_json else ""))

    if a.graft_into:
        bad = [f"{k[0]}:{k[1]}" for k, (_, same) in placed.items() if not same]
        if bad:
            sys.exit(f"--graft-into needs the same base at every motif residue; differs at {bad}")
        n_rep, out = 0, []
        for line in pdb_lines(a.target):
            if line.startswith("ATOM"):
                c, r, n = atom_key(line)
                if (c, r) in placed and n in placed[(c, r)][0]:
                    x, y, z = placed[(c, r)][0][n]
                    line = f"{line[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{line[54:]}"
                    n_rep += 1
            out.append(line)
        Path(a.graft_into).write_text("".join(out))
        report["graft_atoms_replaced"] = n_rep
        print(f"[graft] {a.graft_into}: {n_rep} atom coordinates replaced")
    if a.report:
        Path(a.report).write_text(json.dumps(report, indent=1))


# ----------------------------------------------------------------------------- close
def cmd_close(a):
    from openmm import CustomExternalForce, CustomTorsionForce, LangevinIntegrator, Platform
    from openmm.app import CutoffNonPeriodic, ForceField, Modeller, PDBFile, Simulation
    from openmm.unit import angstrom, kilojoules_per_mole, nanometer, picosecond, picoseconds

    graft, free = set(spec_list(a.graft)), set(spec_list(a.free))
    mobile_res = graft | free
    lines = pdb_lines(a.input)
    first = {}
    for line in lines:
        if line.startswith("ATOM"):
            c, r, _ = atom_key(line)
            first.setdefault(c, r)
    tmp = a.output + ".in.pdb"
    n_strip = n_het = 0
    with open(tmp, "w") as fh:
        for line in lines:
            if line.startswith("HETATM"):
                n_het += 1
                continue
            if line.startswith("ATOM"):
                c, r, n = atom_key(line)
                if r == first[c] and n in PHOS and line[17:20].strip() in ("A", "C", "G", "U"):
                    n_strip += 1  # amber14 has no 5'-phosphate RNA terminus
                    continue
            fh.write(line)
    print(f"[prep] stripped {n_strip} 5'-phosphate atoms; left out {n_het} HETATM records")

    pdb = PDBFile(tmp)
    ff = ForceField("amber14-all.xml", "implicit/gbn2.xml")
    mod = Modeller(pdb.topology, pdb.positions)
    mod.addHydrogens(ff)
    system = ff.createSystem(
        mod.topology,
        nonbondedMethod=CutoffNonPeriodic,
        nonbondedCutoff=1.0 * nanometer,
        constraints=None,
        rigidWater=False,
    )

    def key(atom):
        try:
            return atom.residue.chain.id, int(atom.residue.id)
        except ValueError:
            return atom.residue.chain.id, None

    rest = CustomExternalForce("k_rest*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    rest.addGlobalParameter("k_rest", a.k * kilojoules_per_mole / nanometer**2)
    for p in ("x0", "y0", "z0"):
        rest.addPerParticleParameter(p)
    n_frozen = n_mobile = n_rest = 0
    for atom in mod.topology.atoms():
        k = key(atom)
        if k not in mobile_res:
            system.setParticleMass(atom.index, 0.0)
            n_frozen += 1
            continue
        n_mobile += 1
        if k in graft and atom.name not in PHOS | {"O5'"} and atom.element.symbol != "H":
            v = mod.positions[atom.index]
            rest.addParticle(atom.index, [v.x, v.y, v.z])
            n_rest += 1
    system.addForce(rest)
    print(f"[system] {n_frozen} frozen, {n_mobile} mobile ({n_rest} restrained to the graft)")

    chir = CustomTorsionForce("0.5*kchi*dt^2; dt=min(abs(theta-theta0), 6.2831853-abs(theta-theta0))")
    chir.addGlobalParameter("kchi", 2000.0 * kilojoules_per_mole)
    chir.addPerTorsionParameter("theta0")
    idx = {(key(at), at.name): at.index for at in mod.topology.atoms() if key(at) in mobile_res}
    names = {key(at): at.residue.name for at in mod.topology.atoms()}
    P0 = np.array([[v.x, v.y, v.z] for v in mod.positions])

    def dihedral(p0, p1, p2, p3):
        b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
        b1 = b1 / np.linalg.norm(b1)
        v, w = b0 - np.dot(b0, b1) * b1, b2 - np.dot(b2, b1) * b1
        return np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w))

    n_chir = 0
    for k in sorted(mobile_res):
        g = "N9" if names.get(k, "A").lstrip("D") in ("A", "G") else "N1"
        for quad in [
            ("O4'", "C2'", "C1'", g),
            ("C1'", "C3'", "C2'", "O2'"),
            ("C2'", "C4'", "C3'", "O3'"),
            ("C3'", "O4'", "C4'", "C5'"),
        ]:
            if all((k, q) in idx for q in quad):
                ii = [idx[(k, q)] for q in quad]
                chir.addTorsion(*ii, [float(dihedral(*P0[ii]))])
                n_chir += 1
    system.addForce(chir)
    print(f"[system] {n_chir} chirality-guard impropers on {len(mobile_res)} mobile residues")

    integ = LangevinIntegrator(300, 1 / picosecond, 0.002 * picoseconds)
    try:
        sim = Simulation(mod.topology, system, integ, Platform.getPlatformByName(a.platform))
    except Exception:
        sim = Simulation(mod.topology, system, integ)
    sim.context.setPositions(mod.positions)
    e0 = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(kilojoules_per_mole)
    sim.minimizeEnergy(tolerance=1.0 * kilojoules_per_mole / nanometer, maxIterations=a.iter)
    stt = sim.context.getState(getEnergy=True, getPositions=True)
    e1 = stt.getPotentialEnergy().value_in_unit(kilojoules_per_mole)
    print(f"[min] energy {e0:.1f} -> {e1:.1f} kJ/mol")
    pos = stt.getPositions(asNumpy=True).value_in_unit(angstrom)
    new = {
        (key(at), at.name): pos[at.index]
        for at in mod.topology.atoms()
        if at.element.symbol != "H" and key(at) in mobile_res
    }
    n_upd, out = 0, []
    for line in lines:
        if line.startswith("ATOM"):
            c, r, n = atom_key(line)
            if ((c, r), n) in new:
                x, y, z = new[((c, r), n)]
                line = f"{line[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{line[54:]}"
                n_upd += 1
        out.append(line)
    Path(a.output).write_text("".join(out))
    os.remove(tmp)
    print(f"[write] {a.output}: {n_upd} mobile atom coordinates updated, every other line unchanged")


# ----------------------------------------------------------------------------- check
def cmd_check(a):
    T, G, S = index(a.closed), index(a.graft_pdb), index(a.scaffold)
    graft, free = spec_list(a.graft), spec_list(a.free)
    mobile = set(graft) | set(free)
    rep = {}
    links = {}
    for c, n in sorted(mobile | {(c, n - 1) for c, n in mobile}):
        r1, r2 = T.get((c, n)), T.get((c, n + 1))
        if r1 and r2 and "O3'" in r1.atoms and "P" in r2.atoms:
            links[f"{c}:{n}/{n + 1}"] = round(float(np.linalg.norm(r1.atoms["O3'"] - r2.atoms["P"])), 3)
    rep["O3p_P"] = links
    rep["O3p_P_outliers"] = {k: v for k, v in links.items() if abs(v - IDEAL_O3P) > 0.1}
    dev = [
        float(np.linalg.norm(T[k].atoms[n] - v))
        for k, r in S.items()
        if k not in mobile and k in T
        for n, v in r.atoms.items()
        if n in T[k].atoms
    ]
    rep["frozen_max_move"] = round(max(dev), 4) if dev else None
    drift = {}
    for k in graft:
        d = [
            float(np.linalg.norm(T[k].atoms[n] - G[k].atoms[n]))
            for n in G[k].atoms
            if n in T[k].atoms and n not in PHOS | {"O5'"}
        ]
        drift[f"{k[0]}:{k[1]}"] = round(float(np.sqrt(np.mean(np.square(d)))), 3)
    rep["graft_drift_rmsd"] = drift
    allg = [
        float(np.linalg.norm(T[k].atoms[n] - G[k].atoms[n]))
        for k in graft
        for n in G[k].atoms
        if n in T[k].atoms and n not in PHOS | {"O5'"}
    ]
    rep["graft_drift_rmsd_all"] = round(float(np.sqrt(np.mean(np.square(allg)))), 4) if allg else None
    inverted = [f"{k[0]}:{r.name}{k[1]} {c} ({v})" for k, r in sorted(T.items()) for c, v, ok in chirality(r) if not ok]
    rep["inverted_ribose_centres"] = inverted
    rest = np.array([v for k, r in T.items() if k not in mobile for v in r.atoms.values()])
    mob = [(k, n, v) for k in sorted(mobile) if k in T for n, v in T[k].atoms.items()]
    close = []
    if len(rest) and mob:
        dm = np.linalg.norm(np.array([m[2] for m in mob])[:, None] - rest[None], axis=-1)
        bonded = {"P", "O5'", "O3'"}
        for i, j in zip(*np.where(dm < 2.6)):
            if mob[i][1] not in bonded:
                close.append(f"{mob[i][0][0]}:{mob[i][0][1]}.{mob[i][1]} {dm[i, j]:.2f}")
    rep["contacts_below_2.6A"] = close
    for k, v in rep.items():
        print(f"[check] {k}: {v}")
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=1))
    if close:
        print(f"[check] warning: {len(close)} contact(s) below 2.6 A; not gated, inspect before use", file=sys.stderr)
    if inverted:
        sys.exit(f"inverted ribose centre(s): {inverted}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="superpose, trim and map a donor")
    b.add_argument("--donor", required=True)
    b.add_argument("--target", required=True, help="structure in target numbering (a prediction or the target model)")
    b.add_argument("--fit", required=True, help="receptor pairs DONOR=TARGET, e.g. A:7-9=A:7-9,B:20=A:40")
    b.add_argument("--motif", required=True, help="motif pairs DONOR=TARGET")
    b.add_argument("--fit-atoms", choices=["surface", "backbone", "all"], default="surface")
    b.add_argument("--keep-phosphate", action="store_true")
    b.add_argument("--out-cif", required=True)
    b.add_argument("--out-json", help="conditioning fragment: atom_template_cif + atom_template_mappings")
    b.add_argument("--graft-into", help="write the target PDB with the motif replaced by the placed donor")
    b.add_argument("--report", help="JSON report")
    c = sub.add_parser("close", help="restrained, chirality-guarded closure of a graft")
    c.add_argument("--input", required=True)
    c.add_argument("--output", required=True)
    c.add_argument("--graft", required=True, help="restrained residues, e.g. A:10-14")
    c.add_argument("--free", required=True, help="free residues that close the chain, e.g. A:9,A:15")
    c.add_argument("--k", type=float, default=418400.0, help="restraint, kJ/mol/nm^2 (418400 = 100 kcal/mol/A^2)")
    c.add_argument("--iter", type=int, default=3000)
    c.add_argument("--platform", default="CPU")
    k = sub.add_parser("check", help="measure a closed graft")
    k.add_argument("--closed", required=True)
    k.add_argument("--graft-pdb", required=True, help="the graft before closure")
    k.add_argument("--scaffold", required=True, help="the target before the graft")
    k.add_argument("--graft", required=True)
    k.add_argument("--free", required=True)
    k.add_argument("--json")
    a = ap.parse_args()
    {"build": cmd_build, "close": cmd_close, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
