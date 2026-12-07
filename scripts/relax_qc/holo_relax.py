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

"""holo_relax: relax a predicted RNA (or RNP) + small-molecule complex as a whole (PLAYBOOK RLX-03).

The default relax (runner/postprocess.py) strips every non-polymer, so the ligand-polymer interface is never relaxed
and the predicted ligand pose keeps its overlaps. Here the ligand is parametrised with GAFF and minimised together
with the polymer, amber14-all + GBn2 implicit solvent:

  - polymer backbone restrained (--k-backbone, default 10 kcal/mol/A^2): nucleotide phosphate + sugar atoms,
    protein N / CA / C / O, and ions; holds the fold;
  - ligand heavy atoms tethered softly (--k-ligand, default 3): keeps the docked pose but lets it move off overlaps;
  - bases and side chains free: they give way at the overlaps. Restraining every polymer atom hard traps a buried
    ligand against a rigid wall and does not declash it.

Ligand topology comes from its CCD entry (--ccd; default: the CCD the runners use, default_ccd() below) matched by
atom name, or for a non-CCD ligand from --smiles RES=SMILES with bond orders assigned to the predicted coordinates
(or to --ligand-ref RES=ref.pdb, a clean-geometry copy with the same atom names, when the predicted geometry is too
distorted for RDKit). Hydrogens are added; GAFF charges come from AM1-BCC (AmberTools sqm).

The output keeps the input's records, chain ids, numbering and B-factors, with every heavy atom moved to its relaxed
position, hydrogens removed, and residue 1's P / OP1 / OP2 rebuilt on the relaxed sugar
(scripts/rebuild_5p_phosphate.py; OP3 is dropped). Check the result with bundle_qc.py and ligand_site_clash.py.

Needs OpenMM, openmmforcefields, openff-toolkit, RDKit, AmberTools and gemmi in an ACTIVATED env ($NUCLEO_OPENMM_ENV;
calling the env's python directly leaves sqm off PATH). CPU is enough:
  python scripts/relax_qc/holo_relax.py --input model.pdb --output model_holo.pdb [--ligand TOY] [--max-iter 3000]
"""

from __future__ import annotations

import argparse
import mmap
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NT_BACKBONE = {"P", "OP1", "OP2", "OP3", "O5'", "C5'", "C4'", "C3'", "O3'", "C2'", "C1'", "O4'", "O2'"}
AA_BACKBONE = {"N", "CA", "C", "O", "OXT"}
WATER = {"HOH", "WAT", "DOD"}
PHOS = {"P", "OP1", "OP2", "OP3"}


def _job_slots():
    """CPU slots of this LSF job (LSB_DJOB_NUMPROC), else this process's CPU affinity: never the node's core count
    (a job spawning a thread per node core thrashes a shared node)."""
    n = os.environ.get("LSB_DJOB_NUMPROC", "")
    return int(n) if n.isdigit() and int(n) > 0 else max(1, len(os.sched_getaffinity(0)))


def heavy(res):
    return [a for a in res if a.element.name not in ("H", "D")]


def classify(st, ligand_names):
    """-> {(chain, idx): kind} with kind in nt / aa / ion / ligand / water / other, first model."""
    import gemmi

    kinds = {}
    for chain in st[0]:
        for i, res in enumerate(chain):
            t = gemmi.find_tabulated_residue(res.name)
            if res.name in WATER:
                k = "water"
            elif ligand_names and res.name in ligand_names:
                k = "ligand"
            elif res.entity_type == gemmi.EntityType.Polymer and t is not None and t.is_nucleic_acid():
                k = "nt"
            elif res.entity_type == gemmi.EntityType.Polymer and t is not None and t.is_amino_acid():
                k = "aa"
            elif len(heavy(res)) == 1:
                k = "ion"
            elif res.entity_type != gemmi.EntityType.Polymer:
                k = "ligand"
            else:
                k = "other"
            kinds[(chain.name, i)] = k
    return kinds


# Ligand topology -------------------------------------------------------------------------------------------------


def ccd_block(ccd_path, code):
    """Text of one data_<code> block from a components.cif, without parsing the whole file."""
    with open(ccd_path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        start = mm.find(f"\ndata_{code}\n".encode())
        if start < 0:
            sys.exit(f"{code} not found in {ccd_path}")
        end = mm.find(b"\ndata_", start + 1)
        return mm[start + 1 : end if end > 0 else len(mm)].decode()


def default_ccd(code):
    """The components.cif holding `code`, searched as configs/configs_data.py orders the CCD: the data root's
    ccd_cache/, then release_data/ccd_cache/ (components.cif before components.v20240608.cif), then the data root's
    supplement (supplement_components_*.cif: codes released after the main CCD, docs/install.md section 4)."""
    roots = [Path(os.environ["NUCLEO_DATA_ROOT"]) / "ccd_cache"] if os.environ.get("NUCLEO_DATA_ROOT") else []
    roots.append(Path(__file__).resolve().parents[2] / "release_data" / "ccd_cache")
    mains = [r / n for r in roots for n in ("components.cif", "components.v20240608.cif") if (r / n).is_file()]
    if not mains:
        sys.exit(f"{code}: no CCD in {' or '.join(map(str, roots))}; pass --ccd or --smiles (docs/install.md section 4)")
    supplements = sorted(roots[0].glob("supplement_components_*.cif")) if os.environ.get("NUCLEO_DATA_ROOT") else []
    for path in [mains[0]] + supplements:
        with open(path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            if mm.find(f"\ndata_{code}\n".encode()) >= 0:
                return str(path)
    sys.exit(f"{code} not found in {mains[0]}" + (f" or {supplements[0]}" if supplements else ""))


def mol_from_ccd(ccd_path, res):
    """RDKit mol (heavy atoms, CCD bonds and charges) whose atoms carry the predicted names and coordinates."""
    import gemmi
    from rdkit import Chem

    block = gemmi.cif.read_string(ccd_block(ccd_path, res.name)).sole_block()
    atoms = block.find("_chem_comp_atom.", ["atom_id", "type_symbol", "charge", "pdbx_leaving_atom_flag"])
    bonds = block.find("_chem_comp_bond.", ["atom_id_1", "atom_id_2", "value_order"])
    pred = {a.name: a for a in heavy(res)}
    order = {
        "SING": Chem.BondType.SINGLE,
        "DOUB": Chem.BondType.DOUBLE,
        "TRIP": Chem.BondType.TRIPLE,
        "AROM": Chem.BondType.AROMATIC,
    }
    rw, idx = Chem.RWMol(), {}
    for row in atoms:
        name, el = gemmi.cif.as_string(row[0]), gemmi.cif.as_string(row[1]).capitalize()
        if el in ("H", "D"):
            continue
        if name not in pred:
            if gemmi.cif.as_string(row[3]) == "Y":
                continue  # leaving atom, absent from the model
            sys.exit(f"{res.name}: CCD atom {name} missing from the model")
        a = Chem.Atom(el)
        a.SetFormalCharge(int(float(gemmi.cif.as_string(row[2]) or 0)))
        a.SetProp("name", name)
        idx[name] = rw.AddAtom(a)
    extra = set(pred) - set(idx)
    if extra:
        sys.exit(f"{res.name}: model atoms not in the CCD entry: {sorted(extra)}")
    for row in bonds:
        i, j = gemmi.cif.as_string(row[0]), gemmi.cif.as_string(row[1])
        if i in idx and j in idx:
            rw.AddBond(idx[i], idx[j], order[gemmi.cif.as_string(row[2]).upper()])
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    return mol


def mol_from_smiles(smiles, res, ref_pdb=None):
    """RDKit mol from SMILES bond orders assigned onto the predicted (or a reference) heavy-atom geometry."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    if ref_pdb:
        block = Path(ref_pdb).read_text()
    else:
        lines = []
        for k, a in enumerate(heavy(res), 1):
            lines.append(
                f"HETATM{k:5d} {a.name:<4} {res.name:>3} L   1    "
                f"{a.pos.x:8.3f}{a.pos.y:8.3f}{a.pos.z:8.3f}  1.00  0.00          {a.element.name:>2}"
            )
        block = "\n".join(lines) + "\nEND\n"
    geo = Chem.MolFromPDBBlock(block, removeHs=True, sanitize=False, proximityBonding=True)
    if geo is None:
        sys.exit(f"{res.name}: RDKit could not read the ligand geometry")
    try:
        mol = AllChem.AssignBondOrdersFromTemplate(Chem.MolFromSmiles(smiles), geo)
    except Exception as e:
        sys.exit(f"{res.name}: SMILES does not match the geometry ({e}); pass --ligand-ref {res.name}=clean.pdb")
    for a in mol.GetAtoms():
        a.SetProp("name", a.GetPDBResidueInfo().GetName().strip())
    Chem.SanitizeMol(mol)
    return mol


def ligand_molecule(mol, res):
    """Set predicted coordinates by atom name, add hydrogens -> (openff Molecule, heavy atom names in order)."""
    from rdkit import Chem
    from rdkit.Geometry import Point3D
    from openff.toolkit import Molecule

    pred = {a.name: a.pos for a in heavy(res)}
    names = [a.GetProp("name") for a in mol.GetAtoms()]
    if sorted(names) != sorted(pred):
        sys.exit(f"{res.name}: topology atoms {sorted(set(names) ^ set(pred))} do not match the model")
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i, n in enumerate(names):
        p = pred[n]
        conf.SetAtomPosition(i, Point3D(p.x, p.y, p.z))
    mol.RemoveAllConformers()
    mol.AddConformer(conf, assignId=True)
    for a in mol.GetAtoms():
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)  # template tags make AddHs put some H at the origin
    molh = Chem.AddHs(mol, addCoords=True)
    Chem.AssignStereochemistryFrom3D(molh)
    off = Molecule.from_rdkit(molh, allow_undefined_stereo=True, hydrogens_are_explicit=True)
    for a in off.atoms:
        a.metadata["residue_name"] = res.name
        a.metadata["residue_number"] = res.seqid.num
        a.metadata["chain_id"] = "L"
    return off, names


# Relax -----------------------------------------------------------------------------------------------------------


def relax(
    inp, out, ligand_names=None, smiles=None, ligand_ref=None, ccd=None, k_backbone=10.0, k_ligand=3.0, max_iter=3000
):
    """Relax one RNA (or RNP) and small-molecule complex as a whole and write it to `out` (PDB, or mmCIF by
    suffix). Polymer backbone atoms are restrained at `k_backbone`, ligand heavy atoms at `k_ligand`
    (kcal/mol/A^2); ligands are parametrised with GAFF from `smiles`, `ligand_ref` or the CCD. The 5'-phosphate
    of residue 1 is rebuilt afterwards. Returns `out`.
    """
    import gemmi
    from openmm import CustomExternalForce, LangevinIntegrator, Platform
    from openmm.app import ForceField, Modeller, Simulation, CutoffNonPeriodic, HBonds
    from openmm.unit import kilocalories_per_mole, kilojoules_per_mole, angstrom, nanometer, kelvin, picosecond
    from openmmforcefields.generators import GAFFTemplateGenerator
    from pdbfixer import PDBFixer

    sys.path.insert(0, str(HERE.parent))
    from rebuild_5p_phosphate import rebuild_phosphate

    smiles, ligand_ref = smiles or {}, ligand_ref or {}
    st = gemmi.read_structure(str(inp))
    st.setup_entities()
    st.remove_hydrogens()
    while len(st) > 1:
        del st[1]
    kinds = classify(st, set(ligand_names or []))
    model = st[0]
    ligs = [(c.name, i) for c in model for i, _ in enumerate(c) if kinds[(c.name, i)] == "ligand"]
    if not ligs:
        sys.exit(f"{inp}: no ligand residue found (pass --ligand RESNAME)")
    skipped = sorted({r.name for c in model for i, r in enumerate(c) if kinds[(c.name, i)] in ("water", "other")})
    if skipped:
        print(f"left unrelaxed and unchanged: {skipped}")

    # Ligand molecules
    mols = []
    for c, i in ligs:
        res = model[c][i]
        if res.name in smiles:
            m = mol_from_smiles(smiles[res.name], res, ligand_ref.get(res.name))
        else:
            m = mol_from_ccd(ccd or default_ccd(res.name), res)
        mols.append(((c, i),) + ligand_molecule(m, res))
    if not shutil.which("sqm"):
        sys.exit("sqm (AmberTools) not on PATH: activate the env with mamba activate, not its python directly")

    # Receptor: polymer + ions, residue 1's phosphate stripped (amber14 5' templates have none)
    rec = gemmi.Structure()
    rec.add_model(gemmi.Model("1"))
    for chain in model:
        rc = gemmi.Chain(chain.name)
        first_nt = True
        for i, res in enumerate(chain):
            k = kinds[(chain.name, i)]
            if k not in ("nt", "aa", "ion"):
                continue
            r = rc.add_residue(res)
            if k == "nt" and first_nt:
                for j in range(len(r) - 1, -1, -1):
                    if r[j].name in PHOS:
                        del r[j]
            first_nt = first_nt and k != "nt"
        if len(rc):
            rec[0].add_chain(rc)
    with tempfile.TemporaryDirectory() as td:
        rp = Path(td) / "receptor.pdb"
        rec.write_pdb(str(rp))
        fixer = PDBFixer(filename=str(rp))
        fixer.missingResidues = {}
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()

    ff = ForceField("amber14-all.xml", "implicit/gbn2.xml")
    # gaff-2.2.20: the default of openmmforcefields 0.15 (the published runs); 0.16 requires the name, 0.14 lacks it
    gaff = GAFFTemplateGenerator(molecules=[m[1] for m in mols], forcefield="gaff-2.2.20")
    ff.registerTemplateGenerator(gaff.generator)
    modeller = Modeller(fixer.topology, fixer.positions)
    modeller.addHydrogens(ff)
    n_rec = modeller.topology.getNumAtoms()
    lig_slices = []
    for key, off, names in mols:
        start = modeller.topology.getNumAtoms()
        modeller.add(off.to_topology().to_openmm(), off.conformers[0].to_openmm())
        lig_slices.append((key, start, names))
    system = ff.createSystem(
        modeller.topology, nonbondedMethod=CutoffNonPeriodic, nonbondedCutoff=1.0 * nanometer, constraints=HBonds
    )

    def tether(k_kcal, pname):
        f = CustomExternalForce(f"{pname}*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
        f.addGlobalParameter(pname, k_kcal * kilocalories_per_mole / angstrom**2)
        for p in ("x0", "y0", "z0"):
            f.addPerParticleParameter(p)
        return f

    f_bb, f_lig = tether(k_backbone, "k_bb"), tether(k_ligand, "k_lig")
    pos = modeller.positions
    atoms = list(modeller.topology.atoms())
    for a in atoms:
        if a.element is None or a.element.symbol == "H":
            continue
        xyz = list(pos[a.index].value_in_unit(nanometer))
        if a.index >= n_rec:
            f_lig.addParticle(a.index, xyz)
        elif a.name in NT_BACKBONE or a.name in AA_BACKBONE or len(list(a.residue.atoms())) == 1:
            f_bb.addParticle(a.index, xyz)
    system.addForce(f_bb)
    system.addForce(f_lig)

    integrator = LangevinIntegrator(300 * kelvin, 1 / picosecond, 0.002 * picosecond)
    sim = Simulation(
        modeller.topology,
        system,
        integrator,
        Platform.getPlatformByName("CPU"),
        {"Threads": os.environ.get("OPENMM_CPU_THREADS") or str(_job_slots())},
    )  # not the node's cores
    sim.context.setPositions(pos)
    e0 = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(kilojoules_per_mole)
    if not np.isfinite(e0):
        sys.exit("initial energy is not finite: input geometry too degenerate")
    sim.minimizeEnergy(maxIterations=max_iter)
    state = sim.context.getState(getEnergy=True, getPositions=True)
    e1 = state.getPotentialEnergy().value_in_unit(kilojoules_per_mole)
    final = state.getPositions(asNumpy=True).value_in_unit(angstrom)
    if not np.all(np.isfinite(final)):
        sys.exit("minimisation produced non-finite coordinates")

    # Map relaxed positions back onto the input structure
    new = {}
    for a in atoms[:n_rec]:
        if a.element is not None and a.element.symbol != "H":
            new[(a.residue.chain.id, a.residue.id.strip(), a.residue.insertionCode.strip(), a.name)] = final[a.index]
    for (c, i), start, names in lig_slices:
        res = model[c][i]
        for k, n in enumerate(names):
            new[(c, str(res.seqid.num), res.seqid.icode.strip(), n)] = final[start + k]
    raw_frames, n_moved, n_kept = {}, 0, 0
    for chain in model:
        first_nt = True
        for i, res in enumerate(chain):
            k = kinds[(chain.name, i)]
            if k in ("water", "other"):
                continue
            if k == "nt" and first_nt:
                raw_frames[chain.name] = (i, {a.name: (a.pos.x, a.pos.y, a.pos.z) for a in res})
            for a in res:
                key = (chain.name, str(res.seqid.num), res.seqid.icode.strip(), a.name)
                if key in new:
                    a.pos = gemmi.Position(*map(float, new[key]))
                    n_moved += 1
                elif not (k == "nt" and first_nt and a.name in PHOS):
                    sys.exit(f"no relaxed position for {chain.name}:{res.seqid.num}:{res.name}:{a.name}")
            first_nt = first_nt and k != "nt"

    # Rebuild residue 1's phosphate on the relaxed sugar
    all_heavy = [
        (ch.name, str(r.seqid), a.name, a.element.name, (a.pos.x, a.pos.y, a.pos.z))
        for ch in model
        for r in ch
        for a in r
    ]
    for cname, (i, raw) in raw_frames.items():
        res = model[cname][i]
        if not all(n in raw for n in ("P", "OP1", "OP2", "O5'", "C5'", "C4'")):
            for j in range(len(res) - 1, -1, -1):
                if res[j].name in PHOS:
                    del res[j]
            continue
        rel = {a.name: (a.pos.x, a.pos.y, a.pos.z) for a in res}
        others = [h for h in all_heavy if not (h[0] == cname and h[1] == str(res.seqid) and h[2] in PHOS)]
        ph = rebuild_phosphate(
            {n: raw[n] for n in ("O5'", "C5'", "C4'")},
            {n: raw[n] for n in ("P", "OP1", "OP2")},
            {n: rel[n] for n in ("O5'", "C5'", "C4'")},
            [h[4] for h in others],
            other_elements=[h[3] for h in others],
        )
        for j in range(len(res) - 1, -1, -1):
            if res[j].name == "OP3":
                del res[j]
            elif res[j].name in ph:
                res[j].pos = gemmi.Position(*ph[res[j].name])
                n_kept += 1

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix in (".cif", ".mmcif"):
        st.make_mmcif_document().write_file(str(out))
    else:
        st.write_pdb(str(out))
    print(
        f"{inp} -> {out}: {n_moved} heavy atoms relaxed, {n_kept} 5'-phosphate atoms rebuilt, "
        f"{len(ligs)} ligand(s), E {e0:.0f} -> {e1:.0f} kJ/mol"
    )
    return out


def _pairs(items, flag):
    out = {}
    for s in items or []:
        if "=" not in s:
            sys.exit(f"{flag} takes RES=VALUE, got {s}")
        k, v = s.split("=", 1)
        out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="predicted complex, PDB or mmCIF (first model)")
    ap.add_argument("--output", required=True, help="relaxed complex (.pdb, or .cif)")
    ap.add_argument(
        "--ligand",
        nargs="*",
        default=None,
        help="ligand residue names (default: every non-polymer residue with more than one heavy atom)",
    )
    ap.add_argument("--ccd", help="components.cif (default: the runners' CCD, plus the data root's supplement)")
    ap.add_argument("--smiles", nargs="*", help="RES=SMILES for a ligand without a CCD entry")
    ap.add_argument("--ligand-ref", nargs="*", help="RES=ref.pdb: clean geometry, same atom names, for --smiles")
    ap.add_argument("--k-backbone", type=float, default=10.0, help="kcal/mol/A^2")
    ap.add_argument("--k-ligand", type=float, default=3.0, help="kcal/mol/A^2")
    ap.add_argument("--max-iter", type=int, default=3000)
    a = ap.parse_args()
    relax(
        a.input,
        a.output,
        a.ligand,
        _pairs(a.smiles, "--smiles"),
        _pairs(a.ligand_ref, "--ligand-ref"),
        a.ccd,
        a.k_backbone,
        a.k_ligand,
        a.max_iter,
    )


if __name__ == "__main__":
    main()
