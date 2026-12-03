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

"""Build the custom-ligand CCD extension from release_data/custom_ccd/custom_ligands.tsv (code, name, smiles, source).

Writes a CCD-format mmCIF (all atoms incl. hydrogens, ideal coordinates from a seeded RDKit ETKDGv3+MMFF conformer)
and its rdkit-mol pickle, the pickle built by gen_ccd_cache.precompute_ccd_mol exactly as for the main cache.
nucleo/data/core/ccd.py merges these entries only for codes absent from the main CCD, and only when both files
exist. The main CCD is only read here (collision checks); its files are never written.

    python scripts/gen_custom_ccd.py            # refuses to replace existing outputs
    python scripts/gen_custom_ccd.py --force    # rebuild after editing the table
"""

import argparse
import csv
import os
import pickle
import re
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from gemmi import cif
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem, Descriptors, rdCIPLabeler

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from configs.configs_data import data_configs  # noqa: E402
from gen_ccd_cache import precompute_ccd_mol  # noqa: E402

DEFAULT_TABLE = REPO / "release_data" / "custom_ccd" / "custom_ligands.tsv"
COLUMNS = ["code", "name", "smiles", "source"]
# Files scripts/gen_ccd_cache.py owns; the custom outputs must never take one of these names.
MAIN_CACHE_NAMES = {"components.cif", "components.cif.gz", "components.cif.rdkit_mol.pkl", "components.txt"}
CODE_RE = re.compile(r"^[a-z][a-z0-9]{2}$")
SMILES_LIGAND_RE = re.compile(r"^l\d\d$")  # json_parser renames SMILES ligands to l01..l99
INCHIKEY_RE = re.compile(r"[A-Z]{14}-[A-Z]{10}-[A-Z]")
KEKULE_ORDER = {Chem.BondType.SINGLE: "SING", Chem.BondType.DOUBLE: "DOUB", Chem.BondType.TRIPLE: "TRIP"}
BOND_STEREO = {Chem.BondStereo.STEREOE: "E", Chem.BondStereo.STEREOZ: "Z"}


class CustomCCDError(ValueError):
    pass


def read_table(path):
    """The rows of the custom-ligand table as dicts; raises CustomCCDError on a wrong header or an empty cell."""
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if reader.fieldnames != COLUMNS:
            raise CustomCCDError(f"{path}: header must be {COLUMNS}, got {reader.fieldnames}")
        rows = [{k: (v or "").strip() for k, v in row.items()} for row in reader]
    for i, row in enumerate(rows, start=2):
        missing = [c for c in COLUMNS if not row[c]]
        if missing:
            raise CustomCCDError(f"{path}:{i}: empty {missing}")
    return rows


def scan_main_ccd(path):
    """Codes of the main CCD and InChIKey -> {codes}, by a read-only streaming text scan."""
    codes, inchikeys = set(), defaultdict(set)
    code = None
    with open(path) as fh:
        for line in fh:
            if line.startswith("data_"):
                code = line[5:].strip()
                codes.add(code)
            elif "-" in line:
                for key in INCHIKEY_RE.findall(line):
                    inchikeys[key].add(code)
    return codes, inchikeys


def heavy_mol(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise CustomCCDError(f"RDKit cannot parse SMILES {smiles!r}")
    return mol


def atom_names(mol):
    """Element + running count per element in atom order (heavy atoms in SMILES order, then hydrogens):
    the naming of json_parser.rdkit_mol_to_atom_info, so SMILES inference gets the same heavy-atom names."""
    count, names = Counter(), []
    for atom in mol.GetAtoms():
        element = atom.GetSymbol().upper()
        count[element] += 1
        names.append(f"{element}{count[element]}")
    return names


def validate_rows(rows, main_codes, main_inchikeys):
    """Raise CustomCCDError unless every row is safe to add next to the main CCD. Returns {code: inchikey}."""
    seen, keys = set(), {}
    for row in rows:
        code, smiles = row["code"], row["smiles"]
        if not CODE_RE.match(code) or SMILES_LIGAND_RE.match(code):
            raise CustomCCDError(
                f"code {code!r}: must be 3 chars, lowercase letter then lowercase letters/digits, and not l+2 digits"
            )
        if code in seen:
            raise CustomCCDError(f"code {code!r} appears twice in the table")
        seen.add(code)
        for c in {code, code.upper()}:
            if c in main_codes:
                raise CustomCCDError(f"code {code!r}: {c} is a main-CCD code")
        mol = heavy_mol(smiles)
        if len(Chem.GetMolFrags(mol)) != 1:
            raise CustomCCDError(f"{code}: SMILES has {len(Chem.GetMolFrags(mol))} fragments; one molecule per code")
        unspecified = [
            str(s.type) for s in Chem.FindPotentialStereo(mol) if s.specified != Chem.StereoSpecified.Specified
        ]
        if unspecified:
            raise CustomCCDError(f"{code}: SMILES leaves stereo unspecified ({unspecified}); specify it")
        key = Chem.MolToInchiKey(mol)
        if not key:
            raise CustomCCDError(f"{code}: RDKit could not compute an InChIKey")
        if key in main_inchikeys:
            raise CustomCCDError(
                f"{code}: InChIKey {key} is already in the main CCD as {sorted(main_inchikeys[key])}; use that code"
            )
        if key in keys.values():
            raise CustomCCDError(f"{code}: InChIKey {key} duplicates another table row")
        skeleton = sorted({c for k, cs in main_inchikeys.items() if k[:14] == key[:14] for c in cs})
        if skeleton:
            print(f"WARNING {code}: same connectivity (InChIKey block 1) as main-CCD {skeleton}; stereo/charge differ")
        names = atom_names(Chem.AddHs(mol))
        if max(len(n) for n in names) > 4:
            raise CustomCCDError(f"{code}: an atom name exceeds 4 characters (PDB limit)")
        keys[code] = key
    return keys


def q(value):
    """CIF-quote a value; None is the CIF null '?'."""
    return "?" if value is None else cif.quote(str(value))


def hill_formula(mol):
    count = Counter(a.GetSymbol().upper() for a in mol.GetAtoms())
    order = (["C", "H"] + sorted(set(count) - {"C", "H"})) if "C" in count else sorted(count)
    return " ".join(f"{e}{count[e] if count[e] > 1 else ''}" for e in order)


def ligand_block(doc, row, seed):
    """Add one ligand's CCD block to `doc` and return (molecule with hydrogens, atom names). The conformer comes
    from the SMILES (ETKDGv3 with `seed`, then MMFF, or UFF when MMFF lacks parameters).
    """
    code, smiles = row["code"], row["smiles"]
    heavy = heavy_mol(smiles)
    mol = Chem.AddHs(heavy)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(mol, params) != 0:
        raise CustomCCDError(f"{code}: ETKDGv3 embedding failed")
    if AllChem.MMFFHasAllMoleculeParams(mol):
        AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
    else:
        AllChem.UFFOptimizeMolecule(mol, maxIters=2000)
    rdCIPLabeler.AssignCIPLabels(mol)
    kekule = Chem.Mol(mol)
    Chem.Kekulize(kekule, clearAromaticFlags=True)
    names = atom_names(mol)
    pos = mol.GetConformer().GetPositions()
    version = rdBase.rdkitVersion

    b = doc.add_new_block(code)
    chem_comp = {
        "id": code,
        "name": row["name"],
        "type": "NON-POLYMER",
        "pdbx_type": "HETAIN",
        "formula": hill_formula(mol),
        "mon_nstd_parent_comp_id": None,
        "pdbx_synonyms": None,
        "pdbx_formal_charge": Chem.GetFormalCharge(mol),
        "pdbx_initial_date": None,
        "pdbx_modified_date": None,
        "pdbx_ambiguous_flag": "N",
        "pdbx_release_status": "REL",
        "pdbx_replaced_by": None,
        "pdbx_replaces": None,
        "formula_weight": f"{Descriptors.MolWt(mol):.3f}",
        "one_letter_code": None,
        "three_letter_code": code,
        "pdbx_model_coordinates_details": None,
        "pdbx_model_coordinates_missing_flag": "Y",
        "pdbx_ideal_coordinates_details": f"RDKit {version} ETKDGv3 seed {seed} + force-field minimized",
        "pdbx_ideal_coordinates_missing_flag": "N",
        "pdbx_model_coordinates_db_code": None,
        "pdbx_subcomponent_list": None,
        "pdbx_processing_site": None,
    }
    for k, v in chem_comp.items():
        b.set_pair(f"_chem_comp.{k}", q(v))

    atom_cols = [
        "comp_id",
        "atom_id",
        "alt_atom_id",
        "type_symbol",
        "charge",
        "pdbx_align",
        "pdbx_aromatic_flag",
        "pdbx_leaving_atom_flag",
        "pdbx_stereo_config",
        "model_Cartn_x",
        "model_Cartn_y",
        "model_Cartn_z",
        "pdbx_model_Cartn_x_ideal",
        "pdbx_model_Cartn_y_ideal",
        "pdbx_model_Cartn_z_ideal",
        "pdbx_component_atom_id",
        "pdbx_component_comp_id",
        "pdbx_ordinal",
    ]
    loop = b.init_loop("_chem_comp_atom.", atom_cols)
    for i, atom in enumerate(mol.GetAtoms()):
        stereo = atom.GetProp("_CIPCode") if atom.HasProp("_CIPCode") else "N"
        x, y, z = (f"{c:.3f}" for c in pos[i])
        loop.add_row(
            [
                q(v)
                for v in [
                    code,
                    names[i],
                    names[i],
                    atom.GetSymbol().upper(),
                    atom.GetFormalCharge(),
                    1,
                    "Y" if atom.GetIsAromatic() else "N",
                    "N",
                    stereo,
                ]
            ]
            + ["?", "?", "?", x, y, z, q(names[i]), q(code), str(i + 1)]
        )

    bond_cols = [
        "comp_id",
        "atom_id_1",
        "atom_id_2",
        "value_order",
        "pdbx_aromatic_flag",
        "pdbx_stereo_config",
        "pdbx_ordinal",
    ]
    loop = b.init_loop("_chem_comp_bond.", bond_cols)
    for j, (bond, kbond) in enumerate(zip(mol.GetBonds(), kekule.GetBonds())):
        if kbond.GetBondType() not in KEKULE_ORDER:
            raise CustomCCDError(f"{code}: unsupported bond type {kbond.GetBondType()}")
        loop.add_row(
            [
                q(v)
                for v in [
                    code,
                    names[bond.GetBeginAtomIdx()],
                    names[bond.GetEndAtomIdx()],
                    KEKULE_ORDER[kbond.GetBondType()],
                    "Y" if bond.GetIsAromatic() else "N",
                    BOND_STEREO.get(bond.GetStereo(), "N"),
                    j + 1,
                ]
            ]
        )

    inchi_version = Chem.inchi.GetInchiVersion()
    loop = b.init_loop("_pdbx_chem_comp_descriptor.", ["comp_id", "type", "program", "program_version", "descriptor"])
    for dtype, program, pversion, value in [
        ("SMILES", "RDKit", version, smiles),
        ("SMILES_CANONICAL", "RDKit", version, Chem.MolToSmiles(heavy)),
        ("InChI", "InChI", inchi_version, Chem.MolToInchi(heavy)),
        ("InChIKey", "InChI", inchi_version, Chem.MolToInchiKey(heavy)),
    ]:
        loop.add_row([q(v) for v in [code, dtype, program, pversion, value]])
    return mol, names


def check_staged(cif_path, pkl_path, rows, keys, built):
    """Re-read the staged files the way the loader does and check them against the table."""
    import biotite.structure.io.pdbx as pdbx

    ccd_cif = pdbx.CIFFile.read(str(cif_path))
    with open(pkl_path, "rb") as fh:
        mols = pickle.load(fh)
    codes = [r["code"] for r in rows]
    assert list(ccd_cif.keys()) == codes, (list(ccd_cif.keys()), codes)
    assert sorted(mols) == sorted(codes), (sorted(mols), codes)
    for code in codes:
        ref_mol, names = built[code]
        comp = pdbx.get_component(ccd_cif, data_block=code, use_ideal_coord=True)
        assert comp.atom_name.tolist() == names, code
        assert comp.bonds.get_bond_count() == ref_mol.GetNumBonds(), code
        mol = mols[code]
        assert mol.sanitized and mol.ref_conf_type == "rdkit", (code, mol.sanitized, mol.ref_conf_type)
        assert bool(np.all(mol.ref_mask)) and len(mol.ref_mask) == len(names), code
        assert mol.atom_map == {n: i for i, n in enumerate(names)}, code
        assert [a.GetSymbol() for a in mol.GetAtoms()] == [a.GetSymbol() for a in ref_mol.GetAtoms()], code
        got = Chem.MolToInchiKey(Chem.RemoveHs(mol))
        assert got == keys[code], (code, got, keys[code])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    ap.add_argument("--main-ccd", type=Path, default=Path(data_configs["ccd_components_file"]))
    ap.add_argument("--out-cif", type=Path, default=Path(data_configs["ccd_custom_components_file"]))
    ap.add_argument("--out-pkl", type=Path, default=Path(data_configs["ccd_custom_components_rdkit_mol_file"]))
    ap.add_argument("--seed", type=int, default=0, help="ETKDGv3 seed for the ideal coordinates")
    ap.add_argument("--force", action="store_true", help="replace existing custom outputs")
    a = ap.parse_args()

    out_txt = a.out_cif.with_suffix(".txt")  # precompute_ccd_mol writes <cif stem>.txt
    main_files = {
        Path(data_configs["ccd_components_file"]).resolve(),
        a.main_ccd.resolve(),
        Path(data_configs["ccd_components_rdkit_mol_file"]).resolve(),
    }
    for p in (a.out_cif, a.out_pkl, out_txt):
        if p.name in MAIN_CACHE_NAMES or p.resolve() in main_files:
            raise CustomCCDError(f"refusing to write {p}: that is a main-CCD cache file")
    if a.out_pkl != Path(f"{a.out_cif}.rdkit_mol.pkl"):
        print(f"WARNING: {a.out_pkl} is not <out-cif>.rdkit_mol.pkl; point the config keys at both paths")
    existing = [p for p in (a.out_cif, a.out_pkl, out_txt) if p.exists()]
    if existing and not a.force:
        raise CustomCCDError(f"outputs exist ({[str(p) for p in existing]}); pass --force to rebuild")

    rows = read_table(a.table)
    print(f"table {a.table}: {len(rows)} ligands")
    if a.out_cif.exists():  # a versioned CCD supplement also holds wwPDB codes
        with open(a.out_cif) as fh:
            foreign = sorted({line[5:].strip() for line in fh if line.startswith("data_")} - {r["code"] for r in rows})
        if foreign:
            raise CustomCCDError(
                f"{a.out_cif} also holds codes not in the table ({foreign[:5]}...): it is a versioned "
                "CCD supplement and is never rebuilt from the table; pass a new --out-cif"
            )
    main_codes, main_inchikeys = scan_main_ccd(a.main_ccd)
    print(f"main CCD {a.main_ccd}: {len(main_codes)} codes, {len(main_inchikeys)} distinct InChIKeys")
    keys = validate_rows(rows, main_codes, main_inchikeys)

    a.out_cif.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".custom_ccd_staging_", dir=a.out_cif.parent))
    try:
        st_cif, st_pkl = stage / a.out_cif.name, stage / a.out_pkl.name
        doc, built = cif.Document(), {}
        for row in rows:
            built[row["code"]] = ligand_block(doc, row, a.seed)
        opts = cif.WriteOptions()
        opts.misuse_hash = True
        opts.align_pairs = 48
        opts.align_loops = 30
        doc.write_file(str(st_cif), opts)
        precompute_ccd_mol(st_cif, st_pkl, num_cpu=1)
        check_staged(st_cif, st_pkl, rows, keys, built)
        for src, dst in ((st_pkl, a.out_pkl), (st_cif, a.out_cif), (st_cif.with_suffix(".txt"), out_txt)):
            os.replace(src, dst)
    finally:
        shutil.rmtree(stage, ignore_errors=True)

    for row in rows:
        mol, _ = built[row["code"]]
        print(
            f"{row['code']}\t{keys[row['code']]}\theavy={mol.GetNumHeavyAtoms()}\tatoms={mol.GetNumAtoms()}"
            f"\tbonds={mol.GetNumBonds()}\t{row['name']}"
        )
    print(f"wrote {a.out_cif}\nwrote {a.out_pkl}\nwrote {out_txt}")


if __name__ == "__main__":
    main()
