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

"""Custom-ligand CCD extension (nucleo/data/core/ccd.py + scripts/gen_custom_ccd.py).

(a) The deployed custom files resolve every table code (za1) through every CCD reader: the ccd.py loaders, the CIF
    writer's chem_comp block and the inference CCD_ path. A versioned
    supplement carries each table entry unchanged and adds official wwPDB codes, which must resolve through the
    loaders too.
(b) For main-CCD codes every reader's output is identical with the extension OFF and ON.
(c) The collision guards fire: generator validation, output-path refusal, and main-wins in the loader.
Each configuration runs in its own subprocess because the loaders cache per process and load the 500 MB main
CCD. Run on a compute node: python -m pytest tests/test_custom_ccd.py. tests/data/dataset_ccd_codes.txt lists
every residue code of the training and test mmCIFs.
"""

import json
import os
import pickle
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
CUSTOM = {"za1": (30, 33)}  # code -> (heavy atoms, heavy-heavy bonds)
TABLE = REPO / "release_data/custom_ccd/custom_ligands.tsv"
DATASET_CODES = REPO / "tests/data/dataset_ccd_codes.txt"
N_RANDOM = os.environ.get("CUSTOM_CCD_TEST_N_RANDOM", "3000")  # "all" compares every main-CCD code
COLLIDE_CODES = ["ATP", "BNZ", "za1"]


# ----------------------------------------------------------------------------------------------- worker side
def _call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except Exception as e:  # recorded, so every configuration must fail the same way
        return ("EXC", type(e).__name__, str(e)[:300])


def _canon(x):
    """Plain, comparable form of a loader output (deep: annotations, coords, bonds, extra attributes)."""
    from biotite.structure import AtomArray
    from rdkit import Chem

    if isinstance(x, AtomArray):
        skip = {"_annot", "_coord", "_bonds", "_array_length"}
        return {
            "len": x.array_length(),
            "coord": np.array(x.coord),
            "annot": {k: np.array(x.get_annotation(k)) for k in x.get_annotation_categories()},
            "bonds": None if x.bonds is None else x.bonds.as_array(),
            "attrs": {k: _canon(v) for k, v in vars(x).items() if k not in skip},
        }
    if isinstance(x, Chem.Mol):
        try:
            smiles = Chem.MolToSmiles(Chem.Mol(x))
        except Exception as e:
            smiles = ("EXC", type(e).__name__)
        return {
            "binary": x.ToBinary(Chem.PropertyPickleOptions.AllProps),
            "pyattrs": {k: _canon(v) for k, v in vars(x).items()},
            "symbols": [a.GetSymbol() for a in x.GetAtoms()],
            "names": [a.GetProp("name") if a.HasProp("name") else None for a in x.GetAtoms()],
            "confs": [(c.GetId(), c.GetPositions()) for c in x.GetConformers()],
            "smiles": smiles,
        }
    if isinstance(x, dict):
        return {k: _canon(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_canon(v) for v in x)
    return x


def _record(ccd, code):
    ccd_cif = ccd.biotite_load_ccd_cif()
    rec = {"in_cif": code in ccd_cif}
    rec["block"] = _call(lambda: ccd_cif[code].serialize()) if rec["in_cif"] else None
    rec["aa"] = _canon(_call(ccd.get_component_atom_array, code))
    rec["aa_leaving"] = _canon(_call(ccd.get_component_atom_array, code, keep_leaving_atoms=True))
    rec["aa_all"] = _canon(_call(ccd.get_component_atom_array, code, keep_leaving_atoms=True, keep_hydrogens=True))
    rec["one_letter"] = _call(ccd.get_one_letter_code, code)
    rec["mol_type"] = _call(ccd.get_mol_type, code)
    rec["mol"] = _canon(_call(ccd.get_component_rdkit_mol, code))  # before get_ccd_ref_info, which sanitizes it
    # get_substructure_perms subsamples >1000 permutations with the global numpy RNG: seed it identically.
    np.random.seed(0)
    rec["ref_info"] = _canon(_call(ccd.get_ccd_ref_info, code))
    np.random.seed(0)
    rec["ref_info_noperm"] = _canon(_call(ccd.get_ccd_ref_info, code, return_perm=False))
    return rec


def _dump(cfg):
    from nucleo.data import utils
    from nucleo.data.core import ccd

    utils.biotite_load_ccd_cif = ccd.biotite_load_ccd_cif  # the CIF writer reads the CCD through this name

    def chem_comp(codes):
        fake = SimpleNamespace(atom_array=SimpleNamespace(res_name=np.array(codes)))
        cat = _call(utils.CIFWriter._get_chem_comp_block, fake)
        return cat if isinstance(cat, tuple) else {k: cat[k].as_array().tolist() for k in cat.keys()}

    out = {"main": {c: _record(ccd, c) for c in cfg["codes"]}}
    out["custom"] = {c: _record(ccd, c) for c in cfg.get("supp_codes", list(CUSTOM))}
    out["keys"] = list(ccd.biotite_load_ccd_cif().keys())
    out["chem_comp_main"] = chem_comp(cfg["codes"])
    out["chem_comp_custom"] = chem_comp(list(CUSTOM))
    out["sequence"] = ccd.res_names_to_sequence(cfg["codes"])
    if cfg.get("extras"):
        from nucleo.data.inference import json_parser

        out["json"] = {}
        for code, smiles in _table_smiles().items():
            ccd_arr = json_parser.build_ligand({"ligand": {"ligand": f"CCD_{code}", "count": 1}})["atom_array"]
            smi_arr = json_parser.smiles_to_atom_info(smiles)["atom_array"]
            smi_arr = smi_arr[smi_arr.element != "H"]
            out["json"][code] = {
                "ccd_names": ccd_arr.atom_name.tolist(),
                "smiles_names": smi_arr.atom_name.tolist(),
                "ccd_elements": ccd_arr.element.tolist(),
                "smiles_elements": smi_arr.element.tolist(),
                "ref_mask": ccd_arr.ref_mask.tolist(),
                "ref_pos": np.array(ccd_arr.ref_pos),
            }
    return out


def _table_smiles():
    import csv

    with open(TABLE, newline="") as fh:
        return {r["code"]: r["smiles"] for r in csv.DictReader(fh, delimiter="\t")}


def _worker(cfg):
    from configs.configs_data import data_configs

    data_configs["ccd_custom_components_file"] = cfg["custom_cif"]
    data_configs["ccd_custom_components_rdkit_mol_file"] = cfg["custom_pkl"]
    out = _dump(cfg)
    with open(cfg["out"], "wb") as fh:
        pickle.dump(out, fh)


# ------------------------------------------------------------------------------------------------- test side
def _diff(a, b, path="", out=None):
    out = [] if out is None else out
    if len(out) >= 20:
        return out
    if type(a) is not type(b):
        out.append(f"{path}: type {type(a).__name__} vs {type(b).__name__}")
    elif isinstance(a, dict):
        if list(a) != list(b):
            out.append(f"{path}: keys {list(a)[:8]} vs {list(b)[:8]}")
        else:
            for k in a:
                _diff(a[k], b[k], f"{path}/{k}", out)
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b):
            out.append(f"{path}: len {len(a)} vs {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                _diff(x, y, f"{path}[{i}]", out)
    elif isinstance(a, np.ndarray):
        if a.dtype != b.dtype or a.shape != b.shape:
            out.append(f"{path}: {a.dtype}{a.shape} vs {b.dtype}{b.shape}")
        elif not np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"):
            out.append(f"{path}: array values differ")
    elif isinstance(a, float) and np.isnan(a) and np.isnan(b):
        pass
    elif a != b:
        out.append(f"{path}: {str(a)[:80]!r} vs {str(b)[:80]!r}")
    return out


def _deployed():
    from configs.configs_data import data_configs

    return data_configs["ccd_custom_components_file"], data_configs["ccd_custom_components_rdkit_mol_file"]


def _supplement_codes(cif_path):
    """Block codes of the deployed file in order: the table's codes, then any official wwPDB codes a versioned
    supplement adds."""
    with open(cif_path) as fh:
        return [line[5:].strip() for line in fh if line.startswith("data_")]


def _sample_codes():
    from configs.configs_data import data_configs

    with open(data_configs["ccd_components_file"]) as fh:
        main = [line[5:].strip() for line in fh if line.startswith("data_")]
    codes = set(main) if N_RANDOM == "all" else set(random.Random(0).sample(main, int(N_RANDOM)))
    codes |= {"ATP", "BNZ"}
    if DATASET_CODES.exists():
        codes |= {c.strip() for c in open(DATASET_CODES) if c.strip()}
    return sorted(codes)


@pytest.fixture(scope="session")
def runs(tmp_path_factory):
    import biotite.structure.io.pdbx as pdbx

    cif_path, pkl_path = _deployed()
    if not (os.path.isfile(cif_path) and os.path.isfile(pkl_path)):
        pytest.skip("custom CCD files not built (python scripts/gen_custom_ccd.py)")
    tmp = tmp_path_factory.mktemp("custom_ccd")
    codes = _sample_codes()

    # Custom files that try to shadow main codes: ATP carries za1's block and mol.
    custom = pdbx.CIFFile.read(cif_path)
    collide = pdbx.CIFFile()
    collide["ATP"] = custom["za1"]
    collide["za1"] = custom["za1"]
    collide.write(str(tmp / "collide.cif"))
    with open(pkl_path, "rb") as fh:
        mols = pickle.load(fh)
    with open(tmp / "collide.cif.rdkit_mol.pkl", "wb") as fh:
        pickle.dump({"ATP": mols["za1"], "za1": mols["za1"]}, fh)

    absent = (str(tmp / "absent.cif"), str(tmp / "absent.cif.rdkit_mol.pkl"))
    supp_codes = _supplement_codes(cif_path)
    assert set(CUSTOM) <= set(supp_codes), supp_codes
    cfgs = {
        "off": {"custom_cif": absent[0], "custom_pkl": absent[1], "codes": codes},
        "on": {"custom_cif": cif_path, "custom_pkl": pkl_path, "codes": codes, "extras": True},
        "collide": {
            "custom_cif": str(tmp / "collide.cif"),
            "custom_pkl": str(tmp / "collide.cif.rdkit_mol.pkl"),
            "codes": COLLIDE_CODES,
        },
    }
    procs, env = {}, {**os.environ, "PYTHONHASHSEED": "0"}
    for name, cfg in cfgs.items():
        wdir = tmp / name
        wdir.mkdir()
        cfg.update(out=str(wdir / "out.pkl"), tmpdir=str(wdir), supp_codes=supp_codes)
        (wdir / "cfg.json").write_text(json.dumps(cfg))
        with open(wdir / "stderr.txt", "w") as err:
            procs[name] = subprocess.Popen(
                [sys.executable, __file__, str(wdir / "cfg.json")],
                cwd=str(REPO),
                stdout=subprocess.DEVNULL,
                stderr=err,
                env=env,
            )
    res = {"codes": codes, "supp_codes": supp_codes}
    for name, proc in procs.items():
        rc = proc.wait()
        stderr = (tmp / name / "stderr.txt").read_text()
        assert rc == 0, f"worker {name} failed:\n{stderr[-3000:]}"
        with open(tmp / name / "out.pkl", "rb") as fh:
            res[name] = pickle.load(fh)
        res[f"{name}_stderr"] = stderr
    return res


def test_sample_is_large_and_covers_dataset(runs):
    codes = set(runs["codes"])
    assert len(codes) >= 2000 + 2
    assert DATASET_CODES.exists(), f"{DATASET_CODES} missing"
    dataset = {c.strip() for c in open(DATASET_CODES) if c.strip()}
    assert dataset <= codes
    # Guard against a vacuous comparison: the compared outputs must be real objects, not recorded exceptions. Codes
    # newer than the main CCD in use (the README's v20240608 lacks some dataset codes) have no entry to compare.
    main = runs["off"]["main"]
    present = [c for c in codes if main[c]["in_cif"]]
    assert len(present) >= 2000, len(present)
    for field in ("block", "aa", "mol", "ref_info"):
        real = sum(isinstance(main[c][field], (dict, str)) and bool(main[c][field]) for c in present)
        assert real >= 0.99 * len(present), (field, real, len(present))
    assert isinstance(runs["off"]["chem_comp_main"], dict) and len(runs["off"]["chem_comp_main"]["id"]) > 0
    print(
        f"{len(codes)} codes compared; {len(dataset)} from the dataset, "
        f"{sum(not runs['off']['main'][c]['in_cif'] for c in codes)} not in the main CCD"
    )


def test_main_ccd_outputs_unchanged_by_extension(runs):
    base, new = runs["off"], runs["on"]
    diffs = []
    for code in runs["codes"]:
        diffs += [f"{code}: {d}" for d in _diff(base["main"][code], new["main"][code])]
        if len(diffs) >= 20:
            break
    diffs += _diff(base["chem_comp_main"], new["chem_comp_main"], "chem_comp_main")
    diffs += _diff(base["sequence"], new["sequence"], "sequence")
    assert not diffs, "\n".join(diffs)
    assert new["keys"] == base["keys"] + runs["supp_codes"]


def test_custom_codes_unknown_without_extension(runs):
    for code in runs["supp_codes"]:
        rec = runs["off"]["custom"][code]
        assert (rec["in_cif"], rec["aa"], rec["mol"], rec["ref_info"]) == (False, None, None, {})
        assert (rec["mol_type"], rec["one_letter"]) == ("ligand", None)


def test_custom_codes_resolve_through_loaders(runs):
    from rdkit import Chem

    on, smiles = runs["on"], _table_smiles()
    for code, (n_heavy, n_bonds) in CUSTOM.items():
        rec = on["custom"][code]
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles[code]))
        assert rec["in_cif"] and rec["mol_type"] == "ligand" and rec["one_letter"] is None

        aa = rec["aa"]
        assert aa["len"] == n_heavy and aa["bonds"].shape[0] == n_bonds
        assert aa["annot"]["element"].tolist() == [a.GetSymbol().upper() for a in mol.GetAtoms()][:n_heavy]
        assert len(set(aa["annot"]["atom_name"].tolist())) == n_heavy
        assert not aa["annot"]["leaving_atom_flag"].any() and aa["attrs"]["central_to_leaving_groups"] == {}
        assert _diff(rec["aa_leaving"], aa) == []
        assert rec["aa_all"]["len"] == mol.GetNumAtoms() and rec["aa_all"]["bonds"].shape[0] == mol.GetNumBonds()

        attrs = rec["mol"]["pyattrs"]
        assert attrs["sanitized"] and attrs["ref_conf_type"] == "rdkit" and attrs["ref_mask"].all()
        assert attrs["atom_map"] == {n: i for i, n in enumerate(rec["aa_all"]["annot"]["atom_name"].tolist())}

        ref = rec["ref_info"]
        assert ref["ccd"] == code and ref["mask"].all() and ref["coord"].shape == (mol.GetNumAtoms(), 3)
        assert (np.abs(ref["coord"][:n_heavy]).sum(axis=1) > 0).all()
        assert ref["perm"].shape[0] == mol.GetNumAtoms() and ref["perm"].shape[1] >= 1  # H rows are identity
        print(
            f"{code}: {n_heavy} heavy / {mol.GetNumAtoms()} atoms, {n_bonds} heavy bonds, "
            f"{ref['perm'].shape[1]} permutations"
        )

    def by_id(cat):
        return {r["id"]: r for r in (dict(zip(cat, vals)) for vals in zip(*cat.values()))}

    rows = by_id(on["chem_comp_custom"])
    assert rows["za1"]["name"] == "CASP17 M2415 splicing modulator (branaplam-class)"
    assert rows["za1"]["formula"] == "C21 H28 N8 O" and rows["za1"]["type"] == "NON-POLYMER"
    off = by_id(runs["off"]["chem_comp_custom"])
    assert off["za1"]["name"] == off["za1"]["formula"] == "?"  # what the CIF writer writes without the extension


def test_official_supplement_codes_resolve_through_loaders(runs):
    """Codes a versioned supplement adds after the table's (official wwPDB codes): each block is served as written
    and resolves through every loader with a full, non-zero reference conformer."""
    import biotite.structure.io.pdbx as pdbx

    official = [c for c in runs["supp_codes"] if c not in CUSTOM]
    if not official:
        pytest.skip("the deployed file holds only the SMILES ligands")
    deployed = pdbx.CIFFile.read(_deployed()[0])
    for code in official:
        rec = runs["on"]["custom"][code]
        assert rec["in_cif"] and rec["block"] == deployed[code].serialize(), code
        aa = rec["aa"]
        assert isinstance(aa, dict) and aa["len"] > 0, (code, aa)
        assert rec["mol_type"] in ("protein", "rna", "dna", "ligand"), code
        attrs = rec["mol"]["pyattrs"]
        assert set(attrs["atom_map"]) == set(rec["aa_all"]["annot"]["atom_name"].tolist()), code
        ref = rec["ref_info"]
        assert ref["ccd"] == code and ref["mask"].all(), code
        heavy = [attrs["atom_map"][n] for n in aa["annot"]["atom_name"].tolist()]
        assert (np.abs(ref["coord"][heavy]).sum(axis=1) > 0).all(), code
        print(
            f"{code}: {rec['mol_type']}, {aa['len']} heavy / {rec['aa_all']['len']} atoms, conformer "
            f"{attrs['ref_conf_type']}:{attrs['ref_conf_id']}, sanitized {attrs['sanitized']}"
        )


def test_inference_ccd_path_matches_smiles_path(runs):
    for code, (n_heavy, _) in CUSTOM.items():
        j = runs["on"]["json"][code]
        assert j["ccd_names"] == j["smiles_names"] and len(j["ccd_names"]) == n_heavy
        assert j["ccd_elements"] == j["smiles_elements"]
        assert all(m == 1 for m in j["ref_mask"]) and (np.abs(j["ref_pos"]).sum(axis=1) > 0).all()


def test_loader_collision_main_wins(runs):
    col, base, on = runs["collide"], runs["off"], runs["on"]
    for code in ("ATP", "BNZ"):
        assert _diff(base["main"][code], col["main"][code]) == [], code
    assert _diff(on["custom"]["za1"], col["main"]["za1"]) == []
    assert col["keys"] == base["keys"] + ["za1"]
    assert "custom CCD code ATP is in the main CCD; keeping the main entry" in runs["collide_stderr"]
    assert "custom CCD code ATP is in the main rdkit-mol cache" in runs["collide_stderr"]


def _gen():
    sys.path.insert(0, str(REPO / "scripts"))
    import gen_custom_ccd

    return gen_custom_ccd


@pytest.fixture(scope="module")
def main_scan():
    from configs.configs_data import data_configs

    return _gen().scan_main_ccd(data_configs["ccd_components_file"])


@pytest.mark.data("ccd")
def test_generator_validation_guards(main_scan):
    gen = _gen()
    codes, keys = main_scan
    rows = gen.read_table(TABLE)
    assert gen.validate_rows(rows, codes, keys) == {"za1": "KVQBDDYCIVBEGF-UHFFFAOYSA-N"}
    za1 = rows[0]
    free = next(
        f"z{x}{y}"
        for x in "abcdefghijklmnopqrstuvwxyz"
        for y in "0123456789"
        if f"Z{x.upper()}{y}" not in codes and f"z{x}{y}" not in CUSTOM
    )
    bad = [
        ({**za1, "code": "ATP"}, "must be 3 chars"),
        ({**za1, "code": "atp"}, "ATP is a main-CCD code"),
        ({**za1, "code": "l01"}, "must be 3 chars"),
        ({**za1, "code": "za"}, "must be 3 chars"),
        ({**za1, "code": "za00"}, "must be 3 chars"),
        ({**za1, "code": free, "smiles": "c1ccccc1"}, r"already in the main CCD as \['BNZ'"),
        ({**za1, "code": free, "smiles": "CC(N)C(=O)O"}, "stereo unspecified"),
        ({**za1, "code": free, "smiles": "CCO.O"}, "fragments"),
        ({**za1, "code": free, "smiles": "not a smiles"}, "cannot parse"),
    ]
    for row, match in bad:
        with pytest.raises(gen.CustomCCDError, match=match):
            gen.validate_rows([row], codes, keys)
    with pytest.raises(gen.CustomCCDError, match="appears twice"):
        gen.validate_rows([za1, za1], codes, keys)
    with pytest.raises(gen.CustomCCDError, match="duplicates another table row"):
        gen.validate_rows([za1, {**za1, "code": free}], codes, keys)


@pytest.mark.data("ccd")
def test_generator_refuses_main_cache_and_existing_outputs(tmp_path):
    from configs.configs_data import data_configs

    script = [sys.executable, str(REPO / "scripts/gen_custom_ccd.py")]
    # Existing outputs in tmp_path: the default outputs may not exist (a fresh data root), and the script would build them.
    existing = tmp_path / "existing.cif"
    for p in (existing, Path(f"{existing}.rdkit_mol.pkl"), existing.with_suffix(".txt")):
        p.write_text("")
    for args, msg in [
        (["--out-cif", str(tmp_path / "components.cif")], "that is a main-CCD cache file"),
        (["--out-cif", data_configs["ccd_components_file"]], "that is a main-CCD cache file"),
        (["--out-pkl", data_configs["ccd_components_rdkit_mol_file"]], "that is a main-CCD cache file"),
        (["--out-cif", str(existing), "--out-pkl", f"{existing}.rdkit_mol.pkl"], "pass --force to rebuild"),
    ]:
        r = subprocess.run(script + args, capture_output=True, text=True, cwd=str(REPO))
        assert r.returncode != 0 and msg in r.stderr, (args, r.stderr[-500:])
    cif_path, pkl_path = _deployed()
    if os.path.isfile(cif_path) and set(_supplement_codes(cif_path)) - set(CUSTOM):
        # --force must not shrink a versioned supplement back to the table (run on a copy, never the deployed file).
        copy = tmp_path / "supplement.cif"
        copy.write_bytes(Path(cif_path).read_bytes())
        Path(f"{copy}.rdkit_mol.pkl").write_bytes(Path(pkl_path).read_bytes())
        before = copy.read_bytes()
        r = subprocess.run(
            script + ["--force", "--out-cif", str(copy), "--out-pkl", f"{copy}.rdkit_mol.pkl"],
            capture_output=True,
            text=True,
            cwd=str(REPO),
        )
        assert r.returncode != 0 and "versioned CCD supplement" in r.stderr, r.stderr[-500:]
        assert copy.read_bytes() == before


def test_deployed_files_are_reproducible_from_table(tmp_path):
    cif_path, pkl_path = _deployed()
    if not os.path.isfile(cif_path):
        pytest.skip("custom CCD files not built")
    out = tmp_path / "custom_components.cif"
    subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts/gen_custom_ccd.py"),
            "--out-cif",
            str(out),
            "--out-pkl",
            f"{out}.rdkit_mol.pkl",
        ],
        check=True,
        cwd=str(REPO),
        capture_output=True,
    )
    # The deployed file (a versioned supplement adds official wwPDB blocks) carries each table entry unchanged.
    import biotite.structure.io.pdbx as pdbx

    rebuilt_cif, deployed_cif = pdbx.CIFFile.read(str(out)), pdbx.CIFFile.read(cif_path)
    for code in rebuilt_cif:
        assert code in deployed_cif and rebuilt_cif[code].serialize() == deployed_cif[code].serialize(), code
    with open(f"{out}.rdkit_mol.pkl", "rb") as fh:
        rebuilt = pickle.load(fh)
    with open(pkl_path, "rb") as fh:
        deployed = pickle.load(fh)
    assert list(rebuilt) == list(CUSTOM) and set(rebuilt) <= set(deployed)
    # The reference conformer (unseeded ETKDG, as for the main cache) depends on the build order, so it is reproducible
    # only when the deployed file was built from exactly this table; a file built from a longer table (custom codes
    # beyond the table's) must match in everything else.
    same_table = [c for c in _supplement_codes(cif_path) if c.startswith("z")] == list(CUSTOM)
    for code in rebuilt:
        a, b = _canon(rebuilt[code]), _canon(deployed[code])
        if not same_table:
            a, b = ({k: v for k, v in m.items() if k not in ("binary", "confs", "pyattrs")} for m in (a, b))
        assert _diff(a, b) == [], code


if __name__ == "__main__":
    _worker(json.loads(Path(sys.argv[1]).read_text()))
