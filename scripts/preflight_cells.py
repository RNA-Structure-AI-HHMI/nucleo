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

"""Preflight of the RNA PDB training cell (train_pdb) before a launch.

Parses the config exactly as runner/train_rna.py does (configs_base + configs_data + the same CLI flags), builds the
train_pdb cell (when train_sets has it) through the real get_dataloaders, alone (per-cell telemetry from its own log
records and objects) and then all train_sets together (the run's mixture), and prints per cell:
  - pool units / PDBs, the anchor / aid / strip pool filters, the weight diag line (collapse, cap, NMR / EM factors);
  - exclude_pdb_ids: requested, removed rows / PDBs, ids not in the pool (a warning, not a failure);
  - templates: dir, gate, GT floor, dedup, pool size; per-chain files of the pool PDBs and how many keep >= 1 slot
    after gate -> floor -> dedup (read with the featurizer's own loader);
  - MSAs: the RNA and protein stores the featurizer reads, and their STATUS restricted to the pool's entities;
  - the ion strip: codes, whitelist entries / instances, keep prob, the whitelist-vs-pkl check line.
It fails (exit 1) on any contract problem: a build error, a declared path that does not exist, an empty pool, a
featurizer whose settings differ from the cell's base_info, a missing weight diag line, an MSA store that is not the
featurizer's, a joint build whose per-cell weights do not sum to the cell weights.

usage (LSF; nucleo; PYTHONPATH = the repo; PYTHONHASHSEED=0):
  python scripts/preflight_cells.py [--json OUT] [<train_rna.py config flags> ...]
Defaults: --data.train_sets train_pdb --data.train_sampler.train_sample_weights 1 (a placeholder for the joint
build, not a mixture) --data.test_sets none --data.num_dl_workers 0. Flags given later win, e.g. the run's own
train_sets / weights, --data.train_pdb.base_info.exclude_pdb_ids 1ABC,2XYZ.
"""

import argparse
import copy
import json
import logging
import os
import re
import sys
import time
from collections import Counter

import pandas as pd

DEFAULTS = [
    "--data.train_sets",
    "train_pdb",
    "--data.train_sampler.train_sample_weights",
    "1",
    "--data.test_sets",
    "none",
    "--data.num_dl_workers",
    "0",
]
CELLS = ("train_pdb",)


class Capture(logging.Handler):
    def __init__(self):
        super().__init__(logging.INFO)
        self.records = []

    def emit(self, record):
        self.records.append((record.levelname, record.getMessage()))


def parse(extra):
    from configs.configs_base import configs as cb
    from configs.configs_data import data_configs
    from nucleo.config import parse_configs

    args = DEFAULTS + extra
    return parse_configs({**cb, "data": data_configs}, " ".join(args), fill_required_with_null=True), args


def build(configs, train_sets, weights):
    """Build the training loader for `train_sets` at `weights` on a copy of `configs`; returns (configs, loader,
    log records captured during the build, seconds).
    """
    from nucleo.data.dataloader_rna import get_dataloaders

    c = copy.deepcopy(configs)
    c.data.train_sets = list(train_sets)
    c.data.train_sampler.train_sample_weights = list(weights)
    cap = Capture()
    logging.getLogger().addHandler(cap)
    t0 = time.time()
    try:
        dl, _ = get_dataloaders(c, world_size=1, seed=0)
    finally:
        logging.getLogger().removeHandler(cap)
    return c, dl, cap.records, time.time() - t0


def grep(records, pattern, level=None):
    rx = re.compile(pattern)
    return [m for lv, m in records if rx.search(m) and (level is None or lv == level)]


def status_counts(store_root, store, pool_pdbs):
    """<store>_STATUS.tsv beside the store dir: per status, the keys with an entity of a pool PDB."""
    p = os.path.join(store_root, f"{store}_STATUS.tsv")
    if not os.path.isfile(p):
        return {"status_file": p, "missing": True}
    df = pd.read_csv(p, sep="\t", dtype=str, keep_default_na=False)
    pool = df[df["entities"].map(lambda e: any(x.split("_")[0].lower() in pool_pdbs for x in e.split(",") if x))]
    return {
        "status_file": p,
        "keys_total": len(df),
        "keys_pool": len(pool),
        "pool_by_status": dict(Counter(pool["status"]).most_common()),
    }


def template_coverage(tf, pool_pdbs):
    """Per-chain files of the pool PDBs in the featurizer's dir, read with its own loader (gate -> floor -> dedup)."""
    from nucleo.data.conditioning.template_csv import TEMPLATE_FILE_SUFFIXES

    d = tf.templates_dir
    files = []
    for name in os.listdir(d):
        stem = next((name[: -len(s)] for s in TEMPLATE_FILE_SUFFIXES if name.endswith(s)), None)
        if stem and "_" in stem and stem.split("_")[0].lower() in pool_pdbs:
            files.append(name)
    n_slots = []
    for name in sorted(files):
        n_slots.append(len(tf._load_templates_from_path(d / name)))
    with_slot = sum(n > 0 for n in n_slots)
    pdbs_with = {f.split("_")[0].lower() for f, n in zip(sorted(files), n_slots) if n > 0}
    pool_cap = tf.max_template_pool or 40
    return {
        "dir": str(d),
        "chain_files": len(files),
        "files_with_usable_slot": with_slot,
        "pool_pdbs_with_usable_slot": len(pdbs_with),
        "pool_pdbs": len(pool_pdbs),
        "mean_usable_slots_in_pool": round(sum(min(n, pool_cap) for n in n_slots) / max(with_slot, 1), 2),
    }


def _config_strings(node, prefix=""):
    """(dotted key, value) of every string (and every string in a list) under a config node."""
    from ml_collections.config_dict import ConfigDict

    for k, v in node.items():
        key = f"{prefix}{k}"
        if isinstance(v, (ConfigDict, dict)):
            yield from _config_strings(v, key + ".")
        elif isinstance(v, str):
            yield key, v
        elif isinstance(v, (list, tuple)):
            for x in v:
                if isinstance(x, str):
                    yield key, x


def cell_report(name, c, dl, records, seconds, problems):
    """The report dict of one built cell (pool size, paths, templates, MSAs, ion strip); each failed check is
    appended to `problems`.
    """
    cell = getattr(c.data, name)
    bi = cell.base_info
    ds = dl.dataset.datasets[0]
    base = ds.base_dataset
    pool = base.indices_list
    pool_pdbs = set(pool["pdb_id"].astype(str).str.lower())
    rep = {"cell": name, "build_s": round(seconds, 1), "pool_units": len(pool), "pool_pdbs": len(pool_pdbs)}

    def bad(msg):
        problems.append(f"{name}: {msg}")

    if not len(pool):
        bad("empty pool")
    # paths: every declared path exists
    for k, v in _config_strings(cell):
        if v.startswith("/") and not os.path.exists(v):
            bad(f"declared path does not exist: {k} = {v}")
    # pool filters + weights
    rep["pool_filters"] = (
        grep(records, r"^\[require_rna_anchor\]")
        + grep(records, r"^\[drop_aid_ligand_anchors\]")
        + grep(records, r"^\[strip_ligand_codes\]")
        + grep(records, r"filtered by n_token")
    )
    diag = grep(records, rf"\[cluster reweight\] {re.escape(name)}: n_units=")
    rep["weights"] = diag
    if len(diag) != 1 or f"n_units={len(pool)} " not in diag[0]:
        bad(f"weight diag line missing or not over the pool: {diag}")
    rep["exclude_pdb_ids"] = base.exclude_info
    if base.exclude_info and base.exclude_info["not_in_pool"]:
        rep["exclude_warning"] = grep(records, r"\[exclude_pdb_ids\].*not in this cell's pool")
    # templates
    tf = base.template_featurizer
    templates_off = not any(bool(c.data.template.get(k, False)) for k in ("enable_3D", "enable_contact")) and not (
        float(c.data.template.get("leak_atom_template_probability", 0.0) or 0.0) > 0
    )
    if tf is None and templates_off:  # a sequence-only run: no featurizer is right
        rep["templates"] = "off"
    elif tf is None:
        bad("no template featurizer")
    else:
        want = {
            "templates_dir": os.path.realpath(str(bi.templates_dir_mmseqs)),
            "gate_feature": bi.template_gate_feature,
            "min_similarity": float(bi.template_min_similarity),
            "min_aligned": int(bi.template_min_aligned),
            "min_aligned_frac": float(bi.template_min_aligned_frac),
            "max_template_pool": int(bi.template_pool_size),
            "gt_floor": {k: float(v) for k, v in bi.template_gt_floor.items()},
            "dedup_identical": bool(bi.template_dedup_identical),
        }
        got = {
            "templates_dir": os.path.realpath(str(tf.templates_dir)),
            "gate_feature": tf.gate_feature,
            "min_similarity": tf.min_similarity,
            "min_aligned": tf.min_aligned,
            "min_aligned_frac": tf.min_aligned_frac,
            "max_template_pool": tf.max_template_pool,
            "gt_floor": dict(tf.gt_floor) if tf.gt_floor else None,
            "dedup_identical": tf.dedup_identical,
        }
        if got != want:
            bad(f"template featurizer settings {got} != base_info {want}")
        rep["templates"] = {
            **got,
            **template_coverage(tf, pool_pdbs),
            "init_check": grep(records, r"template_gt_floor: .* covers the pool"),
        }
        if not rep["templates"]["init_check"]:
            bad("no template_gt_floor construction-check line")
    # MSAs
    mf = base.msa_featurizer
    sel = str(cell.msa.rna.rna_msa_dir)
    msa_off = (
        mf is None and not c.data.msa.enable and not c.data.msa.enable_rna_msa
    )  # sequence-only: no featurizer is right
    if not msa_off and (mf is None or mf.rna_mgr.raw_paths != [sel]):
        bad(f"RNA MSA featurizer reads {None if mf is None else mf.rna_mgr.raw_paths}, the cell declares {sel}")
    prot_dir = str(cell.msa.prot.pdb_mmseqs_dir)
    if not msa_off and (mf is None or mf.prot_mgr.raw_paths != [prot_dir]):
        bad(f"protein MSA featurizer reads {None if mf is None else mf.prot_mgr.raw_paths}, cell declares {prot_dir}")
    rep["msa"] = {
        "rna_store_read": sel,
        "prot_depth_cap_with_rna": mf.prot_depth_cap_with_rna if mf else None,
        "rna": status_counts(os.path.dirname(sel), "RNA_MSA", pool_pdbs),
        "protein": status_counts(os.path.dirname(prot_dir), "protein_MSA", pool_pdbs),
    }
    if mf is not None and mf.prot_depth_cap_with_rna != int(bi.prot_msa_depth_cap_with_rna):
        bad(f"protein depth cap {mf.prot_depth_cap_with_rna} != base_info {bi.prot_msa_depth_cap_with_rna}")
    # ion strip
    rep["strip"] = {
        "codes": len(base.strip_codes or ()),
        "whitelist_entries": len(base.ion_whitelist or {}),
        "whitelist_instances": sum(len(v) for v in (base.ion_whitelist or {}).values()),
        "keep_prob": base.whitelist_keep_prob,
        "whitelist": str(bi.ion_whitelist_tsv),
        "check": grep(records, r"ion whitelist matches the pkls"),
        "allowed_mol_types": sorted(base.allowed_mol_types) or "all",
    }
    if not base.strip_codes or not rep["strip"]["check"]:
        bad("ion strip not active or the whitelist-vs-pkl check did not run")
    return rep


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--json", default="")
    ap.add_argument("-h", "--help", action="store_true")
    a, extra = ap.parse_known_args()
    if a.help:
        print(__doc__)
        return 0
    configs, args = parse(extra)
    train_sets = list(configs.data.train_sets)
    weights = list(configs.data.train_sampler.train_sample_weights)
    cells = [n for n in train_sets if n in CELLS]
    print(f"preflight_cells: train_sets {train_sets}, weights {weights} (the joint build only); cells {cells}")
    print(f"config flags: {' '.join(args)}")
    problems, reports = [], []
    for name in cells:
        try:
            c, dl, records, s = build(configs, [name], [1.0])
            reports.append(cell_report(name, c, dl, records, s, problems))
        except Exception as e:  # noqa: BLE001 - any build error is a contract failure, reported with the rest
            problems.append(f"{name}: build failed: {type(e).__name__}: {e}")
    joint = {}
    try:
        c, dl, records, s = build(configs, train_sets, weights)
        sums = grep(records, r"\[cluster reweight\] \S+: sum_w=")
        joint = {
            "build_s": round(s, 1),
            "sizes": grep(records, r"^Dataset sizes:"),
            "cell_sums": sums,
            "merged": grep(records, r"merged weights: sum="),
        }
        for line in sums:
            m = re.search(r"sum_w=([0-9.]+) \(target cell weight=([0-9.]+)\)", line)
            if not m or abs(float(m.group(1)) - float(m.group(2))) > 1e-3:
                problems.append(f"joint build: cell weight sum differs from the cell weight: {line}")
        if len(sums) != len(train_sets):
            problems.append(f"joint build: {len(sums)} per-cell weight lines for {len(train_sets)} train sets")
    except Exception as e:  # noqa: BLE001
        problems.append(f"joint build failed: {type(e).__name__}: {e}")
    for r in reports:
        print("=" * 100)
        print(json.dumps(r, indent=1, default=str))
    print("=" * 100)
    print("joint build:", json.dumps(joint, indent=1, default=str))
    out = {
        "flags": args,
        "train_sets": train_sets,
        "weights": weights,
        "cells": reports,
        "joint": joint,
        "problems": problems,
        "pass": not problems,
    }
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(out, fh, indent=1, default=str)
    print("=" * 100)
    print("PREFLIGHT " + ("PASS" if not problems else f"FAIL ({len(problems)})"))
    for p in problems:
        print("  - " + p)
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
