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

"""The published numbers, and the rows a run is compared with: the tables of evals/paper_results/ and
evals/compare_baseline/ (README.md in each).

Every read checks the file against its folder's SHA256SUMS. per_target() and structures() return a model's published
rows (nucleo_post_casp | nucleo_casp_fleet), optionally for one cell (eval_internal | eval_external), a set of targets,
one fleet member (PDB-1 ... Distilled-3) or a set of seeds. compare_per_target() and compare_structures() return the
same rows with the targets of compare_baseline/ (rescored against the shipped references) in place of the published
ones: `compare` reads these, the summaries and the README tables read only the published ones. Column names follow
the run's tables: per_target has `target` and the metric columns, structures has the structure evals' relaxed_* /
raw_* scores and the confidences.
"""

from functools import lru_cache

import pandas as pd

from evals.lib.util import EVALS, sha256_file

DIR = EVALS / "paper_results"
COMPARE_DIR = EVALS / "compare_baseline"
MODELS = ("nucleo_post_casp", "nucleo_casp_fleet")
CELL = {"structure_internal": "eval_internal", "structure_external": "eval_external"}
# paper_results/structures.tsv column -> a run's structures.tsv column
STRUCTURE_COLS = {
    "raw_tm": "tm",
    "raw_lddt": "lddt_ost",
    "raw_gdtts": "gdtts_ost",
    "raw_rmsd": "rmsd_allatom_kabsch",
    "relaxed_tm": "relaxed_tm",
    "relaxed_lddt": "relaxed_lddt_ost",
    "relaxed_gdtts": "relaxed_gdtts_ost",
    "relaxed_rmsd": "relaxed_rmsd_allatom_kabsch",
}


@lru_cache(maxsize=None)
def sums(folder=DIR):
    out = {}
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split()
        out[name] = sha
    return out


@lru_cache(maxsize=None)
def read(name, folder=DIR):
    p = folder / name
    if sha256_file(p) != sums(folder).get(name):
        raise SystemExit(f"{p} differs from {folder.name}/SHA256SUMS")
    return pd.read_csv(p, sep="\t", keep_default_na=False, na_values=[""])


def targets(cell=None):
    t = read("targets.tsv")
    return t if cell is None else t[t.cell == cell]


def _check_model(model):
    if model not in MODELS:
        raise SystemExit(f"no published rows for {model!r}; have {MODELS}")


def rescored():
    """The targets compare_baseline/ holds."""
    return sorted(set(read("per_target.tsv", COMPARE_DIR).target))


def _overlay(name):
    """The published table with compare_baseline/'s rows in place of its targets' published rows."""
    pub, cmp_ = read(name), read(name, COMPARE_DIR)
    return pd.concat([pub[~pub.target.isin(set(cmp_.target))], cmp_], ignore_index=True)


def per_target(model, cell=None, only=None, table=None):
    """The published per-target rows of one model, optionally restricted to one cell or to some targets."""
    _check_model(model)
    t = read("per_target.tsv") if table is None else table
    t = t[t.model == model]
    if cell is not None:
        t = t[t.target.isin(set(targets(cell).target))]
    if only is not None:
        t = t[t.target.isin(set(only))]
    return t.reset_index(drop=True)


def structures(model, cell=None, only=None, member=None, seeds=None, table=None):
    """The published per-structure rows of one model, optionally restricted by cell, targets, member or seeds."""
    _check_model(model)
    s = read("structures.tsv") if table is None else table
    s = s[s.model == model]
    if cell is not None:
        s = s[s.target.isin(set(targets(cell).target))]
    if only is not None:
        s = s[s.target.isin(set(only))]
    if member is not None:
        s = s[s.member == member]
    if seeds is not None:
        s = s[s.seed.isin(set(seeds))]
    return s.rename(columns=STRUCTURE_COLS).reset_index(drop=True)


def compare_per_target(model, cell=None, only=None):
    return per_target(model, cell, only, _overlay("per_target.tsv"))


def compare_structures(model, cell=None, only=None, member=None, seeds=None):
    return structures(model, cell, only, member, seeds, _overlay("structures.tsv"))


def summary():
    return read("summary.tsv")
