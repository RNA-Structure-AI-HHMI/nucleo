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

"""Token-level templates from per-chain CSV files of template hits, read by the RNA template module (Supplementary
Algorithm 3).

One file per query chain: `{ENTRY}_{auth chain}.templates.csv[.gz]` in a set's template folder, or any path a
conditioning block names. A row is a query residue (`ID` = `{entry}_{chain}_{resid}`, resid the 1..N residue index of
the chain); template k is the column triple `x_k, y_k, z_k` (C1' positions, empty where the template has none), best
template first, up to 40. Per-template columns (`similarity_k`, `local_identity_k`, `n_aligned_k`, `qcov_k`, and the
`gt_*_k` and `dup_of_k` columns of a scored revision) hold one value down the rows.
"""

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from nucleo.data.conditioning.slots import TemplateSlots, interleave
from nucleo.data.conditioning.tokens import QueryTokens
from nucleo.data.data_contract import DataContractError
from nucleo.utils.logger import get_logger

logger = get_logger(__name__)

# Empty coordinate fields are filled with this value while a file is parsed (dataset_rna.INVALID_COORDINATE_VALUE).
INVALID_COORDINATE = -1e8
MAX_CSV_TEMPLATES = 40

GT_FLOOR_KEYS = ("lddt30_min", "tm_min", "rmsd_max", "rescue_tm_min", "rescue_n_common_min")
HOMOLOG_FALLBACK_KEYS = ("enabled", "min_query_len", "min_local_identity", "min_coverage")
_GT_FLOOR_COLUMNS = ("gt_lddt30_cov", "gt_tm_c", "gt_rmsd", "gt_n_common")
# Written by scripts/templates/template_gt_agreement.py into a scored revision: one row (`file`) per per-chain CSV.
GT_MANIFEST_NAME = "GT_MANIFEST.tsv"
# How many per-chain headers check_gt_floor_pool reads (evenly spaced over the pool's files).
_GT_HEADER_SAMPLE = 200
TEMPLATE_FILE_SUFFIXES = (".templates.csv.gz", ".templates.csv")
# The RNA chain types of the pool's anchor rule (BaseSingleDataset.read_indices_list require_rna_anchor).
_RNA_SUB_MOL_TYPES = ("rna", "modified_rna", "dna_rna_hybrid")
# The template settings of a set (base_info) or of EVAL_TEMPLATE_GATE that make up the gate, and the gate field of each.
_GATE_SETTINGS = {
    "template_gate_feature": "feature",
    "template_min_similarity": "min_score",
    "template_min_aligned": "min_aligned",
    "template_min_aligned_frac": "min_aligned_frac",
    "template_homolog_fallback": "homolog_fallback",
    "template_gt_floor": "gt_floor",
    "template_dedup_identical": "dedup_identical",
}
# A template setting that is not part of the gate: the size of the training pool.
_OTHER_TEMPLATE_SETTINGS = ("template_pool_size",)
TEMPLATE_SETTINGS = (*_GATE_SETTINGS, *_OTHER_TEMPLATE_SETTINGS)


class TemplateGTColumnsError(DataContractError):
    """template_gt_floor / template_dedup_identical met a template dir or file without the GT-agreement columns (a
    revision template_gt_agreement.py never scored): a config or data bug, never a bad sample, so never resampled."""


@dataclass(frozen=True)
class TemplateGate:
    """Which templates of a per-chain CSV are fed (Supplementary Methods, Template rules in training).

    A template passes when `{feature}_k >= min_score` and `n_aligned_k >= min_aligned_for(L)`, L the number of rows
    of the file; a condition whose column the file lacks is off, except the length-aware aligned rule, which then
    passes no template. After the gate, in this order:

    - `homolog_fallback` {min_query_len, min_local_identity, min_coverage}: a chain longer than min_query_len with no
      passing template of `qcov_k >= min_coverage` also admits the templates with min_local_identity <=
      `local_identity_k` < min_score, the aligned rule and `qcov_k >= min_coverage`. At inference the homologs come
      first, in training after the passing templates. Needs `feature` "local_identity".
    - `gt_floor` {lddt30_min, tm_min, rmsd_max, rescue_tm_min, rescue_n_common_min}, training only: keep a template
      when (gt_lddt30_cov_k >= lddt30_min and (gt_tm_c_k >= tm_min or gt_rmsd_k <= rmsd_max)) or (gt_tm_c_k >=
      rescue_tm_min and gt_n_common_k >= rescue_n_common_min). The columns hold the template's agreement with the
      query's own deposited structure.
    - `dedup_identical`: keep the first template of each `dup_of_k` group (coordinate-identical copies of one entry).
      A file without the columns raises TemplateGTColumnsError, or with `dedup_skip_missing` skips the dedup.

    A missing value fails the clause that reads it; a passing template of unknown coverage counts as covering.
    """

    feature: str = "similarity"
    min_score: float = 0.0
    min_aligned: int = 0
    min_aligned_frac: Optional[float] = None
    homolog_fallback: Optional[Mapping] = None
    gt_floor: Optional[Mapping] = None
    dedup_identical: bool = False
    dedup_skip_missing: bool = False

    def __post_init__(self):
        frac = float(self.min_aligned_frac) if self.min_aligned_frac else None
        if frac is not None and not 0.0 < frac <= 1.0:
            raise ValueError(f"template_min_aligned_frac must be in (0, 1], got {self.min_aligned_frac}")
        for name, value in (
            ("feature", str(self.feature)),
            ("min_score", float(self.min_score)),
            ("min_aligned", int(self.min_aligned or 0)),
            ("min_aligned_frac", frac),
            ("gt_floor", _checked_gt_floor(self.gt_floor)),
            ("homolog_fallback", _checked_homolog_fallback(self.homolog_fallback)),
            ("dedup_identical", bool(self.dedup_identical)),
            ("dedup_skip_missing", bool(self.dedup_skip_missing)),
        ):
            object.__setattr__(self, name, value)
        if self.homolog_fallback is not None and not (
            self.feature == "local_identity" and self.homolog_fallback["min_local_identity"] < self.min_score
        ):
            raise ValueError(
                "template_homolog_fallback widens the local-identity gate: it needs template_gate_feature "
                "'local_identity' and min_local_identity < template_min_similarity, got "
                f"{self.feature!r}, {self.homolog_fallback}, {self.min_score}"
            )

    @classmethod
    def from_settings(cls, settings: Mapping, *, dedup_skip_missing: bool = False) -> "TemplateGate":
        """The gate of template settings: the `template_*` keys of a set's base_info, or EVAL_TEMPLATE_GATE.

        A setting that is absent takes its default. A `template_*` key that is no template setting raises, so a
        setting added to the evaluation sets cannot be missed by a path that builds its gate here.
        """
        unknown = sorted(
            key
            for key in settings
            if key.startswith("template_") and key not in TEMPLATE_SETTINGS
        )
        if unknown:
            raise ValueError(f"template settings {unknown} are not known to TemplateGate.from_settings")
        fields = {field: settings[key] for key, field in _GATE_SETTINGS.items() if key in settings}
        return cls(dedup_skip_missing=dedup_skip_missing, **fields)

    @property
    def aligned_rule_is_length_aware(self) -> bool:
        """True when the aligned-positions rule scales with the chain length (min_aligned_frac set)."""
        return self.min_aligned_frac is not None and self.min_aligned > 0

    def min_aligned_for(self, chain_length: int) -> int:
        """The aligned positions a template of a chain of `chain_length` residues needs:
        min(min_aligned, ceil(min_aligned_frac * L)) when the fraction is set, else min_aligned."""
        if not self.aligned_rule_is_length_aware:
            return self.min_aligned
        # round() keeps e.g. 0.8 * 35 from landing a float ulp above 28.
        return min(self.min_aligned, math.ceil(round(self.min_aligned_frac * chain_length, 6)))


def _checked_gt_floor(spec) -> Optional[dict]:
    """template_gt_floor: None = off; otherwise exactly the five numeric keys of GT_FLOOR_KEYS."""
    if spec is None:
        return None
    spec = dict(spec)
    if set(spec) != set(GT_FLOOR_KEYS):
        raise ValueError(f"template_gt_floor needs exactly the keys {GT_FLOOR_KEYS}, got {sorted(spec)}")
    out = {k: float(spec[k]) for k in GT_FLOOR_KEYS}
    if not all(math.isfinite(v) for v in out.values()):
        raise ValueError(f"template_gt_floor values must be finite numbers, got {spec}")
    return out


def _checked_homolog_fallback(spec) -> Optional[dict]:
    """template_homolog_fallback: None or enabled False = off; otherwise exactly the keys of HOMOLOG_FALLBACK_KEYS."""
    if spec is None:
        return None
    spec = dict(spec)
    if set(spec) != set(HOMOLOG_FALLBACK_KEYS):
        raise ValueError(
            f"template_homolog_fallback needs exactly the keys {HOMOLOG_FALLBACK_KEYS}, got {sorted(spec)}"
        )
    if not spec["enabled"]:
        return None
    out = {
        "min_query_len": int(spec["min_query_len"]),
        "min_local_identity": float(spec["min_local_identity"]),
        "min_coverage": float(spec["min_coverage"]),
    }
    if not (out["min_query_len"] >= 0 and 0.0 < out["min_local_identity"] <= 1.0 and 0.0 < out["min_coverage"] <= 1.0):
        raise ValueError(f"template_homolog_fallback values out of range: {spec}")
    return out


def _gt_missing_columns(columns, floor_on: bool, dedup: bool) -> list:
    """The per-template columns the floor (gt_*) and the dedup (dup_of) read that `columns` lacks."""
    ks = [k for k in range(1, MAX_CSV_TEMPLATES + 1) if f"x_{k}" in columns]
    names = (_GT_FLOOR_COLUMNS if floor_on else ()) + (("dup_of",) if dedup else ())
    return [f"{n}_{k}" for k in ks for n in names if f"{n}_{k}" not in columns]


def _first_row_values(df: pd.DataFrame, prefixes, ks) -> dict:
    """{k: the first-row value of each `{prefix}_{k}` column}; NaN when the column is absent, the field is empty or
    the file has no rows."""
    row = df.iloc[0] if len(df) else None

    def value(column):
        if row is None or column not in df.columns:
            return np.nan
        v = pd.to_numeric(row[column], errors="coerce")
        return float(v) if pd.notna(v) else np.nan

    return {k: tuple(value(f"{p}_{k}") for p in prefixes) for k in ks}


def _gt_values(df: pd.DataFrame, path: Path, floor_on: bool, dedup: bool) -> dict:
    """{k: (gt_lddt30_cov, gt_tm_c, gt_rmsd, gt_n_common, dup_of)}. Raises TemplateGTColumnsError when a column the
    floor or the dedup needs is absent."""
    missing = _gt_missing_columns(df.columns, floor_on, dedup)
    if missing:
        raise TemplateGTColumnsError(
            f"[PerChainTemplateFeaturizer] {path} lacks {missing[:4]}{' ...' if len(missing) > 4 else ''} "
            f"({len(missing)} columns): template_gt_floor / template_dedup_identical need a template revision "
            "with GT-agreement columns (scripts/templates/template_gt_agreement.py write)"
        )
    ks = [k for k in range(1, MAX_CSV_TEMPLATES + 1) if f"x_{k}" in df.columns]
    return _first_row_values(df, _GT_FLOOR_COLUMNS + ("dup_of",), ks)


def read_template_csv(path, gate: TemplateGate, *, inference: bool, warned: set) -> list:
    """The templates of one per-chain CSV that `gate` feeds, in feeding order; [] when the file is absent.

    Each template is a dict: `slot` (the 1-based k of its columns), `coords` [n_rows, 3] float32, `coords_mask`
    [n_rows] int32 and `res_id_to_row` {residue number: row}. `inference` picks the gate's inference rules (homologs
    first, no agreement floor). `warned` remembers which missing-column warnings its owner has already seen, so each
    is logged once. No random draws.
    """
    path = Path(path)
    if not path.exists():
        return []
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        logger.debug(f"Failed to read template file {path}: {exc}")
        return []

    df["_resid"] = df["ID"].str.rsplit("_", n=1).str[-1].astype(int)
    # The floor and the dedup read their columns before the empty fields are filled.
    floor_on = gate.gt_floor is not None and not inference
    dedup = gate.dedup_identical
    if dedup and gate.dedup_skip_missing and _gt_missing_columns(df.columns, False, True):
        dedup = False
        if "dup_of" not in warned:
            warned.add("dup_of")
            logger.warning(
                f"[PerChainTemplateFeaturizer] {path} has no dup_of_k columns: identical-copy dedup "
                "skipped for such files (warned once)"
            )
    gt_values = _gt_values(df, path, floor_on, dedup) if (floor_on or dedup) else None
    fallback = gate.homolog_fallback
    fallback_values = (
        _first_row_values(df, ("local_identity", "n_aligned", "qcov"), range(1, MAX_CSV_TEMPLATES + 1))
        if fallback
        else None
    )
    df = df.fillna(INVALID_COORDINATE)

    min_score = gate.min_score
    min_aligned = gate.min_aligned_for(len(df))
    fail_closed = gate.aligned_rule_is_length_aware
    for threshold, prefix in ((min_score, gate.feature), (min_aligned, "n_aligned")):
        if threshold > 0 and f"{prefix}_1" not in df.columns and prefix not in warned:
            warned.add(prefix)
            closed = prefix == "n_aligned" and fail_closed
            logger.warning(
                f"[PerChainTemplateFeaturizer] gate column {prefix}_k absent in {path}: "
                + (
                    "template_min_aligned_frac is set, so such files pass NO slot (warned once)"
                    if closed
                    else "that gate condition is off for such files (warned once)"
                )
            )

    # The gate, and the candidates of the homolog fallback among the templates it fails.
    passing, homologs, covered = [], [], False
    for k in range(1, MAX_CSV_TEMPLATES + 1):
        x, y, z = f"x_{k}", f"y_{k}", f"z_{k}"
        if x not in df.columns:
            break
        coords = df[[x, y, z]].values.astype(np.float32)
        mask = (df[x].values > INVALID_COORDINATE + 1.0).astype(np.int32)
        if not np.any(mask):
            continue  # a template without a single position

        passes = True
        score_column = f"{gate.feature}_{k}"
        if min_score > 0.0 and score_column in df.columns:
            scores = pd.to_numeric(df[score_column], errors="coerce").dropna()
            if len(scores) and float(scores.iloc[0]) < min_score:
                passes = False
        aligned_column = f"n_aligned_{k}"
        if passes and min_aligned > 0:
            if aligned_column in df.columns:
                n_aligned = pd.to_numeric(df[aligned_column], errors="coerce").dropna()
                if len(n_aligned) and float(n_aligned.iloc[0]) < min_aligned:
                    passes = False
            elif fail_closed:
                passes = False
        if passes:
            passing.append((k, coords, mask))
            if fallback:
                coverage = fallback_values[k][2]
                covered = covered or math.isnan(coverage) or coverage >= fallback["min_coverage"]
        elif fallback:
            identity, n_aligned, coverage = fallback_values[k]
            if (
                fallback["min_local_identity"] <= identity < min_score
                and (min_aligned <= 0 or n_aligned >= min_aligned)
                and coverage >= fallback["min_coverage"]
            ):
                homologs.append((k, coords, mask))

    order = passing
    if fallback and homologs and len(df) > fallback["min_query_len"] and not covered:
        order = homologs + passing if inference else passing + homologs

    # The agreement floor, then the dedup (the first surviving template of each dup_of group).
    templates = []
    seen_groups: set = set()
    for k, coords, mask in order:
        if gt_values is not None:
            lddt30, tm, rmsd, n_common, dup_of = gt_values[k]
            if floor_on:
                floor = gate.gt_floor
                main = lddt30 >= floor["lddt30_min"] and (tm >= floor["tm_min"] or rmsd <= floor["rmsd_max"])
                rescue = tm >= floor["rescue_tm_min"] and n_common >= floor["rescue_n_common_min"]
                if not (main or rescue):
                    continue
            if dedup:
                group = int(dup_of) if np.isfinite(dup_of) else k
                if group in seen_groups:
                    continue
                seen_groups.add(group)
        templates.append(
            {
                "res_id_to_row": {int(r): i for i, r in enumerate(df["_resid"].values)},
                "coords": coords,
                "coords_mask": mask,
                "slot": k,
            }
        )
    return templates


def select_templates(templates: list, *, inference: bool, max_templates: int, pool: Optional[int]) -> list:
    """The templates of one chain that take part in a sample.

    Inference: the first `max_templates`. Training: a random number of them in random order, drawn from the first
    `pool` templates (all when `pool` is None), so the model meets chains with fewer templates than it will be given.
    Random draws, training only and only when the chain has a template: `random.randint` (the count), then
    `random.shuffle` (the order).
    """
    if inference:
        return templates[:max_templates]
    if pool:
        templates = templates[:pool]
    most = min(len(templates), max_templates)
    if most == 0:
        return []
    count = random.randint(1, most)
    random.shuffle(templates)
    return templates[:count]

def csv_template_slots(plan: Sequence, tokens: QueryTokens, n_slots: int) -> TemplateSlots:
    """The templates of `plan`, (chain, template) per slot, placed on the query: a token of the slot's chain takes the
    template position of its residue number. Ligand tokens take none: a CSV holds polymer residues, and the residue
    number of a ligand can be that of one."""
    slots = TemplateSlots.empty(n_slots, len(tokens))
    for slot, (chain, template) in enumerate(plan):
        members = np.flatnonzero((tokens.chain == chain) & ~tokens.is_ligand)
        rows = np.array([template["res_id_to_row"].get(int(r), -1) for r in tokens.res_id[members]], dtype=int)
        placed = rows >= 0
        placed[placed] = template["coords_mask"][rows[placed]] > 0
        slots.fill(slot, members[placed], template["coords"][rows[placed]])
    return slots


def template_slots_from_csv_files(
    csv_files: Mapping[str, str],
    tokens: QueryTokens,
    gate: TemplateGate,
    *,
    max_slots: int,
    slot_mask: Optional[Sequence[int]] = None,
    inference: bool = True,
    warned: set,
) -> TemplateSlots:
    """Per-chain CSV files given by path, {query chain: path}, as template slots.

    Each chain feeds the first `max_slots` templates its gate passes and the chains take turns in sorted order.
    `slot_mask` (0 / 1 per planned slot) empties slots. The filled slots come first, so the model reads all of them;
    no slot is filled when no file has a template. No random draws.
    """
    per_chain = {}
    for chain, path in csv_files.items():
        templates = read_template_csv(path, gate, inference=inference, warned=warned)
        if templates:
            per_chain[chain] = templates[:max_slots]
    if csv_files and not per_chain:
        logger.warning(
            "[PerChainTemplateFeaturizer] featurize_from_paths: no "
            f"templates loaded from any of {list(csv_files)}"
        )
    slots = csv_template_slots(interleave(sorted(per_chain), per_chain, max_slots), tokens, max_slots)
    if slot_mask is not None:
        slots.clear_slots(slot_mask)
    return slots.compacted()


def check_gt_floor_pool(templates_dir: Path, pool: pd.DataFrame, dedup_identical: bool) -> None:
    """Refuse a template folder the agreement floor cannot read, before the first sample is drawn.

    `pool` is the indices table of the training set. The folder must hold GT_MANIFEST.tsv; every per-chain file of a
    pool entry must be a manifest row; every pool entry with an RNA unit must have a row (a revision of another set
    fails); and the headers of up to 200 of those files, evenly spaced, must carry the gt_* columns (and dup_of with
    the dedup) of every template. Raises TemplateGTColumnsError.
    """
    d = templates_dir
    fix = (
        "score the dir into a template revision with GT-agreement columns (scripts/templates/"
        "template_gt_agreement.py write) or unset template_gt_floor"
    )
    manifest_path = d / GT_MANIFEST_NAME
    if not manifest_path.is_file():
        raise TemplateGTColumnsError(
            f"[PerChainTemplateFeaturizer] template_gt_floor is set but {d} has no "
            f"{GT_MANIFEST_NAME} (no GT-agreement columns): {fix}"
        )
    manifest = pd.read_csv(manifest_path, sep="\t", dtype=str, keep_default_na=False)
    if "file" not in manifest.columns:
        raise TemplateGTColumnsError(f"[PerChainTemplateFeaturizer] {manifest_path} has no column file: {fix}")
    listed = set(manifest["file"])
    entries = set(pool["pdb_id"].str.upper())
    rna_entries = set(
        pool.loc[
            pool["sub_mol_1_type"].isin(_RNA_SUB_MOL_TYPES) | pool["sub_mol_2_type"].isin(_RNA_SUB_MOL_TYPES),
            "pdb_id",
        ].str.upper()
    )

    def entry_of(name):
        """The pool entry of a per-chain file name ({ENTRY}_{auth chain} + a template-file suffix), else None."""
        stem = next((name[: -len(s)] for s in TEMPLATE_FILE_SUFFIXES if name.endswith(s)), None)
        if stem is None:
            return None
        return next((stem[:i] for i, c in enumerate(stem) if c == "_" and stem[:i] in entries), None)

    files = sorted(p.name for p in d.iterdir() if entry_of(p.name))
    unlisted = [f for f in files if f not in listed]
    if unlisted:
        raise TemplateGTColumnsError(
            f"[PerChainTemplateFeaturizer] template_gt_floor: {len(unlisted)} of "
            f"{len(files)} per-chain files of this pool in {d} are not in "
            f"{GT_MANIFEST_NAME} (never scored): {unlisted[:5]}; {fix}"
        )
    uncovered = sorted(rna_entries - {entry_of(f) for f in listed})
    if uncovered:
        raise TemplateGTColumnsError(
            f"[PerChainTemplateFeaturizer] template_gt_floor: {len(uncovered)} of "
            f"{len(rna_entries)} pool PDBs with an RNA chain have no row in {manifest_path} (a "
            f"revision of another pkl set?): {uncovered[:5]}; {fix}"
        )
    n = min(_GT_HEADER_SAMPLE, len(files))
    bad = {}
    for f in (files[i * len(files) // n] for i in range(n)):
        missing = _gt_missing_columns(pd.read_csv(d / f, nrows=0).columns, True, dedup_identical)
        if missing:
            bad[f] = missing
    if bad:
        f, m = next(iter(bad.items()))
        raise TemplateGTColumnsError(
            f"[PerChainTemplateFeaturizer] template_gt_floor: {len(bad)} of {n} sampled "
            f"per-chain files in {d} lack GT columns (e.g. {f}: {m[:4]}, {len(m)} "
            f"columns); {fix}"
        )
    logger.info(
        f"[PerChainTemplateFeaturizer] template_gt_floor: {d} covers the pool of {len(entries)} PDBs "
        f"({len(files)} per-chain files, all in {GT_MANIFEST_NAME}; rows for all {len(rna_entries)} PDBs "
        f"with an RNA unit; GT columns in {n} sampled headers)"
    )
