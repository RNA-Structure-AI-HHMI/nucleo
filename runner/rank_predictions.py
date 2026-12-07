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

"""Post-prediction top-N ranking for Nucleo.

Parses every `*_summary_confidence_sample_*.json` under
`{dump_dir}/{sample_name}/seed_*/predictions/`, selects the top-N predictions
by a configurable ranker key, and writes a `top_{N}_by_{rank_by}/` directory
containing symlinks to the chosen CIF/PDB/JSON triplets plus a `manifest.tsv`.

Usable two ways:

1. **Library call** (hooked from `runner/predict_rna.py::infer_predict` after
   the seed loop completes); see `rank_and_symlink()`.
2. **Standalone CLI**: `python runner/rank_predictions.py --dump_dir <> --top_n 5 --rank_by plddt`.

Ranker keys:
    plddt, ptm, ranking_score    (higher = better)
    gpde                         (lower = better)
    random                       (reproducible via --random_seed)

Files that can't be parsed or have missing ranker keys are skipped with a
warning; ranking still proceeds over the surviving pool.
"""

from __future__ import annotations
import argparse
import csv
import hashlib
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


def _deterministic_seed_offset(s: str) -> int:
    """Stable per-string seed offset in [0, 2**32 - 1], derived from md5(s).

    `hash(s)` is salted by PYTHONHASHSEED, so "random" picks seeded from it
    would differ across runs despite an explicit --random_seed.
    """
    return int.from_bytes(hashlib.md5(s.encode("utf-8")).digest()[:4], "big")


logger = logging.getLogger(__name__)

# Supported rank_by keys and their sort direction
# (True = descending / higher is better)
_RANK_DIRECTION: dict[str, bool] = {
    "plddt": True,
    "ptm": True,
    "ranking_score": True,
    "gpde": False,
    "random": True,  # irrelevant: the random path does not sort
}


@dataclass
class _Row:
    seed: int
    sample_idx: int
    ranker_value: float
    cif: Path
    pdb: Optional[Path]
    summary: Path


def _iter_summary_jsons(dump_dir: Path, sample_name: str) -> "list[Path]":
    """Return every summary_confidence JSON for this sample across all seeds."""
    sample_root = dump_dir / sample_name
    if not sample_root.exists():
        return []
    return sorted(sample_root.glob("seed_*/predictions/*_summary_confidence_sample_*.json"))


def _parse_seed_sample(summary_path: Path) -> tuple[int, int]:
    """Extract (seed, sample_idx) from the summary filename."""
    stem = summary_path.stem  # e.g. "9OBM_seed_101_summary_confidence_sample_3"
    parts = stem.split("_")
    # seed = integer after the "seed" token; sample_idx = last integer
    seed_idx = parts.index("seed")
    seed = int(parts[seed_idx + 1])
    sample_idx = int(parts[-1])
    return seed, sample_idx


def _paired_structure_paths(summary_path: Path) -> tuple[Path, Optional[Path]]:
    """Given a summary JSON path, derive its CIF and (optional) PDB counterpart.

    The summary filename has the pattern
        `<name>_seed_<S>_summary_confidence_sample_<R>.json`
    and the structure files are named
        `<name>_seed_<S>_sample_<R>.{cif,pdb}`
    in the same directory.
    """
    parent = summary_path.parent
    stem = summary_path.stem  # ..._summary_confidence_sample_<R>
    base = stem.replace("_summary_confidence_sample_", "_sample_")
    cif = parent / f"{base}.cif"
    pdb = parent / f"{base}.pdb"
    return cif, (pdb if pdb.exists() else None)


def _load_rows(dump_dir: Path, sample_name: str, rank_by: str, since: Optional[float] = None) -> "list[_Row]":
    """since: skip summaries written before this time (fleet_predict: files a killed or earlier run left behind)."""
    rows: list[_Row] = []
    for summary_path in _iter_summary_jsons(dump_dir, sample_name):
        if since is not None and summary_path.stat().st_mtime < since:
            continue
        try:
            with summary_path.open() as f:
                d = json.load(f)
        except Exception as exc:
            logger.warning(f"[rank] skip {summary_path} (parse error: {exc})")
            continue

        if rank_by == "random":
            val = 0.0  # placeholder; not used for sorting
        else:
            v = d.get(rank_by)
            if v is None or not isinstance(v, (int, float)) or not math.isfinite(v):
                # a NaN would make the sort order of every other row undefined
                logger.warning(
                    f"[rank] skip {summary_path.name} (missing, non-numeric or "
                    f"non-finite key {rank_by!r}; got {v!r})"
                )
                continue
            val = float(v)

        cif, pdb = _paired_structure_paths(summary_path)
        if not cif.exists():
            logger.warning(f"[rank] skip {summary_path.name} (CIF missing: {cif})")
            continue

        seed, sample_idx = _parse_seed_sample(summary_path)
        rows.append(_Row(seed=seed, sample_idx=sample_idx, ranker_value=val, cif=cif, pdb=pdb, summary=summary_path))
    return rows


def _select(rows: "list[_Row]", top_n: int, rank_by: str, random_seed: int) -> "list[_Row]":
    if not rows:
        return []
    if rank_by == "random":
        rng = np.random.default_rng(random_seed)
        idx = rng.choice(len(rows), size=min(top_n, len(rows)), replace=False)
        return [rows[int(i)] for i in idx]

    descending = _RANK_DIRECTION[rank_by]
    rows_sorted = sorted(rows, key=lambda r: r.ranker_value, reverse=descending)
    return rows_sorted[:top_n]


def _write_manifest(out_dir: Path, picks: "list[_Row]", rank_by: str) -> Path:
    manifest_path = out_dir / "manifest.tsv"
    with manifest_path.open("w") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["rank", "seed", "sample_idx", rank_by, "cif", "pdb", "summary"])
        for rank, r in enumerate(picks, start=1):
            w.writerow(
                [
                    rank,
                    r.seed,
                    r.sample_idx,
                    f"{r.ranker_value:.6f}",
                    str(r.cif.resolve()),
                    str(r.pdb.resolve()) if r.pdb else "",
                    str(r.summary.resolve()),
                ]
            )
    return manifest_path


def _symlink(out_dir: Path, picks: "list[_Row]") -> None:
    # a re-rank with fewer picks must not leave the earlier run's higher ranks behind
    for old in out_dir.glob("rank_*"):
        if old.is_symlink() and int(old.name.split("_")[1]) > len(picks):
            old.unlink()
    for rank, r in enumerate(picks, start=1):
        for src, tag in ((r.cif, "cif"), (r.pdb, "pdb"), (r.summary, "summary")):
            if src is None:
                continue
            suffix = src.suffix
            link = out_dir / f"rank_{rank:02d}_{tag}{suffix}"
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(src.resolve())


def fleet_rank_and_symlink(
    *,
    output_dir: "str | Path",
    sample_name: str,
    ckpt_ids: "list[str]",
    top_n: int = 5,
    rank_by: str = "gpde",
    max_per_ckpt: int = 2,
    random_seed: int = 101,
    per_ckpt_rank_by: "Optional[dict[str, str]]" = None,
    since: Optional[float] = None,
) -> Optional[Path]:
    """Pool predictions across multiple ckpt subdirectories and pick top-N
    with a per-ckpt cap.

    Expects the layout written by ``fleet_predict.py``:

        {output_dir}/{ckpt_id}/{sample_name}/seed_*/predictions/...

    Two-stage selection (when ``per_ckpt_rank_by`` is set):

    1. **Local pre-selection**: for each ckpt, sort its rows by its own
       ranker (``per_ckpt_rank_by[cid]``, falling back to global ``rank_by``)
       and keep the top ``max_per_ckpt``.
    2. **Cross-ckpt arbitration**: concatenate the pre-selected rows into a
       pool and sort by the global ``rank_by``, taking top ``top_n``. The
       cross-ckpt sort uses one ranker so values are commensurable.

    When ``per_ckpt_rank_by`` is ``None`` (default), every ckpt is loaded and
    sorted by ``rank_by``, then walked with the per-ckpt cap.

    Output: ``{output_dir}/{sample_name}/fleet_top_{N}_by_{rank_by}/`` with
    ``rank_NN_{cif,pdb,summary}.<ext>`` symlinks + ``manifest.tsv``. The
    manifest has ``ckpt_id`` and ``local_rank_by`` columns; the latter records
    which ranker produced each ckpt's local pre-selection.

    Returns the manifest Path, or ``None`` if the pool was empty after
    aggregation. Skips silently when ``top_n <= 0``.
    """
    if top_n <= 0:
        return None
    if rank_by not in _RANK_DIRECTION:
        raise ValueError(f"rank_by must be one of {sorted(_RANK_DIRECTION)}; got {rank_by!r}")
    if max_per_ckpt <= 0:
        raise ValueError(f"max_per_ckpt must be positive; got {max_per_ckpt}")
    per_ckpt_rank_by = per_ckpt_rank_by or {}
    for cid, rb in per_ckpt_rank_by.items():
        if rb not in _RANK_DIRECTION:
            raise ValueError(
                f"per_ckpt_rank_by[{cid!r}]={rb!r} is not a valid ranker; choose from {sorted(_RANK_DIRECTION)}"
            )

    # Warn when the cap cannot fill top_n across the given ckpts, e.g. a
    # single-ckpt fleet spec with max_per_ckpt=2 and top_n=5 fills 2 of 5 slots.
    if max_per_ckpt * len(ckpt_ids) < top_n:
        logger.warning(
            f"[fleet-rank] max_per_ckpt={max_per_ckpt} × {len(ckpt_ids)} "
            f"ckpt(s) = {max_per_ckpt * len(ckpt_ids)} caps total acceptance "
            f"below top_n={top_n}. The output top_{top_n}_by_{rank_by}/ dir "
            f"will contain at most {max_per_ckpt * len(ckpt_ids)} entries. "
            "If this is a single-ckpt run, pass --max_per_ckpt "
            f">= {top_n} (or any value >= n_sample*n_seeds) to disable the cap."
        )

    output_dir = Path(output_dir)
    # Stage 1: per-ckpt local pre-selection.
    # If per_ckpt_rank_by[cid] is set, that ckpt's rows are loaded with its
    # local ranker, sorted by it, and truncated to top max_per_ckpt. The
    # ranker_value field on each row reflects the local ranker (used only for
    # logging; see the manifest's local_rank_by column). The cross-ckpt sort in
    # Stage 2 reloads with the global ranker for commensurate values.
    pool: list[tuple[str, _Row, str]] = []  # (cid, row_with_global_ranker_val, local_ranker_used)
    per_ckpt_n: dict[str, int] = {}
    for cid in ckpt_ids:
        ckpt_dump = output_dir / cid
        local_rb = per_ckpt_rank_by.get(cid, rank_by)
        if local_rb == rank_by:
            # Single-pass: load with global ranker, sort + truncate, push.
            rows = _load_rows(ckpt_dump, sample_name, rank_by, since)
            per_ckpt_n[cid] = len(rows)
            if not rows:
                continue
            if rank_by == "random":
                rng = np.random.default_rng(random_seed)
                idx = rng.permutation(len(rows))[:max_per_ckpt]
                kept = [rows[int(i)] for i in idx]
            else:
                descending = _RANK_DIRECTION[rank_by]
                kept = sorted(rows, key=lambda r: r.ranker_value, reverse=descending)[:max_per_ckpt]
            for r in kept:
                pool.append((cid, r, local_rb))
        else:
            # Two-pass: sort + truncate by LOCAL ranker, then re-load the
            # surviving (seed, sample_idx) pairs with the GLOBAL ranker so
            # cross-ckpt sort uses commensurate values.
            local_rows = _load_rows(ckpt_dump, sample_name, local_rb, since)
            per_ckpt_n[cid] = len(local_rows)
            if not local_rows:
                continue
            if local_rb == "random":
                # a stable md5-derived offset (hash(cid) is salted by PYTHONHASHSEED)
                rng = np.random.default_rng(random_seed + _deterministic_seed_offset(cid))
                idx = rng.permutation(len(local_rows))[:max_per_ckpt]
                kept_local = [local_rows[int(i)] for i in idx]
            else:
                descending = _RANK_DIRECTION[local_rb]
                kept_local = sorted(local_rows, key=lambda r: r.ranker_value, reverse=descending)[:max_per_ckpt]
            survivors = {(r.seed, r.sample_idx) for r in kept_local}
            global_rows = _load_rows(ckpt_dump, sample_name, rank_by, since)
            for r in global_rows:
                if (r.seed, r.sample_idx) in survivors:
                    pool.append((cid, r, local_rb))

    if not pool:
        logger.warning(f"[fleet-rank] empty pool across ckpts={ckpt_ids} for {sample_name}")
        return None

    # Stage 2: cross-ckpt sort by global ranker. ranker_value on rows is the
    # global ranker now (regardless of local pre-selection ranker).
    if rank_by == "random":
        rng = np.random.default_rng(random_seed)
        order = rng.permutation(len(pool))
        pool_sorted = [pool[int(i)] for i in order]
    else:
        descending = _RANK_DIRECTION[rank_by]
        pool_sorted = sorted(pool, key=lambda cr: cr[1].ranker_value, reverse=descending)

    # Walk the pool, accept up to top_n with the per-ckpt cap (Stage 1 already
    # applies it; this check repeats it).
    accepted: list[tuple[str, _Row, str]] = []
    per_ckpt_accepted: dict[str, int] = {cid: 0 for cid in ckpt_ids}
    for cid, row, local_rb in pool_sorted:
        if len(accepted) >= top_n:
            break
        if per_ckpt_accepted.get(cid, 0) >= max_per_ckpt:
            continue
        accepted.append((cid, row, local_rb))
        per_ckpt_accepted[cid] = per_ckpt_accepted.get(cid, 0) + 1

    if not accepted:
        return None

    # Write outputs: one pooled dir per target
    out_dir = output_dir / sample_name / f"fleet_top_{top_n}_by_{rank_by}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Symlinks; a re-rank must not leave an earlier run's links behind (higher ranks, or a tag this pick lacks)
    for old in out_dir.glob("rank_*"):
        if old.is_symlink():
            old.unlink()
    for rank, (cid, r, _local_rb) in enumerate(accepted, start=1):
        for src, tag in ((r.cif, "cif"), (r.pdb, "pdb"), (r.summary, "summary")):
            if src is None:
                continue
            link = out_dir / f"rank_{rank:02d}_{tag}{src.suffix}"
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(src.resolve())

    # Manifest (adds ckpt_id and local_rank_by vs single-ckpt)
    manifest_path = out_dir / "manifest.tsv"
    with manifest_path.open("w") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["rank", "ckpt_id", "local_rank_by", "seed", "sample_idx", rank_by, "cif", "pdb", "summary"])
        for rank, (cid, r, local_rb) in enumerate(accepted, start=1):
            w.writerow(
                [
                    rank,
                    cid,
                    local_rb,
                    r.seed,
                    r.sample_idx,
                    f"{r.ranker_value:.6f}",
                    str(r.cif.resolve()),
                    str(r.pdb.resolve()) if r.pdb else "",
                    str(r.summary.resolve()),
                ]
            )

    per_ckpt_counts = ", ".join(f"{cid}:{per_ckpt_accepted.get(cid, 0)}" for cid in ckpt_ids)
    logger.info(
        f"[fleet-rank] {sample_name}: pooled {len(pool)} rows across "
        f"{len(ckpt_ids)} ckpts ({per_ckpt_n}); accepted {len(accepted)} at "
        f"cap {max_per_ckpt} ({per_ckpt_counts}) -> {out_dir}"
    )
    return manifest_path


def rank_and_symlink(
    *,
    dump_dir: "str | Path",
    sample_name: str,
    top_n: int,
    rank_by: str = "plddt",
    random_seed: int = 101,
) -> Optional[Path]:
    """Write `{dump_dir}/{sample_name}/top_{top_n}_by_{rank_by}/` with symlinks
    and a manifest. Returns the manifest Path, or None when no predictions exist.

    Skips silently when ``top_n <= 0``.
    """
    if top_n <= 0:
        return None
    if rank_by not in _RANK_DIRECTION:
        raise ValueError(f"rank_by must be one of {sorted(_RANK_DIRECTION)}; got {rank_by!r}")

    dump_dir = Path(dump_dir)
    rows = _load_rows(dump_dir, sample_name, rank_by)
    if not rows:
        logger.warning(f"[rank] no summary JSONs found for sample {sample_name!r} under {dump_dir} — nothing to rank")
        return None

    picks = _select(rows, top_n, rank_by, random_seed)
    if not picks:
        return None

    out_dir = dump_dir / sample_name / f"top_{top_n}_by_{rank_by}"
    out_dir.mkdir(parents=True, exist_ok=True)
    _symlink(out_dir, picks)
    manifest = _write_manifest(out_dir, picks, rank_by)
    logger.info(f"[rank] {sample_name}: selected {len(picks)}/{len(rows)} by {rank_by} -> {out_dir}")
    return manifest


# ---------------------------------------------------------------------------
# CLI entry
# ---------------------------------------------------------------------------
def _discover_sample_names(dump_dir: Path) -> "list[str]":
    """Every direct subdir of dump_dir that contains at least one seed_* dir."""
    out = []
    for p in sorted(dump_dir.iterdir()):
        if p.is_dir() and any(p.glob("seed_*")):
            out.append(p.name)
    return out


def _cli():
    ap = argparse.ArgumentParser(
        description="Post-hoc top-N ranker for Nucleo "
        "predictions (works on the output of predict_rna.py). "
        "Supports both single-ckpt and fleet (multi-ckpt pooled) modes."
    )
    ap.add_argument("--dump_dir", type=Path, help="Single-ckpt mode: directory passed to predict_rna.py as --dump_dir.")
    ap.add_argument(
        "--output_dir",
        type=Path,
        help="Fleet mode: directory containing one subdir per ckpt "
        "(each with the same layout as single --dump_dir).",
    )
    ap.add_argument(
        "--ckpt_ids",
        default=None,
        help="Fleet mode: comma-separated list of ckpt subdir names under --output_dir. Example: 'PDB-1,PDB-2'.",
    )
    ap.add_argument(
        "--max_per_ckpt", type=int, default=2, help="Fleet mode: maximum predictions per ckpt in the pooled top-N."
    )
    ap.add_argument(
        "--sample_name",
        default=None,
        help="Restrict to one sample. In single-ckpt mode, defaults to "
        "every sample found under --dump_dir; in fleet mode it is required.",
    )
    ap.add_argument("--top_n", type=int, required=True)
    ap.add_argument("--rank_by", default="plddt", choices=sorted(_RANK_DIRECTION))
    ap.add_argument("--random_seed", type=int, default=101)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    fleet_mode = bool(args.output_dir and args.ckpt_ids)
    single_mode = bool(args.dump_dir)

    if fleet_mode == single_mode:
        ap.error(
            "specify either (single-ckpt) --dump_dir or (fleet) --output_dir + --ckpt_ids, but not both or neither"
        )

    if fleet_mode:
        if not args.sample_name:
            ap.error("fleet mode requires --sample_name")
        ckpt_ids = [c.strip() for c in args.ckpt_ids.split(",") if c.strip()]
        fleet_rank_and_symlink(
            output_dir=args.output_dir,
            sample_name=args.sample_name,
            ckpt_ids=ckpt_ids,
            top_n=args.top_n,
            rank_by=args.rank_by,
            max_per_ckpt=args.max_per_ckpt,
            random_seed=args.random_seed,
        )
        return

    # Single-ckpt mode
    if not args.dump_dir.is_dir():
        ap.error(f"--dump_dir {args.dump_dir}: no such directory")
    names = [args.sample_name] if args.sample_name else _discover_sample_names(args.dump_dir)
    if not names:
        logger.error(f"No sample subdirs found under {args.dump_dir}")
        return

    for name in names:
        rank_and_symlink(
            dump_dir=args.dump_dir,
            sample_name=name,
            top_n=args.top_n,
            rank_by=args.rank_by,
            random_seed=args.random_seed,
        )


if __name__ == "__main__":
    _cli()
