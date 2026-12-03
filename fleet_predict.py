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

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Nucleo multi-checkpoint fleet inference harness.

Runs a list of Nucleo checkpoints on a single user-supplied target JSON,
attaches MSAs / 3D templates only to RNA chains, pools predictions across
checkpoints, and writes a top-N submission directory with a per-ckpt cap.

Contract
--------
Inputs:
  --input_json   : a bare predict_rna JSON (sequences + ligands only; no
                   RNA unpairedMsaPath / conditioning fields). A protein
                   chain carries its MSA (unpairedMsaPath / pairedMsaPath);
                   a relative path is read from the JSON's folder.
  --fleet_spec   : YAML enumerating ckpts + per-ckpt inference configs
                   (see fleet_specs/README.md).

Environment variables:
  INPUT_MSA_DIR        : directory containing per-RNA-chain MSA files
                         (only required if any ckpt has use_msa: true)
  INPUT_TEMPLATES_DIR  : directory containing per-RNA-chain template CSVs
                         (only required if any ckpt has use_template: true)
  OUTPUT_DIR           : where per-ckpt predictions + pooled top-N land.

MSA / template file resolution
------------------------------
For each RNA chain, the harness looks in the corresponding directory:

  1. manifest.json mapping chain letter → relative or absolute path (preferred).
  2. Chain-letter filename: {ch}.a3m / {ch}.templates.csv (etc).
  3. Target-name fallback: {target}.a3m / {target}_{ch}.a3m (etc).
  4. If none resolve → fatal error listing the paths searched.

RNA chains get MSA + template; proteinChain / dnaSequence / ligand never do.

Top-N selection
---------------
After all ckpts finish, pools all predictions and picks top-N by a single
ranker (default ``plddt`` descending) with ``--max_per_ckpt`` cap (default 1):
one structure per checkpoint, the protocol of the Nucleo CASP fleet. Writes
symlinks + manifest.tsv under ``$OUTPUT_DIR/<target>/fleet_top_N_by_RANKER/``.

Postprocessing
--------------
Off by default. ``--postprocess openmm`` runs unrestrained OpenMM amber14-all
minimization on each checkpoint's predictions before pooling (the CASP recipe).
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Optional

import yaml

# Repo-local imports
REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from runner.ccd_check import require_ccd_files  # noqa: E402
from runner.option_check import require_supported_flags  # noqa: E402
from runner.rank_predictions import fleet_rank_and_symlink  # noqa: E402

logger = logging.getLogger("fleet_predict")


# ---------------------------------------------------------------------------
# Fleet-spec dataclass
# ---------------------------------------------------------------------------
@dataclass
class Checkpoint:
    """One member of a fleet spec (fleet_specs/README.md): which checkpoint file to run, with which inputs and flags.

    Built from a spec's `checkpoints` entry by from_dict, which refuses a field this class does not have.
    """

    id: str
    ckpt_dir: Path
    model_name: str
    use_msa: bool
    use_template: bool
    rnaonly: bool
    # Whether the model should CONSUME a contact map (conditioning.contact_pairs).
    # Enable for any ckpt trained with contact conditioning (Nucleo post-CASP, the two specialists). Unset (None): the
    # checkpoint's config decides, or False for a checkpoint without one.
    use_contact: Optional[bool] = None
    # Optional per-ckpt local ranker. When set, this ckpt's own samples are
    # pre-selected (top max_per_ckpt) by this ranker before entering the pool.
    # The cross-ckpt pool sort still uses the global --rank_by.
    rank_by: Optional[str] = None
    # Template identity gate on the predict path (conditioning.template_gate): "eval" = the eval loader's gate
    # (local identity >= 0.9 over >= 25 aligned residues or 80% of a short chain), "none" = the first 4 CSV rows.
    # "eval" needs MMseqs-format CSVs; a JohnTBM CSV has no per-slot identity columns and would get no template.
    template_gate: str = "none"
    # Raw predict_rna.py flags for model-specific settings, appended after the common flags so a spec can override a
    # default.
    extra_args: tuple = ()
    # The script run per checkpoint, relative to the repo: runner/predict_rna.py, or scripts/predict_with_chemmap.py for a
    # checkpoint whose chemmap head's profiles should be saved too (same arguments, plus *_chemmap.npz files).
    runner: str = "runner/predict_rna.py"

    @classmethod
    def from_dict(cls, d: dict, spec: str = "the fleet spec") -> "Checkpoint":
        """One `checkpoints` entry of a fleet spec (spec: its file, for messages). A field this class does not have is
        refused: dropping it would run the member without a setting its spec asks for."""
        required = {"id", "ckpt_dir", "model_name", "use_msa", "use_template", "rnaonly"}
        missing = required - set(d)
        if missing:
            raise ValueError(f"fleet-spec ckpt entry missing keys: {sorted(missing)}")
        unknown = sorted(set(d) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(
                f"{spec}: ckpt {d.get('id')!r} has field{'s' if len(unknown) > 1 else ''} this code does not have: "
                f"{', '.join(unknown)}"
            )
        rb = d.get("rank_by")
        if rb is not None:
            rb = str(rb)
            if rb not in ("plddt", "gpde", "ptm", "ranking_score", "random"):
                raise ValueError(
                    f"ckpt {d.get('id')!r} rank_by must be one of plddt/gpde/ptm/ranking_score/random; got {rb!r}"
                )
        gate = str(d.get("template_gate", "none"))
        if gate not in ("none", "eval"):
            raise ValueError(f"ckpt {d.get('id')!r} template_gate must be none or eval; got {gate!r}")
        raw_extra = d.get("extra_args", ())
        if isinstance(raw_extra, str):
            extra_args = tuple(shlex.split(os.path.expandvars(raw_extra)))
        elif isinstance(raw_extra, list):
            extra_args = tuple(os.path.expandvars(str(x)) for x in raw_extra)
        elif raw_extra in (None, ()):
            extra_args = ()
        else:
            raise ValueError(
                f"ckpt {d.get('id')!r} extra_args must be a string or list; got {type(raw_extra).__name__}"
            )
        runner = str(d.get("runner", "runner/predict_rna.py"))
        if runner not in ("runner/predict_rna.py", "scripts/predict_with_chemmap.py"):
            raise ValueError(
                f"ckpt {d.get('id')!r} runner must be runner/predict_rna.py or "
                f"scripts/predict_with_chemmap.py; got {runner!r}"
            )
        return cls(
            id=str(d["id"]),
            ckpt_dir=Path(d["ckpt_dir"]),
            model_name=str(d["model_name"]),
            use_msa=bool(d["use_msa"]),
            use_template=bool(d["use_template"]),
            rnaonly=bool(d["rnaonly"]),
            use_contact=None if d.get("use_contact") is None else bool(d["use_contact"]),
            rank_by=rb,
            template_gate=gate,
            extra_args=extra_args,
            runner=runner,
        )

    def validate(self) -> None:
        """Ensure ckpt .pt file exists on disk."""
        pt = self.ckpt_dir / f"{self.model_name}.pt"
        if not pt.exists():
            raise FileNotFoundError(f"ckpt {self.id!r}: {pt} not found (ckpt_dir + model_name)")


def load_fleet_spec(path: Path) -> "list[Checkpoint]":
    """The members of a fleet-spec YAML, in spec order; ValueError on an empty spec, a duplicate id or a bad member."""
    with path.open() as f:
        data = yaml.safe_load(f)
    if "checkpoints" not in data or not data["checkpoints"]:
        raise ValueError(f"fleet spec {path} has no 'checkpoints' entries")
    ckpts = [Checkpoint.from_dict(c, spec=str(path)) for c in data["checkpoints"]]
    # unique-id check
    seen = set()
    for c in ckpts:
        if c.id in seen:
            raise ValueError(f"duplicate ckpt id {c.id!r} in fleet spec")
        seen.add(c.id)
        c.validate()
    return ckpts


# ---------------------------------------------------------------------------
# MSA / template discovery
# ---------------------------------------------------------------------------
_MSA_EXT_CANDIDATES = (".a3m", ".MSA.fasta")
_TPL_EXT_CANDIDATES = (".templates.csv", ".templates.csv.gz")


def _locate_file(
    search_dir: Path, chain_letter: str, target_name: str, file_kind: str
) -> "tuple[Optional[Path], list[str]]":
    """Resolve a single file for one chain. Returns (resolved_path, paths_tried)."""
    if file_kind == "msa":
        exts = _MSA_EXT_CANDIDATES
    elif file_kind == "template":
        exts = _TPL_EXT_CANDIDATES
    else:
        raise ValueError(f"file_kind must be 'msa' or 'template'; got {file_kind!r}")

    tried: list[str] = []

    # (1) manifest.json
    manifest = search_dir / "manifest.json"
    if manifest.exists():
        try:
            m = json.loads(manifest.read_text())
        except Exception as exc:
            raise ValueError(f"could not parse {manifest}: {exc}")
        if chain_letter in m:
            mapped = Path(m[chain_letter])
            if not mapped.is_absolute():
                mapped = search_dir / mapped
            tried.append(f"manifest[{chain_letter!r}] → {mapped}")
            if mapped.exists():
                return mapped, tried

    # (2) chain-letter filename
    for ext in exts:
        cand = search_dir / f"{chain_letter}{ext}"
        tried.append(str(cand))
        if cand.exists():
            return cand, tried

    # (3) target-name fallback
    for ext in exts:
        cand = search_dir / f"{target_name}_{chain_letter}{ext}"
        tried.append(str(cand))
        if cand.exists():
            return cand, tried
    for ext in exts:
        cand = search_dir / f"{target_name}{ext}"
        tried.append(str(cand))
        if cand.exists():
            return cand, tried

    return None, tried


def discover_rna_paths(
    rna_chains: "list[str]", target_name: str, search_dir: Path, file_kind: str
) -> "dict[str, Path]":
    """Resolve per-chain file paths; raise on any missing."""
    out: dict[str, Path] = {}
    errors: list[str] = []
    for ch in rna_chains:
        p, tried = _locate_file(search_dir, ch, target_name, file_kind)
        if p is None:
            errors.append(f"  chain {ch!r}: no match in {search_dir}. Tried:\n    " + "\n    ".join(tried))
        else:
            out[ch] = p
    shared = {}
    for ch, p in out.items():
        shared.setdefault(p, []).append(ch)
    for p, chs in shared.items():
        if len(chs) > 1 and p.name.startswith(target_name):
            logger.warning(
                f"chains {chs} all take {p.name} (the target-name fallback): right for copies of one sequence, "
                f"wrong for a hetero-multimer; give each chain its own <letter> file "
                f"(scripts/rna_predict_select/preflight_input.py checks it)"
            )
    if errors:
        raise FileNotFoundError(
            f"Missing {file_kind} files for target {target_name!r} in {search_dir}:\n" + "\n".join(errors)
        )
    return out


def input_carries_template_cif(input_json_data: list) -> bool:
    """True if the input JSON already conditions on a whole-assembly template CIF.

    A per-chain CSV is chain-isolated: it can set each chain's fold but not how the chains arrange
    (PerChainTemplateFeaturizer builds one slot per chain; the pipeline masks by the coords_mask outer
    product with no cross-chain term). The CIF path (conditioning.template_cif plus
    template_chain_mapping / template_residue_map / template_slot_groups) can express an arrangement,
    because chains sharing a slot see each other. When the input carries it, the harness does no CSV
    discovery and attaches no CSV.
    """
    return any(
        isinstance(b, dict) and isinstance(b.get("conditioning"), dict) and b["conditioning"].get("template_cif")
        for b in input_json_data
    )


def template_has_coords(csv_path: Path) -> bool:
    """True if any x_k/y_k/z_k cell of a template CSV holds a real coordinate: finite and above the -1e8
    missing-atom sentinel, which the featurizer masks (values <= -1e7 count as missing)."""
    import csv
    import gzip
    import math

    opener = gzip.open if str(csv_path).endswith(".gz") else open
    with opener(csv_path, "rt") as fh:
        rows = csv.DictReader(fh)
        cols = [c for c in (rows.fieldnames or []) if c[:2] in ("x_", "y_", "z_")]
        for r in rows:
            for c in cols:
                try:
                    v = float(r[c])
                    if math.isfinite(v) and v > -1e7:
                        return True
                except (TypeError, ValueError):
                    continue
    return False


# ---------------------------------------------------------------------------
# Per-ckpt variant JSON builder
# ---------------------------------------------------------------------------
def extract_target_name(input_json_data: list) -> str:
    if not isinstance(input_json_data, list) or not input_json_data:
        raise ValueError("input JSON must be a non-empty list")
    block = input_json_data[0]
    name = block.get("name")
    if not name:
        raise ValueError("input JSON block missing 'name'")
    return str(name)


def _letter_for_asym_id(a: int) -> str:
    """Map asym_id int → chain letter using the same convention as the
    inference featurizer (``chr('A' + a)`` for a<26, ``chain_<a>`` beyond).
    """
    return chr(ord("A") + a) if a < 26 else f"chain_{a}"


def extract_rna_chain_letters(input_json_data: list) -> "list[str]":
    """Return chain letters for every **physical** RNA chain in order.

    Chain letter assignment matches the inference pipeline's
    ``asym_id → letter`` mapping: sequential across every emitted physical
    chain. An ``rnaSequence`` entry with ``count: N`` emits **N** letters,
    one per physical copy. That matters for homodimer template lookup, where
    ``PerChainTemplateFeaturizer`` builds chain-isolated slots per physical
    chain (so a ``count: 2`` dimer needs template files for both A and B).

    protein/DNA/ligand/ion entries consume one asym_id each (same count rule)
    so the offsets stay aligned with how the inference pipeline lays out the
    token array.
    """
    letters = []
    asym_idx = 0
    for seq_entry in input_json_data[0].get("sequences", []):
        # number of physical chains this entry emits
        if "rnaSequence" in seq_entry:
            n = int(seq_entry["rnaSequence"].get("count", 1))
            for _ in range(n):
                letters.append(_letter_for_asym_id(asym_idx))
                asym_idx += 1
        elif "proteinChain" in seq_entry:
            n = int(seq_entry["proteinChain"].get("count", 1))
            asym_idx += n
        elif "dnaSequence" in seq_entry:
            n = int(seq_entry["dnaSequence"].get("count", 1))
            asym_idx += n
        elif "ligand" in seq_entry:
            n = int(seq_entry["ligand"].get("count", 1))
            asym_idx += n
        elif "ion" in seq_entry:
            n = int(seq_entry["ion"].get("count", 1))
            asym_idx += n
    return letters


MSA_PATH_KEYS = ("unpairedMsaPath", "pairedMsaPath")


def resolve_msa_paths(input_json_data: list, base: Path) -> int:
    """Make every relative unpairedMsaPath / pairedMsaPath of the input's chains absolute against ``base`` (the input
    JSON's folder), in place, so an input folder with its MSA files beside the JSON works from any directory. Returns
    the number of paths changed."""
    n = 0
    for block in input_json_data:
        for s in block.get("sequences", []):
            for kind in ("proteinChain", "rnaSequence"):
                c = s.get(kind)
                if not isinstance(c, dict):
                    continue
                for k in MSA_PATH_KEYS:
                    p = c.get(k)
                    if isinstance(p, str) and p and not os.path.isabs(p):
                        c[k] = str((base / p).resolve())
                        n += 1
    return n


def build_variant_json(
    input_json_data: list, ckpt: Checkpoint, msa_paths: "dict[str, Path]", tpl_paths: "dict[str, Path]"
) -> list:
    """Clone the input, apply per-ckpt filtering + attach MSA/template.

    File lookup in ``msa_paths`` / ``tpl_paths`` uses chain letters as they
    appear in the **original** (unfiltered) input JSON. When ``rnaonly=True``
    strips non-RNA entries, the RNA chains are re-lettered to start from A,
    and the variant's ``template_csv_files`` block is keyed by those new
    (variant) letters so the featurizer matches.

    For ``count: N`` homodimers, every physical chain gets its own letter
    (A, B, …); each physical chain needs its own template CSV entry in
    ``tpl_paths``.
    """
    # Physical chain letters in the full original input (stable across
    # variants; used for file lookup).
    original_rna_letters = extract_rna_chain_letters(input_json_data)

    # Clone + (optionally) strip non-RNA entries
    data = copy.deepcopy(input_json_data)
    block = data[0]
    orig_seqs = block.get("sequences", [])
    if ckpt.rnaonly:
        block["sequences"] = [s for s in orig_seqs if "rnaSequence" in s]
        # covalent_bonds number entities from 1 in `sequences` order: renumber the bonds between kept (RNA) entities and
        # drop those to a removed one, else featurizing the variant fails and the member adds nothing
        if block.get("covalent_bonds"):
            new_idx = {}
            for i, s in enumerate(orig_seqs, 1):
                if "rnaSequence" in s:
                    new_idx[i] = len(new_idx) + 1
            kept = []
            for bond in block["covalent_bonds"]:
                keys = [k for k in ("entity1", "entity2", "left_entity", "right_entity") if k in bond]
                if all(int(bond[k]) in new_idx for k in keys):
                    kept.append({**bond, **{k: new_idx[int(bond[k])] for k in keys}})
            if len(kept) < len(block["covalent_bonds"]):
                logger.info(
                    f"  [{ckpt.id}] rnaonly: {len(block['covalent_bonds']) - len(kept)} covalent bond(s) to a "
                    f"removed entity dropped"
                )
            if kept:
                block["covalent_bonds"] = kept
            else:
                block.pop("covalent_bonds")
    variant_seqs = block["sequences"]

    # Physical chain letters in the variant. When rnaonly strips non-RNA
    # entries the physical RNA copies stay in the same relative order, so
    # variant_rna_letters and original_rna_letters have the same length and
    # the i-th entry of one corresponds to the i-th entry of the other.
    variant_rna_letters = extract_rna_chain_letters(data)
    assert len(variant_rna_letters) == len(
        original_rna_letters
    ), "RNA physical-chain count changed under the rnaonly filter"

    # MSA attach: unpairedMsaPath sits on the rnaSequence ENTRY. For
    # count:N the same MSA is shared across all N physical copies, so we
    # attach once per entry using the first physical chain's original
    # letter.
    if ckpt.use_msa:
        phys_idx = 0
        for s in variant_seqs:
            if "rnaSequence" not in s:
                continue
            cnt = int(s["rnaSequence"].get("count", 1))
            original_letter = original_rna_letters[phys_idx]
            if original_letter in msa_paths:
                s["rnaSequence"]["unpairedMsaPath"] = str(msa_paths[original_letter].resolve())
            phys_idx += cnt  # skip past the N physical copies

    # Template attach: top-level ``conditioning.template_csv_files`` is a
    # per-physical-chain mapping, so we need one entry per physical chain.
    if ckpt.use_template and not input_carries_template_cif([block]):
        chain_to_csv: dict[str, str] = {}
        for phys_idx, variant_letter in enumerate(variant_rna_letters):
            original_letter = original_rna_letters[phys_idx]
            if original_letter in tpl_paths:
                chain_to_csv[variant_letter] = str(tpl_paths[original_letter].resolve())
        if chain_to_csv:
            # Merge into any existing conditioning block (preserve
            # user-supplied atom_template / contact_pairs etc.)
            cond = block.get("conditioning") or {}
            if "template_cif" in cond or "template_csv_files" in cond:
                logger.warning(
                    f"ckpt {ckpt.id}: input JSON already has a template block; "
                    "fleet harness overwriting template_csv_files + "
                    "template_max_slots (other conditioning keys preserved)."
                )
            cond["template_csv_files"] = chain_to_csv
            cond["template_max_slots"] = 4
            # the member's gate in both cases: an input's own template_gate never carries over to a member
            if ckpt.template_gate != "none":
                cond["template_gate"] = ckpt.template_gate
            else:
                cond.pop("template_gate", None)
            block["conditioning"] = cond

    return data


# ---------------------------------------------------------------------------
# Per-ckpt predict_rna.py invocation
# ---------------------------------------------------------------------------
def checkpoint_config_flags(pt: Path, extra_args=()) -> dict:
    """The flags a checkpoint's config pins, read as runner/ckpt_config.apply_checkpoint_config reads it (embedded
    nucleo_config, else the sidecar <ckpt>.nucleo_config.yaml), then those of a --ckpt_config profile in extra_args;
    empty without a config."""
    from runner.ckpt_config import embedded_config
    from scripts.ckpt_config_flags import read_sidecar

    pt = pt if pt.is_absolute() else REPO / pt
    doc = (embedded_config(str(pt)) if pt.exists() else None) or read_sidecar(pt)
    flags = dict((doc or {}).get("flags", {}))
    args = list(extra_args)
    if "--ckpt_config" in args and args.index("--ckpt_config") + 1 < len(args):
        prof = Path(args[args.index("--ckpt_config") + 1])
        flags.update(yaml.safe_load((prof if prof.is_absolute() else REPO / prof).read_text()).get("flags", {}))
    return flags


def checkpoint_config_keys(pt: Path, extra_args=()) -> set:
    """The flag keys of checkpoint_config_flags."""
    return set(checkpoint_config_flags(pt, extra_args))


def member_flags(ckpt: Checkpoint) -> dict:
    """The flags one member's runner resolves, as far as the spec decides them: the checkpoint's config, then the
    `--key value` pairs of extra_args."""
    flags = checkpoint_config_flags(ckpt.ckpt_dir / f"{ckpt.model_name}.pt", ckpt.extra_args)
    args = list(ckpt.extra_args)
    flags.update({a[2:]: b for a, b in zip(args, args[1:]) if a.startswith("--") and not b.startswith("--")})
    return flags


def predict_rna_cmd(
    variant_json: Path,
    ckpt: Checkpoint,
    dump_dir: Path,
    seeds: str,
    n_sample: int,
    inference_dropout: bool,
    postprocess_recipe: str = "none",
    postprocess_family: str = "auto",
    openmm_iter: "int | None" = None,
    allow_missing_protein_msa: bool = False,
) -> "list[str]":
    """The predict_rna.py command of one checkpoint, without run_predict_rna's CPU-only kernel switch;
    scripts/resolve_ckpt_config.py resolves a checkpoint's config from this same list."""
    cmd = [
        sys.executable,
        str(REPO / ckpt.runner),
        "--input_json_path",
        str(variant_json),
        "--dump_dir",
        str(dump_dir),
        "--load_checkpoint_dir",
        str(ckpt.ckpt_dir),
        "--model_name",
        ckpt.model_name,
        "--seeds",
        seeds,
        "--sample_diffusion.N_sample",
        str(n_sample),
        "--inference_dropout",
        str(inference_dropout),
        "--use_msa",
        str(ckpt.use_msa),
        "--allow_missing_protein_msa",
        str(allow_missing_protein_msa),
        "--data.template.enable_3D",
        str(ckpt.use_template),
        "--use_wandb",
        "False",
        "--num_workers",
        "0",
        "--load_strict",
        "False",
        "--ranking.top_n",
        "0",  # pool handles top-N, skip per-ckpt
        # Per-ckpt postprocess: each ckpt's predictions get refined inline
        # (so the pooled top-N ranker sees clean clashscore values).
        "--postprocess.recipe",
        postprocess_recipe,
        "--postprocess.model_family",
        postprocess_family,
    ]
    # A template switch the checkpoint's own config or an extra_args --ckpt_config pins is left to it
    # unless the spec sets it; a switch it does not pin is passed as the spec's value, False when unset.
    pinned = checkpoint_config_keys(ckpt.ckpt_dir / f"{ckpt.model_name}.pt", ckpt.extra_args)
    for key, val in (
        ("enable_contact", ckpt.use_contact),
        ("enable_2D", None),
        ("enable_1D", None),
    ):
        if val is not None or f"data.template.{key}" not in pinned:
            cmd += [f"--data.template.{key}", str(bool(val))]
    cmd += list(ckpt.extra_args)
    if openmm_iter is not None:
        cmd += ["--postprocess.openmm_iter", str(openmm_iter)]
    return cmd


def run_predict_rna(
    variant_json: Path,
    ckpt: Checkpoint,
    output_dir: Path,
    seeds: str,
    n_sample: int,
    inference_dropout: bool,
    timeout_seconds: "int | None" = None,
    postprocess_recipe: str = "none",
    postprocess_family: str = "auto",
    openmm_iter: "int | None" = None,
    allow_missing_protein_msa: bool = False,
) -> None:
    """Run one member on one input JSON as a predict_rna.py (or its script) subprocess, writing to output_dir/<id>/.

    On a host without CUDA the torch triangle kernels are used. RuntimeError when the subprocess fails or exceeds
    timeout_seconds.
    """
    dump_dir = output_dir / ckpt.id
    dump_dir.mkdir(parents=True, exist_ok=True)
    cmd = predict_rna_cmd(
        variant_json,
        ckpt,
        dump_dir,
        seeds,
        n_sample,
        inference_dropout,
        postprocess_recipe,
        postprocess_family,
        openmm_iter,
        allow_missing_protein_msa,
    )
    try:
        import torch

        if not torch.cuda.is_available():
            cmd += ["--triangle_attention", "torch", "--triangle_multiplicative", "torch"]
    except ImportError:
        cmd += ["--triangle_attention", "torch", "--triangle_multiplicative", "torch"]
    logger.info(f"[fleet] ckpt {ckpt.id}: launching predict_rna.py (timeout={timeout_seconds or 'none'})")
    env = os.environ.copy()
    # Ensure `configs` / `nucleo` / `runner` packages resolve when predict_rna.py
    # is invoked as a subprocess (the login-shell PATH / PYTHONPATH may not
    # include the repo root).
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO}:{existing_pp}" if existing_pp else str(REPO)
    try:
        result = subprocess.run(cmd, check=False, env=env, timeout=timeout_seconds)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"predict_rna.py exceeded {timeout_seconds}s timeout for ckpt "
            f"{ckpt.id}; subprocess killed. Raise --timeout_per_ckpt_seconds "
            "or set to 0 to disable."
        ) from exc
    if result.returncode != 0:
        raise RuntimeError(f"predict_rna.py failed for ckpt {ckpt.id} (rc={result.returncode})")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    """Command line: run every member of --fleet_spec on --input_json, then pool and rank the top-N structures."""
    ap = argparse.ArgumentParser(
        description="Run a fleet of Nucleo checkpoints on a single target and pool top-N predictions."
    )
    ap.add_argument(
        "--input_json",
        required=True,
        type=Path,
        help="Bare predict_rna JSON (sequences + ligands only, no unpairedMsaPath / conditioning).",
    )
    ap.add_argument(
        "--fleet_spec", required=True, type=Path, help="YAML enumerating checkpoints; see fleet_specs/README.md."
    )
    # Defaults follow the Nucleo CASP fleet protocol: rank_by plddt, max_per_ckpt 1 (the top 5 holds each checkpoint's
    # best), three seeds x n_sample 5 per checkpoint; postprocess none (opt in with --postprocess openmm).
    ap.add_argument("--n_sample", type=int, default=5, help="Samples per seed per ckpt (default 5).")
    ap.add_argument("--seeds", default="101,202,303", help="Comma-separated seeds (default '101,202,303').")
    ap.add_argument(
        "--no_pool",
        action="store_true",
        help="Skip the pooled top-N ranking and its manifest. Needed "
        "when one target's seeds are SHARDED across several jobs: "
        "each shard would otherwise rewrite the same "
        "fleet_top_5_by_plddt/manifest.tsv concurrently. Pool the "
        "shards afterwards with runner/rank_predictions.py --output_dir "
        "--ckpt_ids.",
    )
    ap.add_argument("--top_n", type=int, default=5, help="Top-N predictions in the pooled submission (default 5).")
    ap.add_argument(
        "--rank_by",
        default="plddt",
        choices=["plddt", "gpde", "ptm", "ranking_score", "random"],
        help="Pool ranker (default plddt, descending).",
    )
    ap.add_argument(
        "--max_per_ckpt",
        type=int,
        default=1,
        help="Max predictions per ckpt in top-N (default 1: one per checkpoint).",
    )
    ap.add_argument("--random_seed", type=int, default=101, help="Seed when --rank_by random.")
    ap.add_argument(
        "--inference_dropout",
        type=lambda s: s.lower() == "true",
        default=False,
        help="Dropout in the trunk Pairformer at inference, for sample diversity (default False). It "
        "applies training-rate dropout, its effect on accuracy is untested, and the runners refuse it "
        "unless NUCLEO_ALLOW_INFERENCE_DROPOUT=1.",
    )
    ap.add_argument(
        "--allow_missing_protein_msa",
        type=lambda s: s.lower() == "true",
        default=False,
        help="The fleet attaches RNA MSAs only, so a protein chain's MSA must be in the input JSON "
        "(unpairedMsaPath / pairedMsaPath on the proteinChain). Without one the run stops before "
        "any checkpoint starts; True runs it from its sequence alone (default "
        "False).",
    )
    ap.add_argument(
        "--timeout_per_ckpt_seconds",
        type=int,
        default=21600,
        help="Per-ckpt predict_rna.py wall-time cap in seconds. "
        "Default 21600 (6 hours). Pass 0 to disable. If a "
        "ckpt exceeds the timeout it's killed and logged as "
        "failed; the harness proceeds to the next ckpt.",
    )
    ap.add_argument(
        "--postprocess",
        default="none",
        choices=["none", "openmm"],
        help="Run cleanup on each ckpt's predictions before pooling. "
        "Default 'none'. 'openmm' (the evaluated protocol) runs "
        "unrestrained OpenMM amber14-all minimization on the "
        "RNA-stripped input.",
    )
    ap.add_argument(
        "--postprocess_family",
        default="v1",
        choices=["v1", "auto"],
        help="Model family for postprocessing: sets the default OpenMM iterations (100). Default 'v1'.",
    )
    ap.add_argument(
        "--openmm_iter",
        type=int,
        default=None,
        help="Override OpenMM minimization max_iter (default: 100). "
        "Bump to 500+ if a rank converges "
        "without resolving residual clashes (rare).",
    )
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [fleet_predict] %(levelname)s %(message)s",
    )
    # Every member's predict_rna.py needs the CCD: stop before any member starts (runner/ccd_check.py).
    require_ccd_files("fleet_predict.py")

    # Env vars
    input_msa_dir = os.environ.get("INPUT_MSA_DIR")
    input_tpl_dir = os.environ.get("INPUT_TEMPLATES_DIR")
    output_dir = os.environ.get("OUTPUT_DIR")
    if not output_dir:
        logger.error("OUTPUT_DIR env var is required")
        sys.exit(2)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load fleet spec
    ckpts = load_fleet_spec(args.fleet_spec)
    logger.info(f"fleet: {len(ckpts)} ckpts from {args.fleet_spec}")
    for c in ckpts:
        logger.info(f"  {c.id}: msa={c.use_msa} tpl={c.use_template} rnaonly={c.rnaonly}")
        # An option value the runner would refuse stops the fleet before any member starts (runner/option_check.py).
        require_supported_flags("fleet_predict.py", c.id, member_flags(c))

    if input_carries_template_cif(json.loads(args.input_json.read_text())):
        logger.info(
            "input JSON carries conditioning.template_cif: using the whole-assembly template "
            "path, skipping per-chain template CSV discovery and attach"
        )

    needs_msa = any(c.use_msa for c in ckpts)
    # An assembly template arrives inside the input JSON, so there are no per-chain CSVs to find.
    cif_template = input_carries_template_cif(json.loads(args.input_json.read_text()))
    needs_tpl = any(c.use_template for c in ckpts) and not cif_template
    if needs_msa and not input_msa_dir:
        logger.error("INPUT_MSA_DIR env var is required (fleet has ckpts with use_msa: true)")
        sys.exit(2)
    if needs_tpl and not input_tpl_dir:
        logger.error("INPUT_TEMPLATES_DIR env var is required (fleet has ckpts with use_template: true)")
        sys.exit(2)

    # Load input JSON + extract target name / RNA chain letters
    input_json_data = json.loads(args.input_json.read_text())
    if resolve_msa_paths(input_json_data, args.input_json.resolve().parent):
        logger.info(f"MSA paths in {args.input_json.name} read relative to {args.input_json.resolve().parent}")
    target_name = extract_target_name(input_json_data)
    rna_letters_full = extract_rna_chain_letters(input_json_data)
    logger.info(f"target: {target_name}  RNA chains: {rna_letters_full}")

    # Members that keep proteins and run with MSAs need each protein chain's MSA in the input JSON.
    if any(c.use_msa and not c.rnaonly for c in ckpts) and not args.allow_missing_protein_msa:
        bare = [
            i
            for i, s in enumerate(input_json_data[0].get("sequences", []))
            if "proteinChain" in s
            and not any(
                s["proteinChain"].get(k)
                for k in ("unpairedMsa", "unpairedMsaPath", "pairedMsa", "pairedMsaPath", "msa")
            )
        ]
        if bare:
            logger.error(
                f"protein entries {bare} have no MSA in {args.input_json}: add unpairedMsaPath (or "
                "pairedMsaPath) to each, or pass --allow_missing_protein_msa True"
            )
            sys.exit(2)

    # Resolve MSAs / templates once up front (for all RNA chains in full input)
    msa_paths: dict[str, Path] = {}
    tpl_paths: dict[str, Path] = {}
    if needs_msa:
        msa_paths = discover_rna_paths(rna_letters_full, target_name, Path(input_msa_dir), "msa")
        logger.info(f"MSA paths: {{{', '.join(f'{c}={p.name}' for c, p in msa_paths.items())}}}")
    if needs_tpl:
        tpl_paths = discover_rna_paths(rna_letters_full, target_name, Path(input_tpl_dir), "template")
        logger.info(f"template paths: {{{', '.join(f'{c}={p.name}' for c, p in tpl_paths.items())}}}")
        # A blank CSV with use_template:true still runs the template embedder and changes the
        # prediction. When every chain is blank, run the template members with the pathway off.
        if not any(template_has_coords(p) for p in tpl_paths.values()):
            logger.warning("every RNA chain's template CSV is blank: running all ckpts with use_template=False")
            for c in ckpts:
                c.use_template = False

    # Build per-ckpt variant JSONs
    inputs_dir = output_dir / "_inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    variant_jsons: dict[str, Path] = {}
    for c in ckpts:
        data = build_variant_json(input_json_data, c, msa_paths, tpl_paths)
        vjson = inputs_dir / f"{c.id}.json"
        vjson.write_text(json.dumps(data, indent=2))
        variant_jsons[c.id] = vjson
        logger.info(f"  wrote {vjson}")

    # Run predict_rna.py per ckpt (sequential)
    timeout = args.timeout_per_ckpt_seconds if args.timeout_per_ckpt_seconds > 0 else None
    CLOCK_MARGIN = 120  # s: NFS file times come from the server's clock, which can lag this node's
    t_start = time.time() - CLOCK_MARGIN
    failed = set()
    for c in ckpts:
        t0 = time.time() - CLOCK_MARGIN
        try:
            run_predict_rna(
                variant_json=variant_jsons[c.id],
                ckpt=c,
                output_dir=output_dir,
                seeds=args.seeds,
                n_sample=args.n_sample,
                inference_dropout=args.inference_dropout,
                timeout_seconds=timeout,
                postprocess_recipe=args.postprocess,
                openmm_iter=args.openmm_iter,
                postprocess_family=args.postprocess_family,
                allow_missing_protein_msa=args.allow_missing_protein_msa,
            )
        except Exception as e:
            logger.error(f"ckpt {c.id} failed: {e}")
            failed.add(c.id)
            # proceed to other ckpts; the final pool will simply be smaller
            continue
        # predict_rna.py exits 0 when every target failed (the errors go to ERR/): count what this run wrote
        n_new = sum(
            1
            for f in (output_dir / c.id / target_name).glob("seed_*/predictions/*_summary_confidence_sample_*.json")
            if f.stat().st_mtime >= t0
        )
        if n_new == 0:
            logger.error(
                f"ckpt {c.id} failed: predict_rna.py wrote no prediction this run "
                f"(see {output_dir / c.id / 'ERR'}); left out of the pool"
            )
            failed.add(c.id)

    # Pool + top-N with cap. Per-ckpt rank_by (if set in fleet spec) overrides
    # the global --rank_by for that ckpt's local pre-selection. The cross-ckpt
    # pool sort uses the global --rank_by for arbitration.
    per_ckpt_rank_by = {c.id: c.rank_by for c in ckpts if c.rank_by is not None}
    if per_ckpt_rank_by:
        for cid, rb in per_ckpt_rank_by.items():
            logger.info(f"  per-ckpt rank_by override: {cid} → {rb}")
    if args.no_pool:
        logger.info("[fleet] --no_pool: skipping the pooled top-N and its manifest")
        return 0
    manifest = fleet_rank_and_symlink(
        output_dir=output_dir,
        sample_name=target_name,
        ckpt_ids=[c.id for c in ckpts if c.id not in failed],
        top_n=args.top_n,
        rank_by=args.rank_by,
        max_per_ckpt=args.max_per_ckpt,
        random_seed=args.random_seed,
        per_ckpt_rank_by=per_ckpt_rank_by or None,
        since=t_start,  # pool only what this run wrote, never files an earlier or killed run left in output_dir
    )
    if manifest is None:
        logger.error("fleet_rank_and_symlink produced no output (likely all ckpts failed / no predictions)")
        sys.exit(1)
    logger.info(f"[fleet] done. Manifest: {manifest}")


if __name__ == "__main__":
    main()
