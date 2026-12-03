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

# Copyright 2024 ByteDance and/or its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Nucleo Inference Runner (predict_rna.py)

Lightweight inference-only runner for generating structure predictions
with conditioning support (templates, contacts). Includes wandb logging
of predictions, conditioning inputs, and constraint satisfaction metrics.
--dump_chemmap true saves the chemical-mapping head's 1D output per prediction (meaningful only for a checkpoint with
a trained head: Nucleo post-CASP and the fleet members Distilled-1, Distilled-2, Distilled-3; PDB-1, PDB-2 and the
specialists carry untrained heads; fleet_specs/README.md).
"""

import datetime
import json
import logging
import os
import time
import traceback
from argparse import Namespace
from contextlib import nullcontext
from os.path import join as opjoin
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset
from ml_collections.config_dict import ConfigDict

from configs.configs_base import configs as configs_base
from configs.configs_data import data_configs
from configs.configs_inference_rna import inference_rna_configs
from configs.configs_model_type import model_configs
from nucleo.config import parse_configs, parse_sys_args
from nucleo.data.infer_data_pipeline_rna import get_rna_inference_dataloader
from nucleo.model.nucleo import Nucleo
from nucleo.utils.distributed import DIST_WRAPPER
from nucleo.utils.seed import seed_everything
from nucleo.utils.torch_utils import to_device
from runner.ccd_check import require_ccd_files
from runner.option_check import require_supported_options
from runner.ckpt_config import RUN_ARGS, apply_checkpoint_config, guard_load, guard_release_load, pop_runner_args
from runner.dumper import DataDumper

logger = logging.getLogger(__name__)

torch.serialization.add_safe_globals([Namespace])

try:
    import wandb
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False


# -----------------------------------------------------------------------
# Visualization helpers
# -----------------------------------------------------------------------


def _distogram_from_coords(coords, mask, title, ax):
    """Plot a distogram on given axes. Masked positions are grey."""
    n = len(coords)
    valid = mask > 0
    dists = np.full((n, n), np.nan, dtype=np.float32)
    for i in range(n):
        if not valid[i]:
            continue
        for j in range(i, n):
            if not valid[j]:
                continue
            d = np.sqrt(np.sum((coords[i] - coords[j]) ** 2))
            dists[i, j] = d
            dists[j, i] = d
    masked_dists = np.ma.masked_invalid(dists)
    cmap = plt.cm.viridis.copy()
    cmap.set_bad(color="0.85")
    im = ax.imshow(masked_dists, cmap=cmap, origin="upper", aspect="equal")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("Token index")
    ax.set_ylabel("Token index")
    return im


def create_template_distogram_images(template_coords, template_coords_mask):
    """Create per-slot distogram heatmaps. Returns list of (label, wandb.Image)."""
    images = []
    try:
        if isinstance(template_coords, torch.Tensor):
            template_coords = template_coords.cpu().numpy()
            template_coords_mask = template_coords_mask.cpu().numpy()
        n_slots = template_coords.shape[0]
        n_tokens = template_coords.shape[1]
        for s in range(n_slots):
            mask = template_coords_mask[s]
            if not np.any(mask > 0):
                continue
            n_valid = int((mask > 0).sum())
            fig, ax = plt.subplots(1, 1, figsize=(6, 5))
            im = _distogram_from_coords(
                template_coords[s], mask, f"Input Template Distogram (slot {s}, {n_valid}/{n_tokens} tokens)", ax
            )
            plt.colorbar(im, ax=ax, label="Distance (A)", shrink=0.8)
            plt.tight_layout()
            images.append((f"slot{s}", wandb.Image(fig)))
            plt.close(fig)
    except Exception as e:
        logger.warning(f"Template distogram creation failed: {e}")
    return images


def create_contact_map_image(contact_map, contact_map_mask, title_prefix="Input"):
    """Create a tri-valued contact map heatmap.

    Encoding: contact > 0 → in-contact (black), contact < 0 → far-apart (white),
    contact == 0 with mask=1 → in-between (mid-gray), mask=0 → masked (mid-gray).
    """
    try:
        if isinstance(contact_map, torch.Tensor):
            contact_map = contact_map.cpu().numpy()
            contact_map_mask = contact_map_mask.cpu().numpy()
        display = np.full_like(contact_map, 0.5, dtype=np.float32)
        valid = contact_map_mask > 0
        display[valid & (contact_map > 0)] = 1.0
        display[valid & (contact_map == 0)] = 0.5
        display[valid & (contact_map < 0)] = 0.0
        n_contacts = int((contact_map[valid] > 0).sum()) // 2
        n_far = int((contact_map[valid] < 0).sum()) // 2
        fig, ax = plt.subplots(1, 1, figsize=(6, 5))
        ax.imshow(display, cmap="Greys", origin="upper", aspect="equal", vmin=0, vmax=1)
        ax.set_title(f"{title_prefix} Contact Map ({n_contacts} contacts, {n_far} far)")
        ax.set_xlabel("Token index")
        ax.set_ylabel("Token index")
        plt.tight_layout()
        img = wandb.Image(fig)
        plt.close(fig)
        return img
    except Exception as e:
        logger.warning(f"Contact map creation failed: {e}")
        return None


def create_predicted_distogram_image(pred_cif_path, n_tokens):
    """Create a distogram from predicted structure CIF."""
    try:
        from scripts.evaluate_constraints import load_cif_c1_coords

        pred_coords_dict = load_cif_c1_coords(pred_cif_path)
        # Build ordered coordinate array
        # Chains in order: A, B, C, ...
        chains = sorted(set(c for c, _ in pred_coords_dict.keys()))
        ordered_coords = []
        for chain in chains:
            chain_res = sorted(r for c, r in pred_coords_dict.keys() if c == chain)
            for r in chain_res:
                ordered_coords.append(pred_coords_dict[(chain, r)])

        coords = np.array(ordered_coords[:n_tokens])
        mask = np.ones(len(coords), dtype=np.int32)

        fig, ax = plt.subplots(1, 1, figsize=(6, 5))
        im = _distogram_from_coords(coords, mask, "Predicted Distogram", ax)
        plt.colorbar(im, ax=ax, label="Distance (A)", shrink=0.8)
        plt.tight_layout()
        img = wandb.Image(fig)
        plt.close(fig)
        return img
    except Exception as e:
        logger.warning(f"Predicted distogram creation failed: {e}")
        return None


def create_template_vs_pred_overlay(template_coords, template_mask, pred_cif_path, n_tokens):
    """Side-by-side template vs predicted distograms."""
    try:
        from scripts.evaluate_constraints import load_cif_c1_coords

        pred_coords_dict = load_cif_c1_coords(pred_cif_path)
        chains = sorted(set(c for c, _ in pred_coords_dict.keys()))
        ordered_coords = []
        for chain in chains:
            chain_res = sorted(r for c, r in pred_coords_dict.keys() if c == chain)
            for r in chain_res:
                ordered_coords.append(pred_coords_dict[(chain, r)])
        pred_coords = np.array(ordered_coords[:n_tokens])
        pred_mask = np.ones(len(pred_coords), dtype=np.int32)

        if isinstance(template_coords, torch.Tensor):
            template_coords = template_coords.cpu().numpy()
            template_mask = template_mask.cpu().numpy()

        # Use first valid template slot
        slot = 0
        for s in range(template_coords.shape[0]):
            if np.any(template_mask[s] > 0):
                slot = s
                break

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        n_valid = int((template_mask[slot] > 0).sum())
        im1 = _distogram_from_coords(
            template_coords[slot], template_mask[slot], f"Input Template ({n_valid} tokens)", axes[0]
        )
        plt.colorbar(im1, ax=axes[0], label="Distance (A)", shrink=0.8)
        im2 = _distogram_from_coords(pred_coords, pred_mask, "Predicted", axes[1])
        plt.colorbar(im2, ax=axes[1], label="Distance (A)", shrink=0.8)
        plt.tight_layout()
        img = wandb.Image(fig)
        plt.close(fig)
        return img
    except Exception as e:
        logger.warning(f"Overlay distogram creation failed: {e}")
        return None


def save_atom_template_pdb(atom_template_coords, atom_template_mask, atom_array, output_path):
    """Write revealed atom template coordinates as a PDB file for wandb visualization.

    Uses the query atom_array for metadata (atom names, residue info, elements).
    """
    try:
        if isinstance(atom_template_coords, torch.Tensor):
            atom_template_coords = atom_template_coords.cpu().numpy()
        if isinstance(atom_template_mask, torch.Tensor):
            atom_template_mask = atom_template_mask.cpu().numpy()

        # Per-slot tensors (T, N_atom, *) -> collapse to per-atom: slots are disjoint
        # (the inference builder puts the motif in slot 0), so sum coords / OR masks.
        if atom_template_coords.ndim == 3:
            atom_template_coords = atom_template_coords.sum(axis=0)
        if atom_template_mask.ndim == 2:
            atom_template_mask = (atom_template_mask > 0).any(axis=0).astype(np.int32)

        revealed = np.where(atom_template_mask > 0)[0]
        if len(revealed) == 0:
            return False

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w") as f:
            f.write("REMARK   Atom template (revealed atoms)\n")
            for serial, idx in enumerate(revealed, 1):
                x, y, z = atom_template_coords[idx]
                aname = atom_array.atom_name[idx] if idx < len(atom_array) else "UNK"
                rname = (atom_array.res_name[idx] if idx < len(atom_array) else "UNK")[:3]
                cid = (str(atom_array.auth_asym_id[idx]) if idx < len(atom_array) else "A")[:1]
                rid = int(atom_array.res_id[idx]) % 10000 if idx < len(atom_array) else 0
                elem = atom_array.element[idx][:2].strip() if idx < len(atom_array) else "C"
                f.write(
                    f"ATOM  {serial:5d} {aname:<4s} {rname:>3s} {cid:1s}{rid:4d}    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {elem:>2s}\n"
                )
            f.write("END\n")
        return True
    except Exception as e:
        logger.warning(f"Atom template PDB save failed: {e}")
        return False


def compute_constraint_metrics(pred_cif_path, conditioning):
    """Compute template RMSD and contact satisfaction for a prediction."""
    metrics = {}
    try:
        from scripts.evaluate_constraints import (
            compute_template_rmsd,
            compute_ligand_template_rmsd,
            compute_contact_satisfaction,
        )

        if "template_cif" in conditioning:
            tmpl_result = compute_template_rmsd(
                pred_cif=pred_cif_path,
                template_cif=conditioning["template_cif"],
                chain_mapping=conditioning.get("template_chain_mapping", {}),
                residue_offset=conditioning.get("template_residue_offset", {}),
                residue_map=conditioning.get("template_residue_map"),
            )
            metrics["template_rmsd"] = tmpl_result["rmsd"]
            metrics["template_n_mapped"] = tmpl_result["n_mapped"]

            # Ligand RMSD (if ligand chain mapping exists)
            has_lig = any(k.startswith("L") for k in conditioning.get("template_chain_mapping", {}))
            if has_lig:
                lig_result = compute_ligand_template_rmsd(
                    pred_cif=pred_cif_path,
                    template_cif=conditioning["template_cif"],
                    chain_mapping=conditioning.get("template_chain_mapping", {}),
                    residue_offset=conditioning.get("template_residue_offset", {}),
                )
                metrics["ligand_rmsd_aligned"] = lig_result["ligand_rmsd_aligned"]
                metrics["ligand_rmsd_global"] = lig_result["ligand_rmsd_global"]
                metrics["ligand_n_atoms"] = lig_result["n_atoms_matched"]

        contact_pairs = conditioning.get("contact_pairs", [])
        if contact_pairs:
            contact_result = compute_contact_satisfaction(
                pred_cif=pred_cif_path,
                contact_pairs=contact_pairs,
                threshold=12.0,
            )
            metrics["contact_satisfaction"] = contact_result["satisfaction_rate"]
            metrics["contacts_satisfied"] = contact_result["n_satisfied"]
            metrics["contacts_total"] = contact_result["n_total"]
            dists = [c["distance"] for c in contact_result["per_contact"] if c["distance"] is not None]
            if dists:
                metrics["contact_mean_distance"] = np.mean(dists)
    except Exception as e:
        logger.warning(f"Constraint metric computation failed: {e}")
    return metrics


# -----------------------------------------------------------------------
# Runner
# -----------------------------------------------------------------------


class NucleoInferenceRunner(object):
    """Lightweight inference runner for Nucleo structure prediction."""

    def __init__(self, configs: Any) -> None:
        self.configs = configs
        self.use_wandb = getattr(configs, "use_wandb", False) and HAS_WANDB
        self.init_env()
        self.init_basics()
        self.init_log()
        self.init_model()
        self.load_checkpoint()
        self.init_dumper(
            need_atom_confidence=configs.need_atom_confidence,
            sorted_by_ranking_score=configs.sorted_by_ranking_score,
        )
        # Track which input conditioning has been logged (only log once per sample)
        self._input_logged = set()

    def init_env(self) -> None:
        self.print(
            f"Distributed environment: world size: {DIST_WRAPPER.world_size}, "
            f"global rank: {DIST_WRAPPER.rank}, local rank: {DIST_WRAPPER.local_rank}"
        )
        self.use_cuda = torch.cuda.device_count() > 0
        if self.use_cuda:
            self.device = torch.device(f"cuda:{DIST_WRAPPER.local_rank}")
            os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            all_gpu_ids = ",".join(str(x) for x in range(torch.cuda.device_count()))
            devices = os.getenv("CUDA_VISIBLE_DEVICES", all_gpu_ids)
            logging.info(f"LOCAL_RANK: {DIST_WRAPPER.local_rank} - CUDA_VISIBLE_DEVICES: [{devices}]")
            torch.cuda.set_device(self.device)
        else:
            self.device = torch.device("cpu")

        if DIST_WRAPPER.world_size > 1:
            # Not the 30-minute default: a worker waits at the barrier before postprocessing for as long as the slowest
            # worker's targets take, and NCCL's watchdog would kill the run after this timeout.
            dist.init_process_group(backend="nccl", timeout=datetime.timedelta(days=7))

        logging.info("Finished init ENV.")

    def init_basics(self) -> None:
        self.dump_dir = self.configs.dump_dir
        self.error_dir = opjoin(self.dump_dir, "ERR")
        os.makedirs(self.dump_dir, exist_ok=True)
        os.makedirs(self.error_dir, exist_ok=True)

    def init_log(self) -> None:
        if self.use_wandb and DIST_WRAPPER.rank == 0:
            run_name = getattr(self.configs, "wandb_run_name", None)
            if run_name is None:
                run_name = f"predict_{os.path.basename(self.configs.input_json_path).split('.')[0]}"
            wandb.init(
                project=getattr(self.configs, "project", "Nucleo"),
                entity=getattr(self.configs, "wandb_entity", None) or None,
                name=run_name,
                config=dict(self.configs) if hasattr(self.configs, "items") else {},
                tags=["inference", "rna_puzzles"],
            )
            self.print(f"wandb initialized: {run_name}")

    def init_model(self) -> None:
        self.model = Nucleo(self.configs).to(self.device)

    def load_checkpoint(self) -> None:
        checkpoint_path = f"{self.configs.load_checkpoint_dir}/{self.configs.model_name}.pt"
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        self.print(f"Loading from {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, self.device)
        sample_key = list(checkpoint["model"].keys())[0]
        if sample_key.startswith("module."):
            checkpoint["model"] = {k[len("module.") :]: v for k, v in checkpoint["model"].items()}

        # Filter shape-mismatched keys when load_strict=False.
        dropped = []
        if not self.configs.load_strict:
            own_state = self.model.state_dict()
            filtered = {}
            for k, v in checkpoint["model"].items():
                if k in own_state and own_state[k].shape != v.shape:
                    dropped.append((k, tuple(v.shape), tuple(own_state[k].shape)))
                else:
                    filtered[k] = v
            if dropped:
                print(f"Dropped {len(dropped)} shape-mismatched keys (load_strict=False). First 5: {dropped[:5]}")
            checkpoint["model"] = filtered

        if getattr(self.configs, "dump_chemmap", False):
            head_keys = [k for k in self.model.state_dict() if k.startswith("chemical_mapping_head.")]
            absent = [k for k in head_keys if k not in checkpoint["model"]]
            if not head_keys or absent:
                raise ChemmapError(
                    f"--dump_chemmap: {len(absent) if head_keys else 'all'} chemical_mapping_head parameters are "
                    f"missing from {checkpoint_path} (e.g. {absent[:3]}); this checkpoint carries no chemical-mapping "
                    "head"
                )
            self.print(
                f"Chemical-mapping head: all {len(head_keys)} tensors loaded from the checkpoint (the dumped "
                "profiles are meaningful only for a checkpoint with a trained head)"
            )

        missing, unexpected = self.model.load_state_dict(
            state_dict=checkpoint["model"],
            strict=self.configs.load_strict,
        )
        self.print(f"Checkpoint load: missing={len(missing)}, unexpected={len(unexpected)}")
        if unexpected:
            self.print(
                "WARNING: checkpoint weights not used by this model (check the architecture flags): "
                f"{sorted({k.removeprefix('module.').split('.')[0] for k in unexpected})}"
            )
        guard_load(self.model.state_dict().keys(), missing, unexpected, RUN_ARGS["override_ckpt_config"], self.print)
        guard_release_load(checkpoint, missing, unexpected, dropped, RUN_ARGS["override_ckpt_config"], self.print)

        self.model.eval()
        if getattr(self.configs, "inference_dropout", False):
            # No inference dropout by default: the flag applies training-rate Pairformer dropout, so refuse it unless
            # the experiment opts in explicitly.
            if os.environ.get("NUCLEO_ALLOW_INFERENCE_DROPOUT") != "1":
                raise SystemExit(
                    "--inference_dropout True refused: set NUCLEO_ALLOW_INFERENCE_DROPOUT=1 only for a "
                    "deliberate dropout experiment (it applies training-rate pairformer dropout "
                    "at inference)"
                )
            self.model.pairformer_stack.train()
            self.print("Inference dropout ENABLED (pairformer_stack in train mode)")
            self.print(
                "WARNING: --inference_dropout True applies the pairformer's TRAINING-rate dropout at inference. "
                "Samples differ from a dropout-free run and its effect on accuracy is untested at scale. Use it only "
                "on purpose; the default is False."
            )
        else:
            self.print("Standard eval mode (all dropout disabled)")

        self.print("Finished loading checkpoint.")

    def init_dumper(
        self,
        need_atom_confidence: bool = False,
        sorted_by_ranking_score: bool = True,
    ):
        self.dumper = DataDumper(
            base_dir=self.dump_dir,
            need_atom_confidence=need_atom_confidence,
            sorted_by_ranking_score=sorted_by_ranking_score,
            structure_format="cif",
        )

    @torch.no_grad()
    def predict(self, data: Mapping[str, Mapping[str, Any]]) -> dict[str, torch.Tensor]:
        eval_precision = {
            "fp32": torch.float32,
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
        }[self.configs.dtype]

        enable_amp = (
            torch.autocast(device_type="cuda", dtype=eval_precision) if torch.cuda.is_available() else nullcontext()
        )

        data = to_device(data, self.device)
        with enable_amp:
            prediction, _, _ = self.model(
                input_feature_dict=data["input_feature_dict"],
                label_full_dict=None,
                label_dict=None,
                mode="inference",
            )

        return prediction

    def log_input_conditioning(self, sample_name: str, feat: dict, conditioning: Optional[dict], step: int):
        """Log input conditioning visualizations to wandb (once per sample)."""
        if not self.use_wandb or DIST_WRAPPER.rank != 0:
            return
        if sample_name in self._input_logged:
            return
        self._input_logged.add(sample_name)

        log_dict = {}

        # Template distograms
        if "template_coords" in feat:
            tc = feat["template_coords"]
            tm = feat["template_coords_mask"]
            if isinstance(tc, torch.Tensor):
                tc = tc.cpu().numpy()
                tm = tm.cpu().numpy()
            distogram_imgs = create_template_distogram_images(tc, tm)
            for label, img in distogram_imgs:
                log_dict[f"Input_Template_Distogram_{label}/{sample_name}"] = img

            n_t = feat["n_templates"]
            if isinstance(n_t, torch.Tensor):
                n_t = n_t.item() if n_t.numel() == 1 else n_t[0].item()
            n_mapped = int(tm.sum())
            log_dict[f"Input_Template_Info/{sample_name}"] = wandb.Table(
                columns=["n_templates", "n_mapped_tokens"],
                data=[[int(n_t), n_mapped]],
            )

        # Contact map
        if "contact_map" in feat:
            cm = feat["contact_map"]
            cmm = feat["contact_map_mask"]
            img = create_contact_map_image(cm, cmm, title_prefix="Input")
            if img is not None:
                log_dict[f"Input_Contact_Map/{sample_name}"] = img

        # Conditioning summary
        if conditioning:
            cond_summary = {}
            if "template_cif" in conditioning:
                cond_summary["template_cif"] = os.path.basename(conditioning["template_cif"])
                cond_summary["chain_mapping"] = str(conditioning.get("template_chain_mapping", {}))
                cond_summary["residue_offset"] = str(conditioning.get("template_residue_offset", {}))
            if "contact_pairs" in conditioning:
                cond_summary["n_contact_pairs"] = len(conditioning["contact_pairs"])
            log_dict[f"Conditioning_Summary/{sample_name}"] = wandb.Table(
                columns=list(cond_summary.keys()),
                data=[list(cond_summary.values())],
            )
        else:
            log_dict[f"Conditioning_Summary/{sample_name}"] = wandb.Table(
                columns=["type"],
                data=[["unconditioned"]],
            )

        if log_dict:
            wandb.log(log_dict, step=step)

    def log_prediction(
        self,
        sample_name: str,
        seed: int,
        sample_idx: int,
        pred_cif_path: str,
        pred_pdb_path: str,
        conf_json_path: str,
        feat: dict,
        conditioning: Optional[dict],
        n_tokens: int,
        step: int,
        atom_array=None,
        saved_atom_template: Optional[dict] = None,
    ):
        """Log a single prediction to wandb: structure, distogram, constraint metrics."""
        if not self.use_wandb or DIST_WRAPPER.rank != 0:
            return

        sid = f"{sample_name}/seed{seed}_s{sample_idx}"
        log_dict = {}

        # Predicted 3D structure
        pdb_path = pred_pdb_path if os.path.exists(pred_pdb_path) else pred_cif_path
        if os.path.exists(pdb_path):
            try:
                log_dict[f"Predicted_3D/{sid}"] = wandb.Molecule(pdb_path)
            except Exception as e:
                logger.warning(f"Could not log molecule: {e}")

        # Atom template 3D, if provided: use the saved copy, since the model consumes the keys
        if (
            saved_atom_template
            and "atom_template_coords" in saved_atom_template
            and atom_array is not None
            and sample_idx == 0
        ):
            at_mask = saved_atom_template["atom_template_mask"]
            n_revealed = int(at_mask.sum().item()) if isinstance(at_mask, torch.Tensor) else int(np.sum(at_mask > 0))
            logger.info(f"[wandb] Atom template: {n_revealed} revealed atoms, saving PDB...")
            at_pdb_dir = os.path.join(self.configs.dump_dir, sample_name, "atom_templates")
            at_pdb_path = os.path.join(at_pdb_dir, f"atom_template_{sample_name}_seed{seed}.pdb")
            ok = save_atom_template_pdb(
                saved_atom_template["atom_template_coords"],
                saved_atom_template["atom_template_mask"],
                atom_array,
                at_pdb_path,
            )
            if ok and os.path.exists(at_pdb_path):
                try:
                    log_dict[f"Atom_Template_3D/{sample_name}"] = wandb.Molecule(at_pdb_path)
                    logger.info(f"[wandb] Atom template logged to wandb: {at_pdb_path}")
                except Exception as e:
                    logger.warning(f"Could not log atom template molecule: {e}")

        # Predicted distogram
        if os.path.exists(pred_cif_path):
            pred_disto = create_predicted_distogram_image(pred_cif_path, n_tokens)
            if pred_disto is not None:
                log_dict[f"Predicted_Distogram/{sid}"] = pred_disto

        # Side-by-side template vs predicted
        if "template_coords" in feat and os.path.exists(pred_cif_path):
            overlay = create_template_vs_pred_overlay(
                feat["template_coords"], feat["template_coords_mask"], pred_cif_path, n_tokens
            )
            if overlay is not None:
                log_dict[f"Template_vs_Predicted/{sid}"] = overlay

        # Confidence metrics
        if os.path.exists(conf_json_path):
            with open(conf_json_path) as f:
                conf = json.load(f)
            log_dict[f"pLDDT/{sid}"] = conf.get("plddt", 0)
            log_dict[f"ranking_score/{sid}"] = conf.get("ranking_score", 0)
            log_dict[f"ptm/{sid}"] = conf.get("ptm", 0)
            chain_plddt = conf.get("chain_plddt", [])
            for ci, cp in enumerate(chain_plddt):
                log_dict[f"chain_pLDDT_chain{ci}/{sid}"] = cp

        # Constraint satisfaction metrics
        if conditioning and os.path.exists(pred_cif_path):
            constraint_metrics = compute_constraint_metrics(pred_cif_path, conditioning)
            for key, val in constraint_metrics.items():
                if val is not None and not (isinstance(val, float) and np.isnan(val)):
                    log_dict[f"constraint_{key}/{sid}"] = val

        if log_dict:
            wandb.log(log_dict, step=step)

    def update_model_configs(self, new_configs: Any) -> None:
        self.model.configs = new_configs

    def print(self, msg: str):
        if DIST_WRAPPER.rank == 0:
            logger.info(msg)


class ChemmapError(RuntimeError):
    """A --dump_chemmap precondition failed; stops the run instead of skipping the sample."""


def save_chemmap(dumper: DataDumper, sample_name: str, seed: int, prediction: dict) -> str:
    """Write the chemical-mapping head's 1D output to <name>_seed_<S>_chemmap.npz next to the structures.

    Key chemmap_1d, float32 [N_sample, N_token, C] (channel 0 = DMS, 1 = 2A3), in the sample order of the
    summary_confidence files.
    """
    profile = prediction.get("profile_1D")
    if profile is None:
        raise ChemmapError(f"{sample_name}: the chemical-mapping head produced no 1D output")
    profile = profile.float().cpu().numpy()
    n_sample = prediction["coordinate"].shape[0]
    if profile.ndim != 3 or profile.shape[0] != n_sample:
        raise ChemmapError(f"{sample_name}: chemmap shape {profile.shape} does not match {n_sample} structures")
    ordered = np.empty_like(profile, dtype=np.float32)
    for idx, rank in enumerate(dumper._get_ranker_indices(prediction)):
        ordered[int(rank)] = profile[idx]
    out_dir = opjoin(dumper._get_dump_dir("", sample_name, seed), "predictions")
    os.makedirs(out_dir, exist_ok=True)
    path = opjoin(out_dir, f"{dumper._safe_path_name(sample_name)}_seed_{seed}_chemmap.npz")
    np.savez_compressed(path, chemmap_1d=ordered)
    return path


_KEEP = object()


def update_inference_configs(configs: Any, N_token: int, N_atom: int = 0, default_chunk: Any = _KEEP):
    """Adjust AMP settings based on token count to avoid OOM, and serialize the diffusion sample axis
    (infer_setting.sample_diffusion_chunk_size 1) above 2,560 tokens or 20,000 atoms, as runner/inference_rna.py
    _adaptive_memory_downgrade does; a smaller target gets
    default_chunk, the run's configured value, so a large target does not leave chunking on for the next one (not
    given: the current value is kept)."""
    if N_token > 3840:
        configs.skip_amp.confidence_head = False
        configs.skip_amp.sample_diffusion = False
    elif N_token > 2560:
        configs.skip_amp.confidence_head = False
        configs.skip_amp.sample_diffusion = True
    else:
        configs.skip_amp.confidence_head = True
        configs.skip_amp.sample_diffusion = True
    if N_token > 2560 or N_atom > 20000:
        configs.infer_setting.sample_diffusion_chunk_size = 1
    elif default_chunk is not _KEEP:
        configs.infer_setting.sample_diffusion_chunk_size = default_chunk
    return configs


def reseeded_batches(dataloader: DataLoader, seed: int, deterministic: bool):
    """Yield the loader's batches one target at a time, reseeding before each, so every target in a JSON gets the
    structures it gets when run alone (the earlier targets no longer shift its RNG stream)."""
    for idx in dataloader.sampler:
        seed_everything(seed=seed, deterministic=deterministic)
        yield from DataLoader(
            Subset(dataloader.dataset, [idx]),
            batch_size=1,
            collate_fn=dataloader.collate_fn,
            num_workers=dataloader.num_workers,
        )


def infer_predict(runner: NucleoInferenceRunner, configs: Any) -> None:
    """Main inference loop: iterate over seeds and samples."""
    logger.info(f"Loading data from\n{configs.input_json_path}")

    # Load the original JSON to access conditioning blocks for logging
    with open(configs.input_json_path) as f:
        input_samples = json.load(f)
    sample_conditioning = {s["name"]: s.get("conditioning") for s in input_samples}

    try:
        dataloader = get_rna_inference_dataloader(configs=configs)
    except Exception as e:
        error_message = f"{e}:\n{traceback.format_exc()}"
        logger.info(error_message)
        with open(opjoin(runner.error_dir, "error.txt"), "a") as f:
            f.write(error_message)
        return

    num_data = len(dataloader.dataset)
    dump_chemmap = bool(getattr(configs, "dump_chemmap", False))
    t0_start = time.time()
    default_chunk = configs.infer_setting.sample_diffusion_chunk_size  # restored after a large target
    global_step = 0

    for seed in configs.seeds:
        t1_start = time.time()

        for batch in reseeded_batches(dataloader, seed, configs.deterministic):
            try:
                t2_start = time.time()
                data, atom_array, data_error_message = batch[0]
                sample_name = data["sample_name"]

                if len(data_error_message) > 0:
                    logger.info(data_error_message)
                    with open(opjoin(runner.error_dir, f"{sample_name}.txt"), "a") as f:
                        f.write(data_error_message)
                    continue

                n_tokens = data["N_token"].item()
                logger.info(
                    f"[Rank {DIST_WRAPPER.rank} ({data['sample_index'] + 1}/{num_data})] "
                    f"{sample_name}: N_asym {data['N_asym'].item()}, "
                    f"N_token {n_tokens}, N_atom {data['N_atom'].item()}, "
                    f"N_msa {data['N_msa'].item()}"
                )

                # Log conditioning info
                feat = data["input_feature_dict"]
                # Save atom template tensors before predict(): the model consumes them
                saved_atom_template = {}
                if "atom_template_coords" in feat:
                    saved_atom_template["atom_template_coords"] = (
                        feat["atom_template_coords"].clone()
                        if isinstance(feat["atom_template_coords"], torch.Tensor)
                        else feat["atom_template_coords"].copy()
                    )
                if "atom_template_mask" in feat:
                    saved_atom_template["atom_template_mask"] = (
                        feat["atom_template_mask"].clone()
                        if isinstance(feat["atom_template_mask"], torch.Tensor)
                        else feat["atom_template_mask"].copy()
                    )
                has_templates = "template_coords" in feat and "n_templates" in feat
                has_dgram = "rna_pred_distogram_mask" in feat
                has_contacts = "contact_map" in feat
                cond_str = []
                if has_templates:
                    n_t = (
                        feat["n_templates"].item()
                        if feat["n_templates"].numel() == 1
                        else feat["n_templates"][0].item()
                    )
                    cond_str.append(f"templates={n_t}")
                if has_dgram:
                    # A precomputed distogram carries no template_coords, so without this branch a
                    # fully-conditioned run logs "unconditioned".
                    cond_str.append(f"distogram_pairs={int(feat['rna_pred_distogram_mask'].sum().item()) // 2}")
                if has_contacts:
                    n_c = feat["contact_map"].sum().item() // 2
                    cond_str.append(f"contacts={n_c}")
                if not cond_str:
                    cond_str.append("unconditioned")
                logger.info(f"  Conditioning: {', '.join(cond_str)}")
                if dump_chemmap:
                    fed = [k for k in ("profile_1D", "profile_2D") if k in feat]
                    if fed:
                        raise ChemmapError(
                            f"{sample_name}: {fed} present in the input features; --dump_chemmap "
                            "never takes measured chemical-mapping data as input"
                        )

                # Log input conditioning to wandb (once per sample)
                conditioning = sample_conditioning.get(sample_name)
                runner.log_input_conditioning(sample_name, feat, conditioning, step=global_step)

                new_configs = update_inference_configs(configs, n_tokens, int(data["N_atom"].item()), default_chunk)
                runner.update_model_configs(new_configs)
                prediction = runner.predict(data)

                runner.dumper.dump(
                    dataset_name="",
                    pdb_id=sample_name,
                    seed=seed,
                    pred_dict=prediction,
                    atom_array=atom_array,
                    entity_poly_type=data["entity_poly_type"],
                )
                if dump_chemmap:
                    save_chemmap(runner.dumper, sample_name, seed, prediction)

                t2_end = time.time()
                logger.info(
                    f"[Rank {DIST_WRAPPER.rank}] {sample_name} succeeded. "
                    f"Forward time: {t2_end - t2_start:.1f}s. "
                    f"Results: {configs.dump_dir}"
                )

                # Log each prediction sample to wandb
                n_sample = configs.sample_diffusion.N_sample
                for sample_idx in range(n_sample):
                    pred_base = opjoin(
                        configs.dump_dir,
                        sample_name,
                        f"seed_{seed}",
                        "predictions",
                        f"{sample_name}_seed_{seed}_sample_{sample_idx}",
                    )
                    pred_cif = f"{pred_base}.cif"
                    pred_pdb = f"{pred_base}.pdb"
                    conf_json = (
                        pred_base.replace(f"_sample_{sample_idx}", f"_summary_confidence_sample_{sample_idx}") + ".json"
                    )

                    runner.log_prediction(
                        sample_name=sample_name,
                        seed=seed,
                        sample_idx=sample_idx,
                        pred_cif_path=pred_cif,
                        pred_pdb_path=pred_pdb,
                        conf_json_path=conf_json,
                        feat=feat,
                        conditioning=conditioning,
                        n_tokens=n_tokens,
                        step=global_step,
                        atom_array=atom_array,
                        saved_atom_template=saved_atom_template,
                    )
                    global_step += 1

                torch.cuda.empty_cache()

            except ChemmapError:
                raise
            except Exception as e:
                error_message = (
                    f"[Rank {DIST_WRAPPER.rank}] {data.get('sample_name', '?')} {e}:\n{traceback.format_exc()}"
                )
                logger.info(error_message)
                with open(opjoin(runner.error_dir, f"{sample_name}.txt"), "a") as f:
                    f.write(error_message)
                if hasattr(torch.cuda, "empty_cache"):
                    torch.cuda.empty_cache()

        t1_end = time.time()
        logger.info(f"[Rank {DIST_WRAPPER.rank}] Seed {seed} done. Time: {t1_end - t1_start:.1f}s.")

    t0_end = time.time()
    logger.info(f"[Rank {DIST_WRAPPER.rank}] All seeds done. Total: {t0_end - t0_start:.1f}s.")

    # Rank 0 scans the shared dump_dir below (postprocessing, ranking): every worker must have written its targets first.
    DIST_WRAPPER.barrier()

    # --- Post-prediction structural cleanup (optional) ---
    # Runs the configured postprocess recipe (off by default) on every prediction CIF and writes
    # refined CIFs + per-prediction refinement stats to
    # `{dump_dir}/{sample_name}/seed_<S>/predictions/refined/`. Controlled by
    # configs.postprocess.{recipe, model_family, openmm_iter, openmm_k}.
    pp_cfg = getattr(configs, "postprocess", None)
    pp_recipe = getattr(pp_cfg, "recipe", "none") if pp_cfg else "none"
    if pp_recipe != "none" and DIST_WRAPPER.rank == 0:
        try:
            from runner.postprocess import postprocess_dir
        except ImportError:
            from postprocess import postprocess_dir  # script-mode fallback
        pp_family = getattr(pp_cfg, "model_family", "auto")
        pp_iter = int(getattr(pp_cfg, "openmm_iter", 0) or 0) or None
        pp_k = float(getattr(pp_cfg, "openmm_k", 0.0))
        pp_phenix = bool(getattr(pp_cfg, "use_phenix", True))
        pp_skip = bool(getattr(pp_cfg, "skip_failures", True))
        for sample_name in sample_conditioning.keys():
            sample_dir = Path(configs.dump_dir) / sample_name
            for seed_dir in sorted(sample_dir.glob("seed_*/predictions")):
                try:
                    rows = postprocess_dir(
                        seed_dir,
                        recipe=pp_recipe,
                        model_family=pp_family,
                        glob="*.cif",
                        out_subdir="refined",
                        openmm_iter=pp_iter,
                        openmm_k=pp_k,
                        use_phenix_for_clash=pp_phenix,
                    )
                    n_ok = sum(1 for s in rows if s.status == "ok")
                    logger.info(f"[Postprocess] {seed_dir}: {n_ok}/{len(rows)} ok (recipe={pp_recipe})")
                except Exception as e:
                    msg = f"[Postprocess] failed on {seed_dir}: {e}"
                    if pp_skip:
                        logger.warning(msg)
                    else:
                        raise

    # --- Post-prediction top-N ranking (optional) ---
    # Writes `{dump_dir}/{sample_name}/top_{N}_by_{rank_by}/` with symlinks +
    # manifest.tsv. Controlled by configs.ranking.{top_n, rank_by, random_seed}.
    ranking_cfg = getattr(configs, "ranking", None)
    top_n = int(getattr(ranking_cfg, "top_n", 0) or 0) if ranking_cfg else 0
    if top_n > 0 and DIST_WRAPPER.rank == 0:
        try:
            from runner.rank_predictions import rank_and_symlink
        except ImportError:
            from rank_predictions import rank_and_symlink  # fallback when run as script
        rank_by = getattr(ranking_cfg, "rank_by", "plddt")
        random_seed = int(getattr(ranking_cfg, "random_seed", 101))
        for sample_name in sample_conditioning.keys():
            try:
                rank_and_symlink(
                    dump_dir=configs.dump_dir,
                    sample_name=sample_name,
                    top_n=top_n,
                    rank_by=rank_by,
                    random_seed=random_seed,
                )
            except Exception as e:
                logger.warning(f"[Rank] ranking failed for {sample_name}: {e}")

    if runner.use_wandb and DIST_WRAPPER.rank == 0:
        wandb.finish()


def main(configs: Any) -> None:
    runner = NucleoInferenceRunner(configs)
    infer_predict(runner, configs)


def update_gpu_compatible_configs(configs: Any) -> Any:
    """Enforce fp32 on older GPUs (V100 etc.)."""
    if not torch.cuda.is_available():
        return configs
    capability = torch.cuda.get_device_capability()
    cc = capability[0] + capability[1] / 10.0
    if 7.0 <= cc < 8.0:
        configs.dtype = "fp32"
        configs.triangle_attention = "torch"
        configs.triangle_multiplicative = "torch"
        logger.info("GPU capability < 8.0: enforcing fp32 and torch kernels.")
    return configs


def run() -> None:
    LOG_FORMAT = "%(asctime)s,%(msecs)-3d %(levelname)-8s [%(filename)s:%(lineno)s %(funcName)s] %(message)s"
    logging.basicConfig(
        format=LOG_FORMAT,
        level=logging.INFO,
        datefmt="%Y-%m-%d %H:%M:%S",
        filemode="w",
    )
    # The CCD files before anything else: without them every target fails while featurizing (runner/ccd_check.py).
    require_ccd_files("predict_rna.py")

    # Merge configs: base + data + Nucleo inference
    pop_runner_args()  # --ckpt_config / --override_ckpt_config (runner/ckpt_config.py)
    configs = {**configs_base, **{"data": data_configs}, **inference_rna_configs, "dump_chemmap": False}
    configs = parse_configs(
        configs=configs,
        arg_str=parse_sys_args(),
        fill_required_with_null=True,
    )

    model_name = configs.model_name
    logger.info(f"Nucleo Inference: model={model_name}, dtype={configs.dtype}")

    # Apply model-specific config overrides
    if model_name in model_configs:
        model_specifics = ConfigDict(model_configs[model_name])
        configs.update(model_specifics)
    # The checkpoint's own config (embedded / sidecar / --ckpt_config) for every flag the command line leaves unset.
    apply_checkpoint_config(
        configs,
        f"{configs.load_checkpoint_dir}/{configs.model_name}.pt",
        RUN_ARGS["ckpt_config"],
        RUN_ARGS["override_ckpt_config"],
        log=logger.info,
    )
    logger.info(
        f"Architecture: N_cycle={configs.model.N_cycle}, N_step={configs.sample_diffusion.N_step} "
        f"(model_configs override {'applied' if model_name in model_configs else 'NOT applied'})"
    )

    # Option values this code does not support stop the run here, not inside a target's error handling.
    require_supported_options("predict_rna.py", configs)
    if configs.dump_chemmap and not configs.data.chemical_mapping.enable_1D:
        raise ValueError("--dump_chemmap true needs --data.chemical_mapping.enable_1D true (the head's 1D output)")

    configs = update_gpu_compatible_configs(configs)

    logger.info(f"Triangle kernels: mult={configs.triangle_multiplicative}, attn={configs.triangle_attention}")
    logger.info(
        f"Diffusion: N_step={configs.sample_diffusion.N_step}, "
        f"N_sample={configs.sample_diffusion.N_sample}, "
        f"gamma0={configs.sample_diffusion.gamma0}"
    )
    logger.info(f"Seeds: {configs.seeds}")
    logger.info(f"Inference dropout: {getattr(configs, 'inference_dropout', False)}")
    logger.info(f"wandb: {getattr(configs, 'use_wandb', False)}")
    _rcfg = getattr(configs, "ranking", None)
    if _rcfg is not None:
        _top_n = int(getattr(_rcfg, "top_n", 0) or 0)
        if _top_n > 0:
            logger.info(
                f"Post-prediction ranking: top_{_top_n}_by_"
                f"{getattr(_rcfg, 'rank_by', 'plddt')} "
                f"(random_seed={int(getattr(_rcfg, 'random_seed', 101))})"
            )
    _ppcfg = getattr(configs, "postprocess", None)
    if _ppcfg is not None:
        _recipe = getattr(_ppcfg, "recipe", "none")
        if _recipe != "none":
            logger.info(
                f"Post-prediction cleanup: recipe={_recipe}, "
                f"family={getattr(_ppcfg, 'model_family', 'auto')}, "
                f"openmm_iter={int(getattr(_ppcfg, 'openmm_iter', 0) or 0) or 'default'}, "
                f"openmm_k={float(getattr(_ppcfg, 'openmm_k', 0.0))}"
            )

    main(configs)


if __name__ == "__main__":
    run()
