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

import os

import dotenv

if not os.environ.get("NUCLEO_IGNORE_DOTENV"):  # set by the evals harness: a task takes only its own env
    dotenv.load_dotenv(".env")

import datetime
import hashlib
import json
import logging
import os
import sys
import re
import time
from argparse import Namespace
from contextlib import nullcontext
import traceback
from typing import Optional, List

import torch
import torch.distributed as dist
import wandb
import matplotlib.pyplot as plt
import numpy as np
from ml_collections.config_dict import ConfigDict
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm

from configs.configs_base import configs as configs_base
from configs.configs_data import DATA_ROOT_DIR, data_configs
from configs.configs_model_type import model_configs
from nucleo.config import parse_configs, parse_sys_args
from nucleo.config.config import save_config
from nucleo.data.dataloader_rna import get_dataloaders  # noqa: F401 (importing it sets the loader's warning filters)
from nucleo.data.inference.entity_split import one_entity_per_polymer_chain, split_identical_entities_enabled
from nucleo.metrics.clash_metrics import ClashMetrics
from nucleo.metrics.lddt_metrics import LDDTMetrics
from nucleo.metrics.rmsd_metrics import RMSDMetrics
from nucleo.metrics.tmscore_casp_metrics import TMScoreCASPMetrics
from nucleo.model.loss_rna import NucleoLoss
from nucleo.model.nucleo import Nucleo
from nucleo.utils.distributed import DIST_WRAPPER
from nucleo.utils.metrics import SimpleMetricAggregator, load_category_map_for_test
from nucleo.utils.permutation.permutation import SymmetricPermutation
from nucleo.utils.seed import seed_everything
from nucleo.utils.torch_utils import autocasting_disable_decorator, to_device
from runner.ccd_check import require_ccd_files
from runner.option_check import require_supported_options
from runner.ckpt_config import (
    RUN_ARGS,
    apply_checkpoint_config,
    cli_keys,
    guard_load,
    guard_release_load,
    pop_runner_args,
)
from runner.ema import EMAWrapper
from runner.dumper import DataDumper
import warnings

warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message=".*not compatible with tight_layout.*",
    module="matplotlib.*",
)

torch.serialization.add_safe_globals([Namespace])

torch.backends.cuda.matmul.allow_tf32 = True


class AF3RNAInference(object):
    def __init__(self, configs):
        self.configs = configs
        self.failed_samples = []  # (test set, ema suffix, sample, error) of samples skipped on a non-OOM error
        self.init_env()
        self.init_basics()
        self.init_log()
        self.init_model()
        self.init_loss()
        self.init_data()
        if not configs.eval_checkpoint_dir:
            # Single checkpoint mode: load now
            self.try_load_checkpoint()
        # Sweep mode: checkpoints loaded per-iteration in evaluate_checkpoint_sweep()

    def init_basics(self):
        self.step = 0  # the step of the loaded checkpoint (names the outputs and the wandb x axis)

        self.run_name = self.configs.run_name + "_" + time.strftime("%Y%m%d_%H%M%S")
        run_names = DIST_WRAPPER.all_gather_object(self.run_name if DIST_WRAPPER.rank == 0 else None)
        self.run_name = [name for name in run_names if name is not None][0]
        self.run_dir = f"{self.configs.base_dir}/{self.run_name}"
        self.checkpoint_dir = f"{self.run_dir}/checkpoints"
        self.prediction_dir = f"{self.run_dir}/predictions"
        self.dump_dir = f"{self.run_dir}/dumps"
        self.error_dir = f"{self.run_dir}/errors"

        if DIST_WRAPPER.rank == 0:
            os.makedirs(self.run_dir, exist_ok=True)
            os.makedirs(self.checkpoint_dir, exist_ok=True)
            os.makedirs(self.prediction_dir, exist_ok=True)
            os.makedirs(self.dump_dir, exist_ok=True)
            os.makedirs(self.error_dir, exist_ok=True)
            save_config(
                self.configs,
                os.path.join(self.configs.base_dir, self.run_name, "config.yaml"),
            )

        # Ensure all ranks wait for directories to be created
        if DIST_WRAPPER.world_size > 1 and torch.distributed.is_initialized():
            torch.distributed.barrier()

        self.print(
            f"Using run name: {self.run_name}, run dir: {self.run_dir}, checkpoint_dir: "
            + f"{self.checkpoint_dir}, prediction_dir: {self.prediction_dir}, error_dir: {self.error_dir}"
        )

        # Initialize structure dumper for saving predicted structures during evaluation
        # CIF format is default: supports multi-char chain IDs and long residue names
        self.structure_format = getattr(self.configs, "structure_format", "cif")
        self.dumper = DataDumper(
            base_dir=self.prediction_dir,
            need_atom_confidence=getattr(self.configs, "save_atom_confidence", False),
            # Raw sample order, always: this runner's per-sample JSON writers and the TM-score paths index samples by their
            # raw position, so ranked file names would pair a sample's confidence with another sample's structure once
            # ranking_score varies. Rank from the JSONs' ranking_score instead. predict_rna.py keeps ranked names.
            sorted_by_ranking_score=False,
            structure_format=self.structure_format,
            gzip_output=getattr(self.configs, "gzip_output", False),
        )

        # Initialize ground truth dumper for saving ground truth structures (one-time)
        self.gt_base_dir = os.path.join(DATA_ROOT_DIR, "groundtruth")
        # All ranks can safely create this directory with exist_ok=True
        os.makedirs(self.gt_base_dir, exist_ok=True)
        self.gt_dumper = DataDumper(
            base_dir=self.gt_base_dir,
            need_atom_confidence=False,  # Ground truth doesn't need confidence
            sorted_by_ranking_score=False,  # Ground truth doesn't need sorting
            structure_format=self.structure_format,
        )

    def init_log(self):
        if self.configs.use_wandb and DIST_WRAPPER.rank == 0:
            wandb.init(
                project=self.configs.project,
                entity=self.configs.wandb_entity or None,
                name=self.run_name,
                config=vars(self.configs),
                id=self.configs.wandb_id or None,
                resume="allow",  # continue the same run when wandb_id is set (eval-curve continuation); new run when id is None
                tags=["test_v311", "ribonanza"],
            )

    def init_env(self):
        """Init pytorch/cuda envs."""
        logging.info(
            f"Distributed environment: world size: {DIST_WRAPPER.world_size}, "
            + f"global rank: {DIST_WRAPPER.rank}, local rank: {DIST_WRAPPER.local_rank}"
        )
        self.use_cuda = torch.cuda.device_count() > 0
        if self.use_cuda:
            self.device = torch.device("cuda:{}".format(DIST_WRAPPER.local_rank))
            os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            all_gpu_ids = ",".join(str(x) for x in range(torch.cuda.device_count()))
            devices = os.getenv("CUDA_VISIBLE_DEVICES", all_gpu_ids)
            logging.info(f"LOCAL_RANK: {DIST_WRAPPER.local_rank} - CUDA_VISIBLE_DEVICES: [{devices}]")
            torch.cuda.set_device(self.device)
        else:
            self.device = torch.device("cpu")
        if DIST_WRAPPER.world_size > 1:
            timeout_seconds = int(os.environ.get("NCCL_TIMEOUT_SECOND", 7200))
            dist.init_process_group(backend="nccl", timeout=datetime.timedelta(seconds=timeout_seconds))
        if not self.configs.deterministic_seed:
            # use rank-specific seed
            hash_string = f"({self.configs.seed},{DIST_WRAPPER.rank},init_seed)"
            rank_seed = int(hashlib.sha256(hash_string.encode("utf8")).hexdigest(), 16)
            rank_seed = rank_seed % (2**32)
        else:
            rank_seed = self.configs.seed
        self.rank_seed = rank_seed  # _reseeded_batches reseeds with it before every target
        seed_everything(
            seed=rank_seed,
            deterministic=self.configs.deterministic,
        )  # diff ddp process got diff seeds

        logging.info("Finished init ENV.")

    def init_loss(self):
        self.loss = NucleoLoss(self.configs)
        self.symmetric_permutation = SymmetricPermutation(self.configs, error_dir=self.error_dir)
        self.lddt_metrics = LDDTMetrics(self.configs)
        self.rmsd_metrics = RMSDMetrics(self.configs)
        self.tmscore_casp_metrics = TMScoreCASPMetrics(self.configs)
        self.clash_metrics = ClashMetrics(self.configs)

    def init_model(self):
        self.raw_model = Nucleo(self.configs).to(self.device)
        # Optional permanent cast of the trunk weights to bf16 (env NUCLEO_MODEL_DTYPE=bf16): halves weight memory
        # (about 5 GiB saved). Off by default because it interacts with confidence_head's autocast(enabled=False)
        # block. Restricted to the trunk (pairformer, msa, template) so confidence and diffusion keep their precision.
        import os as _os

        _model_dtype = _os.environ.get("NUCLEO_MODEL_DTYPE", "").lower()
        if _model_dtype in ("bf16", "bfloat16"):
            self.print("[model-dtype] Casting trunk modules to bf16")
            self.raw_model.pairformer_stack.to(torch.bfloat16)
            self.raw_model.msa_module.to(torch.bfloat16)
            self.raw_model.template_embedder.to(torch.bfloat16)


        self.use_ddp = False
        if DIST_WRAPPER.world_size > 1:
            self.print("Using DDP")
            self.use_ddp = True
            # Fix DDP/checkpoint https://discuss.pytorch.org/t/ddp-and-gradient-checkpointing/132244
            self.model = DDP(
                self.raw_model,
                find_unused_parameters=self.configs.find_unused_parameters,
                device_ids=[DIST_WRAPPER.local_rank],
                output_device=DIST_WRAPPER.local_rank,
                static_graph=False,
            )
        else:
            self.model = self.raw_model

        def count_parameters(model):
            total_params = sum(p.numel() for p in model.parameters())
            return total_params / 1000.0 / 1000.0

        self.print(f"Model Parameters: {count_parameters(self.model)}")
        # An EMA copy only when EMA weights are loaded (load_ema_checkpoint_path, or a sweep's _ema_ files): otherwise
        # its shadow would hold the initial weights and cost a second copy of the model.
        if self.configs.get("ema_decay", -1) > 0 and (
            self.configs.load_ema_checkpoint_path or self.configs.eval_checkpoint_dir
        ):
            assert self.configs.ema_decay < 1
            self.ema_wrapper = EMAWrapper(
                self.model,
                self.configs.ema_decay,
                self.configs.ema_mutable_param_keywords,
            )
            self.ema_wrapper.register()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def init_data(self):
        from nucleo.utils.distributed import DIST_WRAPPER
        from torch.utils.data import DataLoader, DistributedSampler, Subset
        from nucleo.utils.torch_utils import collate_fn_first

        self.test_dls = {}
        max_eval_samples = getattr(self.configs, "max_eval_samples", -1)

        def _maybe_limit_dataset(dataset):
            """The first max_eval_samples items of the dataset (all of it when max_eval_samples <= 0)."""
            ds_name = getattr(dataset, "name", None) or "dataset"
            if max_eval_samples > 0 and len(dataset) > max_eval_samples:
                self.print(f"Limiting {ds_name} to first {max_eval_samples}")
                return Subset(dataset, list(range(max_eval_samples)))
            return dataset

        def _make_test_dataloader(wrapped_dataset, sampler):
            return DataLoader(
                wrapped_dataset,
                batch_size=1,
                shuffle=False,
                num_workers=self.configs.data.num_dl_workers,
                sampler=sampler,
                collate_fn=collate_fn_first,
            )

        # The eval cells (configs_data.py eval_internal, eval_external; one cell each) through the training
        # loader's builder.
        from nucleo.data.dataloader_rna import _build_complex_dataset

        for _name in self.configs.data.test_sets:
            if _name not in ("eval_internal", "eval_external"):
                continue
            _wrapped = _maybe_limit_dataset(
                _build_complex_dataset(self.configs, _name, mol_types={"rna", "dna"}, mode="test")
            )
            _sampler = DistributedSampler(
                dataset=_wrapped,
                num_replicas=DIST_WRAPPER.world_size,
                rank=DIST_WRAPPER.rank,
                shuffle=False,
                seed=self.configs.seed,
            )
            self.test_dls[_name] = _make_test_dataloader(_wrapped, _sampler)

        # a misspelled name, or a config cell with no builder branch here, would otherwise be skipped without a word
        unbuilt = [
            n for n in self.configs.data.test_sets if not any(k == n or k.startswith(f"{n}_") for k in self.test_dls)
        ]
        if unbuilt:
            logging.warning(
                f"test sets with no dataloader in inference_rna.py (misspelled, or no builder): {unbuilt}; "
                f"built: {sorted(self.test_dls)}"
            )
        assert len(self.test_dls) > 0, "No test datasets found!"

    def try_load_checkpoint(self):
        def _load_checkpoint(
            checkpoint_path: str,
            load_params_only: bool,
            skip_load_step: bool = False,
        ):
            if not os.path.exists(checkpoint_path):
                raise Exception(f"Given checkpoint path not exist [{checkpoint_path}]")
            self.print(f"Loading from {checkpoint_path}, strict: {self.configs.load_strict}")
            checkpoint = torch.load(checkpoint_path, self.device)
            sample_key = [k for k in checkpoint["model"].keys()][0]
            self.print(f"Sampled key: {sample_key}")
            if sample_key.startswith("module.") and not self.use_ddp:
                # DDP checkpoint has module. prefix
                checkpoint["model"] = {k[len("module.") :]: v for k, v in checkpoint["model"].items()}

            # Filter shape-mismatched keys when load_strict=False (e.g. the Protenix
            # base loaded into the RNA template embedder).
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
                    self.print(
                        f"Dropped {len(dropped)} shape-mismatched keys (load_strict=False). First 5: {dropped[:5]}"
                    )
                checkpoint["model"] = filtered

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
            guard_load(
                self.model.state_dict().keys(), missing, unexpected, RUN_ARGS["override_ckpt_config"], self.print
            )
            guard_release_load(checkpoint, missing, unexpected, dropped, RUN_ARGS["override_ckpt_config"], self.print)
            if not load_params_only and not skip_load_step:
                self.print("Loading checkpoint step")
                self.step = checkpoint["step"] + 1

            self.print(f"Finish loading checkpoint, current step: {self.step}")
            if isinstance(checkpoint.get("nucleo_meta"), dict):
                self._write_checkpoint_meta(checkpoint_path, checkpoint["nucleo_meta"])

        # Load EMA model parameters
        if self.configs.load_ema_checkpoint_path:
            if not hasattr(self, "ema_wrapper"):
                raise ValueError("--load_ema_checkpoint_path needs --ema_decay > 0 (e.g. 0.999)")
            _load_checkpoint(
                self.configs.load_ema_checkpoint_path,
                load_params_only=True,
            )
            self.ema_wrapper.register()

        # Load model
        if self.configs.load_checkpoint_path:
            _load_checkpoint(
                self.configs.load_checkpoint_path,
                self.configs.load_params_only,
                skip_load_step=self.configs.skip_load_step,
            )

    def _write_checkpoint_meta(self, checkpoint_path, meta):
        """<run_dir>/checkpoint_meta.json for a release file (evals' collect checks it against the card)."""
        if DIST_WRAPPER.rank != 0 or not getattr(self, "run_dir", None):  # a bare runner (load-report test) has none
            return
        h = hashlib.sha256()
        with open(checkpoint_path, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 20), b""):
                h.update(b)
        out = {
            "path": os.path.abspath(checkpoint_path),
            "sha256": h.hexdigest(),
            "step": meta.get("step"),
            "ema": meta.get("ema"),
        }
        with open(os.path.join(self.run_dir, "checkpoint_meta.json"), "w") as fh:
            json.dump(out, fh, indent=1)

    def _discover_checkpoints(self):
        """Discover model checkpoints in eval_checkpoint_dir, applying step range filters.

        Filters:
            eval_checkpoint_start_step: skip checkpoints before this step (-1 = no filter)
            eval_checkpoint_end_step: skip checkpoints after this step (-1 = no filter)
            eval_checkpoint_step_interval: keep every Nth checkpoint after sorting and
                range filtering (1 = all, 2 = every other, etc.)
            eval_checkpoint_reverse: if True, return order is largest-step-first, so
                the newest checkpoints are evaluated first. Default False (ascending).

        Returns:
            list of (step, ckpt_path, ema_path) tuples, order controlled by
            eval_checkpoint_reverse. ema_path is None if the corresponding EMA
            file doesn't exist.
        """
        ckpt_dir = self.configs.eval_checkpoint_dir
        if not os.path.isdir(ckpt_dir):
            raise FileNotFoundError(f"eval_checkpoint_dir does not exist: {ckpt_dir}")

        ema_decay = self.configs.get("ema_decay", -1)
        start = self.configs.eval_checkpoint_start_step
        end = self.configs.eval_checkpoint_end_step
        interval = self.configs.eval_checkpoint_step_interval

        # Find model checkpoints matching {step}.pt (exclude _ema_ files)
        checkpoints = []
        for fname in os.listdir(ckpt_dir):
            m = re.match(r"^(\d+)\.pt$", fname)
            if not m:
                continue
            step = int(m.group(1))
            # Apply step range filter
            if start >= 0 and step < start:
                continue
            if end >= 0 and step > end:
                continue

            ckpt_path = os.path.join(ckpt_dir, fname)
            # Construct EMA path
            ema_path = None
            if ema_decay > 0:
                ema_fname = f"{step}_ema_{ema_decay}.pt"
                ema_fpath = os.path.join(ckpt_dir, ema_fname)
                if os.path.exists(ema_fpath):
                    ema_path = ema_fpath
                else:
                    self.print(f"Warning: EMA checkpoint not found: {ema_fpath}")

            checkpoints.append((step, ckpt_path, ema_path))

        checkpoints.sort(key=lambda x: x[0])

        # Apply interval: keep every Nth checkpoint from the sorted list
        if interval > 1:
            checkpoints = checkpoints[::interval]

        # Optionally reverse so newest ckpts evaluate first.
        if getattr(self.configs, "eval_checkpoint_reverse", False):
            checkpoints = list(reversed(checkpoints))

        return checkpoints

    def load_checkpoint_pair(self, ckpt_path: str, ema_path: str = None):
        """Load a model + EMA checkpoint pair for evaluation.

        Loads weights only (no optimizer/scheduler). Updates self.step from the checkpoint.
        """

        def _load_weights(checkpoint_path: str):
            """Load model weights from a checkpoint file."""
            if not os.path.exists(checkpoint_path):
                raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
            self.print(f"Loading from {checkpoint_path}, strict: {self.configs.load_strict}")
            checkpoint = torch.load(checkpoint_path, self.device)

            # Handle DDP module. prefix
            sample_key = list(checkpoint["model"].keys())[0]
            if sample_key.startswith("module.") and not self.use_ddp:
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
                    self.print(
                        f"Dropped {len(dropped)} shape-mismatched keys (load_strict=False). First 5: {dropped[:5]}"
                    )
                checkpoint["model"] = filtered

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
            guard_load(
                self.model.state_dict().keys(), missing, unexpected, RUN_ARGS["override_ckpt_config"], self.print
            )
            guard_release_load(checkpoint, missing, unexpected, dropped, RUN_ARGS["override_ckpt_config"], self.print)
            return checkpoint

        # Load EMA first (same order as try_load_checkpoint)
        if ema_path:
            if not hasattr(self, "ema_wrapper"):
                raise ValueError(f"an EMA checkpoint ({ema_path}) needs --ema_decay > 0 (e.g. 0.999)")
            _load_weights(ema_path)
            self.ema_wrapper.register()

        # Load model weights and extract step
        checkpoint = _load_weights(ckpt_path)
        self.step = checkpoint.get("step", 0)
        self.print(f"Loaded checkpoint at step {self.step}")

    def evaluate_checkpoint_sweep(self):
        """Evaluate all checkpoints in eval_checkpoint_dir, reusing model and data."""
        checkpoints = self._discover_checkpoints()
        if not checkpoints:
            self.print("No checkpoints found matching the specified filters.")
            return

        self.print(f"Found {len(checkpoints)} checkpoints to evaluate:")
        for step, ckpt_path, ema_path in checkpoints:
            self.print(f"  step {step}: {ckpt_path}" + (f" + {ema_path}" if ema_path else " (no EMA)"))

        for i, (step, ckpt_path, ema_path) in enumerate(checkpoints):
            self.print(f"{'='*60}")
            self.print(f"Evaluating checkpoint {i+1}/{len(checkpoints)}: step {step}")
            self.print(f"{'='*60}")
            self.load_checkpoint_pair(ckpt_path, ema_path)
            # a step without an EMA file has no EMA weights: never evaluate the shadow (earlier weights) under its label
            self._no_ema_this_step = ema_path is None
            if self._no_ema_this_step and hasattr(self, "ema_wrapper"):
                self.print(f"step {step}: no EMA file, the EMA pass is skipped")
            self.evaluate()

        self.print(f"{'='*60}")
        self.print(f"Checkpoint sweep complete. Evaluated {len(checkpoints)} checkpoints.")
        self.print(f"{'='*60}")

    def print(self, msg: str):
        if DIST_WRAPPER.rank == 0:
            logging.info(msg)

    def _reseeded_batches(self, test_dl):
        """Yield test_dl's batches one target at a time, reseeding with this rank's seed before each and loading each
        target through a fresh one-item DataLoader (its base-seed draw and worker state then repeat), so a target's
        featurization and diffusion noise equal a run of that target alone with the same seed, whatever targets, test
        sets, EMA pass or checkpoint came before it in this process (as predict_rna.reseeded_batches). One
        worker at most: a one-item loader's item always goes to worker 0, so more workers would change nothing."""
        from torch.utils.data import DataLoader, Subset

        for idx in test_dl.sampler:
            seed_everything(seed=self.rank_seed, deterministic=self.configs.deterministic)
            yield from DataLoader(
                Subset(test_dl.dataset, [idx]),
                batch_size=1,
                collate_fn=test_dl.collate_fn,
                num_workers=min(test_dl.num_workers, 1),
            )

    def _adaptive_memory_downgrade(self, batch: dict) -> tuple[int, int, dict]:
        """For large targets, enable AMP on expensive sub-modules (skip_amp False) and
        serialize the diffusion sample axis to avoid OOM on pair-rep / atom-level activations.

        Mutates ``self.configs.skip_amp.*`` and
        ``self.configs.infer_setting.sample_diffusion_chunk_size`` in place. The
        Nucleo module holds the same config reference, so these flips take
        effect on the next forward pass. Returns (N_token, N_atom, previous_values)
        so the caller can restore defaults after the sample finishes.

        Thresholds follow Protenix's ``update_inference_configs`` (AMP tiers at
        2560 / 3840 tokens), extended with atom-count thresholds for atom-heavy
        targets (e.g. ~62k atoms in ~2915 tokens).
        """
        ifd = batch.get("input_feature_dict", {})
        try:
            N_token = int(ifd["token_index"].shape[0]) if "token_index" in ifd else 0
        except Exception:
            N_token = 0
        try:
            N_atom = int(ifd["ref_pos"].shape[0]) if "ref_pos" in ifd else 0
        except Exception:
            N_atom = 0

        prev = {
            "skip_amp.confidence_head": bool(self.configs.skip_amp.confidence_head),
            "skip_amp.sample_diffusion": bool(self.configs.skip_amp.sample_diffusion),
            "infer_setting.sample_diffusion_chunk_size": self.configs.infer_setting.sample_diffusion_chunk_size,
        }

        # Token-count AMP tiers (as Protenix's update_inference_configs).
        if N_token > 3840:
            self.configs.skip_amp.confidence_head = False
            self.configs.skip_amp.sample_diffusion = False
        elif N_token > 2560:
            self.configs.skip_amp.confidence_head = False
            self.configs.skip_amp.sample_diffusion = True
        else:
            self.configs.skip_amp.confidence_head = True
            self.configs.skip_amp.sample_diffusion = True

        # Atom-count safeguard for atom-heavy targets.
        if N_atom > 40000:
            self.configs.skip_amp.confidence_head = False
            self.configs.skip_amp.sample_diffusion = False

        # Serialize the diffusion sample axis for large targets so peak
        # atom-level activation memory scales with 1 sample, not N_sample.
        # (Default chunk size == N_sample == no chunking.)
        if N_token > 2560 or N_atom > 20000:
            self.configs.infer_setting.sample_diffusion_chunk_size = 1

        # Auto-route trunk memory knobs for very large N_token. These env
        # vars are consumed by nucleo/model/triangular/triangular.py and
        # nucleo/model/utils.py (checkpoint_blocks). Setting them here
        # keeps all large-target policy centralized in one place.
        import os as _os

        if N_token > 4096:
            # Force torch triangular fallback (cuEq's fused GEMM wants
            # 2× pair-rep = 34 GiB at N=8540, exceeds 80 GiB budget).
            _os.environ["NUCLEO_FORCE_TORCH_TRIMUL_N"] = "4096"
            # Between-block cache reclaim helps with allocator
            # fragmentation across the 48-block pairformer trunk.
            _os.environ["NUCLEO_EMPTY_CACHE_BETWEEN_BLOCKS"] = "1"
            # Per-block progress logging so large-N forwards (hours on A100
            # with the torch fallback) report progress; every 4 blocks unless set.
            _os.environ.setdefault("NUCLEO_BLOCK_LOG_EVERY", "4")
        else:
            # For smaller samples, leave defaults (cuEq, no cache churn,
            # no per-block chatter).
            _os.environ["NUCLEO_FORCE_TORCH_TRIMUL_N"] = "999999"
            _os.environ["NUCLEO_EMPTY_CACHE_BETWEEN_BLOCKS"] = "0"
            _os.environ["NUCLEO_BLOCK_LOG_EVERY"] = "0"

        if (
            prev["skip_amp.confidence_head"] != self.configs.skip_amp.confidence_head
            or prev["skip_amp.sample_diffusion"] != self.configs.skip_amp.sample_diffusion
            or prev["infer_setting.sample_diffusion_chunk_size"]
            != self.configs.infer_setting.sample_diffusion_chunk_size
        ):
            self.print(
                f"[memory-downgrade] N_token={N_token} N_atom={N_atom} -> "
                f"skip_amp.confidence_head={self.configs.skip_amp.confidence_head}, "
                f"skip_amp.sample_diffusion={self.configs.skip_amp.sample_diffusion}, "
                f"sample_diffusion_chunk_size={self.configs.infer_setting.sample_diffusion_chunk_size}"
            )

        return N_token, N_atom, prev

    def _restore_memory_downgrade(self, prev: dict) -> None:
        """Restore skip_amp / chunk-size flags mutated by _adaptive_memory_downgrade."""
        if prev is None:
            return
        self.configs.skip_amp.confidence_head = prev["skip_amp.confidence_head"]
        self.configs.skip_amp.sample_diffusion = prev["skip_amp.sample_diffusion"]
        self.configs.infer_setting.sample_diffusion_chunk_size = prev["infer_setting.sample_diffusion_chunk_size"]

    def model_forward(self, batch: dict, mode: str = "eval", test_name: str = "rna_test_v311") -> tuple[dict, dict]:
        assert mode == "eval"

        # No symmetric permutation here: it would reorder the predicted chains (and symmetric atoms) onto the deposit
        # before the structures and confidence files are saved, so deposit-derived chain labels would reach the files.
        # The loss / metrics permute later (permute_onto_label), after the files are written.
        batch["pred_dict"], batch["label_dict"], log_dict = self.model(
            input_feature_dict=batch["input_feature_dict"],
            label_dict=batch["label_dict"],
            label_full_dict=batch["label_full_dict"],
            mode=mode,
            current_step=self.step if mode == "train" else None,
            symmetric_permutation=None,
        )
        return batch, log_dict

    def permute_onto_label(self, batch: dict) -> None:
        """Permute batch["pred_dict"]'s coordinates and confidence heads onto the label in place, as Protenix's eval
        forward did before the files were written (permute_inference_pred_dict); for the in-run loss and metrics only."""
        label_dict = batch["label_dict"]
        batch["pred_dict"], _ = self.symmetric_permutation.permute_inference_pred_dict(
            input_feature_dict=batch["input_feature_dict"],
            pred_dict=batch["pred_dict"],
            label_dict=label_dict,
        )

    def get_loss(self, batch: dict, mode: str = "train") -> tuple[torch.Tensor, dict, dict]:
        assert mode in ["train", "eval"]

        loss, loss_dict = autocasting_disable_decorator(self.configs.skip_amp.loss)(self.loss)(
            feat_dict=batch["input_feature_dict"],
            pred_dict=batch["pred_dict"],
            label_dict=batch["label_dict"],
            mode=mode,
        )
        return loss, loss_dict, batch

    @torch.no_grad()
    def extract_and_save_per_sample_confidence(
        self, batch: dict, test_name: str, output_sample_name: str, sample_name: str, ema_suffix: str, pseudo_seed: int
    ):
        """
        Extract per-sample confidence scores and save them to JSON files (used when metrics are not computed).

        Args:
            batch: Batch dictionary with predictions
            test_name: Name of the test dataset
            output_sample_name: Output sample name with step/test info
            sample_name: Original sample name
            ema_suffix: EMA suffix for naming
            pseudo_seed: Seed value (typically step number)
        """
        try:
            import json

            # Get number of samples from summary_confidence
            N_samples = len(batch["pred_dict"]["summary_confidence"])
            metrics_dir = f"{self.prediction_dir}/{test_name}/{output_sample_name}/seed_{pseudo_seed}/predictions"
            os.makedirs(metrics_dir, exist_ok=True)

            # Extract and save confidence scores for each sample
            for sample_idx in range(N_samples):
                sample_metrics = {}

                # Add confidence scores if available
                summary_conf = batch["pred_dict"]["summary_confidence"][sample_idx]
                for key, value in summary_conf.items():
                    # Handle both scalar tensors and tensor arrays (per-chain metrics)
                    if isinstance(value, torch.Tensor):
                        if value.numel() == 1:
                            # Scalar tensor
                            sample_metrics[key] = float(value.item())
                        else:
                            # Tensor array (e.g., per-chain metrics)
                            sample_metrics[key] = value.cpu().numpy().tolist()
                    else:
                        # Already a Python value
                        sample_metrics[key] = float(value)

                # Add sample index and metadata
                sample_metrics["sample_index"] = sample_idx
                sample_metrics["sample_name"] = sample_name
                sample_metrics["test_name"] = test_name
                sample_metrics["ema_suffix"] = ema_suffix
                sample_metrics["step"] = self.step
                sample_metrics["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")

                # Save to JSON file
                metrics_file = (
                    f"{metrics_dir}/{output_sample_name}_seed_{pseudo_seed}_summary_confidence_sample_{sample_idx}.json"
                )
                with open(metrics_file, "w") as f:
                    json.dump(sample_metrics, f, indent=2)

        except Exception as e:
            self.print(f"Error extracting and saving per-sample metrics: {e}")
            self.print(traceback.format_exc())

    @torch.no_grad()
    def extract_and_save_per_sample_metrics(
        self,
        metrics_dict: dict,
        batch: dict,
        test_name: str,
        output_sample_name: str,
        sample_name: str,
        ema_suffix: str,
        pseudo_seed: int,
    ):
        """
        Extract per-sample metrics from metrics_dict and save them to JSON files.

        Args:
            metrics_dict: Dictionary with per-sample metric tensors from get_metrics()
            batch: Batch dictionary with predictions
            test_name: Name of the test dataset
            output_sample_name: Output sample name with step/test info
            sample_name: Original sample name
            ema_suffix: EMA suffix for naming
            pseudo_seed: Seed value (typically step number)
        """
        try:
            import json

            # Get number of samples from LDDT (all metrics should have same N_sample)
            N_samples = metrics_dict["lddt"]["complex"].shape[0]
            metrics_dir = f"{self.prediction_dir}/{test_name}/{output_sample_name}/seed_{pseudo_seed}/predictions"

            # Extract and save metrics for each sample
            for sample_idx in range(N_samples):
                sample_metrics = {}

                # Extract lDDT / RMSD / TM-score for every available bucket
                # (complex, rna, dna, protein, ligand, ...). Top-level keys keep
                # their original names; per-bucket values are also stored under
                # lddt_<bucket> / rmsd_<bucket> / tmscore_<bucket>, so RNA-only and
                # complex evals compare without a re-run with --data.global_allowed_mol_types.
                def _val(t):
                    return float(t.item()) if torch.is_tensor(t) else float(t)

                sample_metrics["lddt"] = _val(metrics_dict["lddt"]["complex"][sample_idx])
                for bucket, tensor in metrics_dict["lddt"].items():
                    sample_metrics[f"lddt_{bucket}"] = _val(tensor[sample_idx])

                sample_metrics["rmsd"] = _val(metrics_dict["rmsd"]["complex"][sample_idx])
                for bucket, tensor in metrics_dict["rmsd"].items():
                    sample_metrics[f"rmsd_{bucket}"] = _val(tensor[sample_idx])

                # key kept for the file layout; the TM-score is tmscore_casp
                sample_metrics["tmscore"] = None
                if metrics_dict.get("tmscore_casp"):
                    v = _val(metrics_dict["tmscore_casp"]["rna"][sample_idx])
                    sample_metrics["tmscore_casp"] = None if v != v else v
                    sample_metrics["tmscore_casp_reference"] = metrics_dict["tmscore_casp"]["reference"]

                # Add confidence scores if available
                if (
                    "summary_confidence" in batch["pred_dict"]
                    and len(batch["pred_dict"]["summary_confidence"]) > sample_idx
                ):
                    summary_conf = batch["pred_dict"]["summary_confidence"][sample_idx]
                    # simply save all available confidence metrics
                    for key, value in summary_conf.items():
                        # Handle both scalar tensors and tensor arrays (per-chain metrics)
                        if isinstance(value, torch.Tensor):
                            if value.numel() == 1:
                                # Scalar tensor
                                sample_metrics[key] = float(value.item())
                            else:
                                # Tensor array (e.g., per-chain metrics)
                                sample_metrics[key] = value.cpu().numpy().tolist()
                        else:
                            # Already a Python value
                            sample_metrics[key] = float(value)

                # Add clash stats for this sample (graded counts + top-K worst)
                if "clash" in metrics_dict and metrics_dict["clash"]:
                    for key, value in metrics_dict["clash"].items():
                        if key == "_per_sample_worst":
                            sample_metrics["clash_top_k_worst"] = value[sample_idx]
                        elif torch.is_tensor(value):
                            v = value[sample_idx]
                            sample_metrics[f"clash_{key}"] = float(v.item()) if v.numel() == 1 else v.tolist()

                # Add sample index and metadata
                sample_metrics["sample_index"] = sample_idx
                sample_metrics["sample_name"] = sample_name
                sample_metrics["test_name"] = test_name
                sample_metrics["ema_suffix"] = ema_suffix
                sample_metrics["step"] = self.step
                sample_metrics["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")

                # Save to JSON file
                metrics_file = (
                    f"{metrics_dir}/{output_sample_name}_seed_{pseudo_seed}_summary_confidence_sample_{sample_idx}.json"
                )
                with open(metrics_file, "w") as f:
                    json.dump(sample_metrics, f, indent=2)

        except Exception as e:
            self.print(f"Error extracting and saving per-sample metrics: {e}")
            self.print(traceback.format_exc())

    @torch.no_grad()
    def get_metrics(
        self,
        batch: dict,
        gt_pdb_path: Optional[str] = None,
        pred_pdb_paths: Optional[List[str]] = None,
        test_name: str = "",
        sample_name: str = "",
    ) -> dict:
        # RMSDMetric / LDDTMetric internals assume FP32 precision (Kabsch
        # SVD, pairwise distance computations). When the outer autocast
        # context is bf16 (see _evaluate + per-sample override), we must
        # disable it here so metric math stays FP32-accurate.
        with torch.autocast(device_type="cuda", enabled=False):
            lddt_dict = self.lddt_metrics.compute_lddt(
                batch["pred_dict"], batch["label_dict"], batch.get("input_feature_dict")
            )

            rmsd_dict = self.rmsd_metrics.compute_rmsd(
                batch["pred_dict"], batch["label_dict"], batch.get("input_feature_dict")
            )

        metrics_dict = {"lddt": lddt_dict, "rmsd": rmsd_dict}

        # All remaining metric calls also run outside autocast for FP32 accuracy.
        with torch.autocast(device_type="cuda", enabled=False):
            # TM-score from the saved structures: tmscore_casp = the benchmark's TM (benchmark/scoring score_tm)
            if gt_pdb_path is not None and pred_pdb_paths is not None:
                if self.configs.metrics.get("tmscore_casp", True):
                    metrics_dict["tmscore_casp"] = self.tmscore_casp_metrics.compute_tmscore(
                        gt_pdb_path,
                        pred_pdb_paths,
                        batch["pred_dict"]["coordinate"].device,
                        test_name=test_name,
                        sample_name=sample_name,
                    )

            # Graded clash metrics (intra vs inter).
            if getattr(self.configs.metrics.clash, "compute_clash_metrics", False):
                try:
                    metrics_dict["clash"] = self.clash_metrics.compute_clash(
                        batch["pred_dict"], batch["input_feature_dict"]
                    )
                except Exception as e:
                    self.print(f"Warning: clash metric computation failed: {e}")
                    metrics_dict["clash"] = {}

        return metrics_dict

    @torch.no_grad()
    def aggregate_metrics(self, metrics_dict: dict, batch: dict) -> dict:
        lddt_metrics, _ = self.lddt_metrics.aggregate_lddt(
            metrics_dict["lddt"], batch["pred_dict"]["summary_confidence"]
        )

        rmsd_metrics, _ = self.rmsd_metrics.aggregate_rmsd(
            metrics_dict["rmsd"], batch["pred_dict"]["summary_confidence"]
        )

        tmscore_casp_metrics = {}
        if metrics_dict.get("tmscore_casp"):
            tmscore_casp_metrics, _ = self.tmscore_casp_metrics.aggregate_tmscore(
                metrics_dict["tmscore_casp"], batch["pred_dict"]["summary_confidence"]
            )

        # Clash metrics (small wandb keyset, no per-chain)
        clash_metrics = {}
        if "clash" in metrics_dict and metrics_dict["clash"]:
            try:
                clash_metrics, _ = self.clash_metrics.aggregate_clash(
                    metrics_dict["clash"], batch["pred_dict"]["summary_confidence"]
                )
            except Exception as e:
                self.print(f"Warning: clash metric aggregation failed: {e}")

        # Combine all metrics
        simple_metrics = {}
        simple_metrics.update(lddt_metrics)
        simple_metrics.update(rmsd_metrics)
        simple_metrics.update(tmscore_casp_metrics)
        simple_metrics.update(clash_metrics)

        return simple_metrics

    @torch.no_grad()
    def evaluate(self, mode: str = "eval"):
        if self.configs.eval_ema_only and not hasattr(self, "ema_wrapper"):
            raise ValueError("--eval_ema_only true needs an EMA model: set --ema_decay > 0 and an EMA checkpoint")
        if not self.configs.eval_ema_only:
            self.print("Evaluating non-EMA model")
            self._evaluate()
        if hasattr(self, "ema_wrapper") and not getattr(self, "_no_ema_this_step", False):
            self.print("Evaluating EMA model")
            self.ema_wrapper.apply_shadow()
            self._evaluate(ema_suffix=f"ema{self.ema_wrapper.decay}_", mode=mode)
            self.ema_wrapper.restore()

    @torch.no_grad()
    def _evaluate(self, ema_suffix: str = "", mode: str = "eval"):
        # Init Metric Aggregator
        simple_metric_wrapper = SimpleMetricAggregator(["avg"])
        # Eval precision is FP32. The per-sample bf16 override below fires only for large targets (N_token > 2560 or
        # N_atom > 20000) that do not fit in FP32, so every small or medium target keeps FP32 numerics; do not default
        # to configs.dtype here. get_metrics() runs the metrics outside autocast.
        # NUCLEO_BF16_EVAL=1 runs the outer autocast in bf16 (pair with NUCLEO_MODEL_DTYPE=bf16, the trunk weight
        # cast); the confidence head's autocast(enabled=False) blocks keep its math in FP32.
        _bf16_eval = os.environ.get("NUCLEO_BF16_EVAL", "0") == "1"
        eval_precision = torch.bfloat16 if _bf16_eval else torch.float32
        enable_amp = (
            torch.autocast(device_type="cuda", dtype=eval_precision) if torch.cuda.is_available() else nullcontext()
        )
        if _bf16_eval:
            self.print("[speedup] NUCLEO_BF16_EVAL=1: eval autocast dtype set to bfloat16")
        # bf16 override for large targets (memory-driven): computed per sample
        # below. Controlled by same thresholds as _adaptive_memory_downgrade.
        _BF16_OVERRIDE_N_TOKEN = 2560
        _BF16_OVERRIDE_N_ATOM = 20000
        self.model.eval()
        # A whole-model `self.model.to(torch.bfloat16)` would cause dtype mismatches inside the confidence head
        # (layer_norm returns FP32 on FP32 input whatever the weight dtype); nucleo.py casts z_init instead.
        if getattr(self.configs, "inference_dropout", False):
            # Re-enable dropout in the pairformer stack (and only there) for sample diversity at inference, as
            # predict_rna.py does. Refused unless opted in.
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

        for test_name, test_dl in self.test_dls.items():
            self.print(f"Testing on {test_name}:")
            # Optional per-subset metric logging: {sample_name -> category}.
            # Empty {} for test sets that don't declare base_info.category_map.
            cat_map = load_category_map_for_test(self.configs.data, test_name)
            eval_data_for_wandb = []  # for wandb table logging

            for index, batch_data in enumerate(tqdm(self._reseeded_batches(test_dl), total=len(test_dl))):
                # Handle conditional dataset return format
                # When structure saving is enabled, test datasets return tuples
                # When structure saving is disabled, test datasets return dicts (like training)
                if isinstance(batch_data, tuple) and len(batch_data) == 3:
                    # Inference mode: tuple format for structure saving
                    batch, atom_array, entity_poly_type = batch_data
                    has_structure_data = True
                    sample_name = batch.get("sample_name", f"sample_{index}")
                elif isinstance(batch_data, dict) and "cropped_atom_array" in batch_data:
                    # Inference mode with dict format containing cropped_atom_array
                    # (BaseSingleDataset with return_atom_token_array=True, or via adapter)
                    batch = batch_data
                    atom_array = batch_data["cropped_atom_array"]
                    entity_poly_type = batch_data.get("entity_poly_type", {})
                    has_structure_data = True
                    # basic info may be nested (raw BaseSingleDataset) or flattened (adapter)
                    if "basic" in batch:
                        sample_name = batch["basic"]["pdb_id"]
                    else:
                        sample_name = batch.get("pdb_id", f"sample_{index}")
                    batch["sample_name"] = sample_name
                else:
                    # Normal mode: dict format for training compatibility
                    batch = batch_data
                    atom_array = None
                    entity_poly_type = {}
                    has_structure_data = False
                    sample_name = batch.get("sample_name", f"sample_{index}")

                batch = to_device(batch, self.device)
                # data.split_identical_entities (per checkpoint): one entity per polymer chain,
                # identical copies included, as the deployed path; entity_mol_id stays grouped for the in-run chain
                # permutation. Off: the pkls' one entity per identical set.
                if split_identical_entities_enabled(self.configs) and isinstance(batch.get("input_feature_dict"), dict):
                    one_entity_per_polymer_chain(batch["input_feature_dict"])

                # DistributedSampler (shuffle False) pads the set with copies of its first samples so every rank gets the
                # same count; this rank's global positions are rank, rank + W, ... and positions >= len(dataset) are those
                # copies. Skip them by position (a name check misses copies when a set is smaller than the world size).
                if DIST_WRAPPER.world_size > 1 and DIST_WRAPPER.rank + index * DIST_WRAPPER.world_size >= len(
                    test_dl.dataset
                ):
                    del batch
                    break

                simple_metrics = {}

                # Adaptive memory policy: for large targets (high N_token /
                # high N_atom), enable AMP on confidence_head + sample_diffusion
                # and serialize the diffusion sample axis. Mutates self.configs
                # in place (Nucleo holds the same reference).
                _mem_prev = None
                try:
                    _, _, _mem_prev = self._adaptive_memory_downgrade(batch)
                except Exception as _e:
                    self.print(f"[memory-downgrade] skipped due to: {_e}")

                # Per-sample autocast: bf16 for large targets (memory), fp32 otherwise.
                try:
                    _ifd_tmp = batch.get("input_feature_dict", {}) if isinstance(batch, dict) else {}
                    _n_tok = int(_ifd_tmp["token_index"].shape[0]) if "token_index" in _ifd_tmp else 0
                    _n_atm = int(_ifd_tmp["ref_pos"].shape[0]) if "ref_pos" in _ifd_tmp else 0
                except Exception:
                    _n_tok, _n_atm = 0, 0
                if torch.cuda.is_available() and (_n_tok > _BF16_OVERRIDE_N_TOKEN or _n_atm > _BF16_OVERRIDE_N_ATOM):
                    _enable_amp_sample = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                    self.print(f"[memory-downgrade] bf16 autocast for N_token={_n_tok} N_atom={_n_atm}")
                else:
                    _enable_amp_sample = enable_amp

                # Wrap inference in try-except to handle OOM errors. The cleanup runs AFTER the except block
                # (_oom_skip): inside it, the live exception still references the failed forward pass's
                # frames, so their activations cannot be freed and the next sample would die on to_device.
                _oom_skip = False
                try:
                    with _enable_amp_sample:
                        # Model forward
                        batch, _ = self.model_forward(batch, mode=mode, test_name=test_name)

                        # Initialize TM-score file paths
                        gt_pdb_path = None
                        pred_pdb_paths = None

                        # Save predicted structures to PDB files if enabled
                        if getattr(self.configs, "save_eval_structures", True) and has_structure_data:
                            # Save ground truth structure once (only for first time).
                            # Tuples passed inline: a named local would keep this sample's GPU batch alive through the next one.
                            self.save_groundtruth_structure_once((batch, atom_array, entity_poly_type), test_name)

                            # Construct file paths
                            output_sample_name = f"step_{self.step}_{test_name}_{ema_suffix}{sample_name}"
                            pseudo_seed = self.step

                            self.save_predicted_structures((batch, atom_array, entity_poly_type), test_name, ema_suffix)

                            # Construct structure file paths for metrics computation.
                            _ext = self.structure_format
                            pred_pdb_base = (
                                f"{self.prediction_dir}/{test_name}/{output_sample_name}/seed_{pseudo_seed}/predictions"
                            )
                            pred_pdb_paths = [
                                f"{pred_pdb_base}/{output_sample_name}_seed_{pseudo_seed}_sample_{i}.{_ext}"
                                for i in range(self.configs.sample_diffusion["N_sample"])
                            ]
                            gt_pdb_path = f"{self.gt_root(test_name, sample_name)}/{test_name}/{sample_name}/seed_0/predictions/{sample_name}_seed_0_sample_0.{_ext}"

                        else:
                            pred_pdb_paths = None
                            gt_pdb_path = None

                        # Compute loss and metrics, if configured
                        # Wrapped in its own OOM guard so a metrics-stage OOM on a
                        # large target (e.g. 9mme atom-level clash) doesn't kill
                        # the remaining samples in the test set. The forward has
                        # already succeeded and the predicted structure is on disk,
                        # so the metrics can be recomputed offline if desired.
                        _metrics_ok = True
                        if getattr(self.configs, "eval_metrics", False):
                            try:
                                # The structures and their confidence files were written as predicted (model_forward);
                                # the loss and metrics compare to the deposit, so permute the chains / symmetric atoms
                                # onto it now, in place (summary_confidence / full_data keep the saved order).
                                self.permute_onto_label(batch)
                                # Loss forward
                                loss, loss_dict, batch = self.get_loss(batch, mode="eval")

                                # Compute LDDT, RMSD, and TM-score metrics (per-sample tensors)
                                metrics_dict = self.get_metrics(
                                    batch,
                                    gt_pdb_path=gt_pdb_path,
                                    pred_pdb_paths=pred_pdb_paths,
                                    test_name=test_name,
                                    sample_name=sample_name,
                                )
                            except torch.cuda.OutOfMemoryError as _me:
                                _metrics_ok = False
                                self.print(
                                    f"[OOM ERROR][metrics] Skipping metrics for sample "
                                    f"{sample_name} (forward + structure OK): {_me}"
                                )
                                try:
                                    for _k in ("pred_dict", "label_dict", "label_full_dict"):
                                        if isinstance(batch, dict) and _k in batch:
                                            del batch[_k]
                                except Exception:
                                    pass
                                import gc as _gc

                                _gc.collect()
                                torch.cuda.empty_cache()
                                try:
                                    torch.cuda.reset_peak_memory_stats()
                                    torch.cuda.synchronize()
                                except Exception:
                                    pass
                        if _metrics_ok and getattr(self.configs, "eval_metrics", False):
                            # Extract and save per-sample metrics from the computed metrics_dict
                            if getattr(self.configs, "save_eval_structures", True) and has_structure_data:
                                self.extract_and_save_per_sample_metrics(
                                    metrics_dict,
                                    batch,
                                    test_name,
                                    output_sample_name,
                                    sample_name,
                                    ema_suffix,
                                    pseudo_seed,
                                )

                            # Aggregate metrics for logging
                            aggregated_metrics = self.aggregate_metrics(metrics_dict, batch)
                            simple_metrics.update({k: v for k, v in aggregated_metrics.items() if "diff" not in k})
                            simple_metrics.update(loss_dict)

                            # Collect data for wandb table logging (all ranks collect, then gather)
                            if (
                                getattr(self.configs, "save_eval_structures", True)
                                and has_structure_data
                                and self.configs.use_wandb
                            ):
                                # Extract chemical mapping profiles if available
                                pred_chem_mapping_1D = None
                                gt_chem_mapping_1D = None
                                pred_chem_mapping_2D = None
                                gt_chem_mapping_2D = None

                                # Check if 1D chemical mapping is enabled and available
                                if hasattr(self.configs.data, "chemical_mapping") and getattr(
                                    self.configs.data.chemical_mapping, "enable_1D", False
                                ):
                                    # Extract predicted 1D chemical mapping
                                    if (
                                        "pred_dict" in batch
                                        and "profile_1D" in batch["pred_dict"]
                                        and batch["pred_dict"]["profile_1D"] is not None
                                    ):
                                        pred_chem_mapping_1D = batch["pred_dict"]["profile_1D"]
                                        # Average across N_sample diffusion samples so the
                                        # heatmap + reported MAE reflect an ensemble-style
                                        # prediction rather than an arbitrarily-chosen
                                        # sample.
                                        if pred_chem_mapping_1D.dim() > 2:
                                            pred_chem_mapping_1D = pred_chem_mapping_1D.mean(dim=0)

                                    # Extract ground truth 1D chemical mapping
                                    if "label_dict" in batch and "profile_1D" in batch["label_dict"]:
                                        gt_chem_mapping_1D = batch["label_dict"]["profile_1D"]

                                # Check if 2D chemical mapping is enabled and available
                                if hasattr(self.configs.data, "chemical_mapping") and getattr(
                                    self.configs.data.chemical_mapping, "enable_2D", False
                                ):
                                    # Extract predicted 2D chemical mapping
                                    if (
                                        "pred_dict" in batch
                                        and "profile_2D" in batch["pred_dict"]
                                        and batch["pred_dict"]["profile_2D"] is not None
                                    ):
                                        pred_chem_mapping_2D = batch["pred_dict"]["profile_2D"]
                                        # Average across N_sample diffusion samples so the
                                        # heatmap + reported MAE reflect an ensemble-style
                                        # prediction rather than an arbitrarily-chosen
                                        # sample.
                                        if pred_chem_mapping_2D.dim() > 3:
                                            pred_chem_mapping_2D = pred_chem_mapping_2D.mean(dim=0)

                                    # Extract ground truth 2D chemical mapping
                                    if "label_dict" in batch and "profile_2D" in batch["label_dict"]:
                                        gt_chem_mapping_2D = batch["label_dict"]["profile_2D"]

                                # Extract N_templates and N_MSAs from input_feature_dict
                                n_templates = 0
                                n_msas = 0
                                if "input_feature_dict" in batch:
                                    if "n_templates" in batch["input_feature_dict"]:
                                        n_templates = (
                                            batch["input_feature_dict"]["n_templates"].item()
                                            if torch.is_tensor(batch["input_feature_dict"]["n_templates"])
                                            else batch["input_feature_dict"]["n_templates"]
                                        )
                                    if "msa" in batch["input_feature_dict"]:
                                        n_msas = batch["input_feature_dict"]["msa"].shape[-2]

                                # Convert all metrics to plain Python types to avoid serialization issues
                                plain_metrics = {}
                                for k, v in simple_metrics.items():
                                    if k in [
                                        "lddt/complex/mean",
                                        "rmsd/complex/mean",
                                        "tmscore_casp/rna/mean",
                                    ]:
                                        if isinstance(v, torch.Tensor):
                                            plain_metrics[k] = float(v.item())
                                        elif isinstance(v, (np.ndarray, np.generic)):
                                            plain_metrics[k] = float(v)
                                        else:
                                            plain_metrics[k] = float(v)

                                sample_eval_data = {
                                    "sample_name": sample_name,
                                    "test_name": test_name,
                                    "ema_suffix": ema_suffix,
                                    "step": self.step,
                                    "index": index,
                                    "metrics": plain_metrics,
                                    "has_structure_data": has_structure_data,
                                    "pred_1D": pred_chem_mapping_1D.float().cpu().numpy()
                                    if isinstance(pred_chem_mapping_1D, torch.Tensor)
                                    else pred_chem_mapping_1D,
                                    "gt_1D": gt_chem_mapping_1D.float().cpu().numpy()
                                    if isinstance(gt_chem_mapping_1D, torch.Tensor)
                                    else gt_chem_mapping_1D,
                                    "pred_2D": pred_chem_mapping_2D.float().cpu().numpy()
                                    if isinstance(pred_chem_mapping_2D, torch.Tensor)
                                    else pred_chem_mapping_2D,
                                    "gt_2D": gt_chem_mapping_2D.float().cpu().numpy()
                                    if isinstance(gt_chem_mapping_2D, torch.Tensor)
                                    else gt_chem_mapping_2D,
                                    "n_templates": n_templates,
                                    "n_msas": n_msas,
                                }
                                eval_data_for_wandb.append(sample_eval_data)

                        else:
                            # If not computing metrics, still extract and save per-sample confidence.
                            # A metrics OOM above deleted pred_dict; the dumper already wrote this sample's confidence.
                            if "pred_dict" in batch:
                                output_sample_name = f"step_{self.step}_{test_name}_{ema_suffix}{sample_name}"
                                pseudo_seed = self.step
                                self.extract_and_save_per_sample_confidence(
                                    batch, test_name, output_sample_name, sample_name, ema_suffix, pseudo_seed
                                )

                except torch.OutOfMemoryError as e:
                    # Log batch-shape fingerprint to help diagnose which samples
                    # OOM, and aggressively clean up fragmentation so the NEXT
                    # sample's forward pass doesn't die from leftover state.
                    oom_info = f"[OOM ERROR] Skipping sample {sample_name} (index {index}) due to out of memory error"
                    try:
                        # No locals() here: its snapshot stays on the frame and keeps the batch and the exception
                        # (with the failed forward pass's activations) alive after this block.
                        if isinstance(batch, dict):
                            ifd = batch.get("input_feature_dict", {})
                            N_token = ifd["token_index"].shape[0] if "token_index" in ifd else "?"
                            N_atom = ifd["ref_pos"].shape[0] if "ref_pos" in ifd else "?"
                            N_msa = ifd["msa"].shape[-2] if "msa" in ifd else 0
                            N_templ = int(ifd["n_templates"]) if "n_templates" in ifd else 0
                            oom_info += (
                                f"\n[OOM ERROR]   N_token={N_token}, N_atom={N_atom}, "
                                f"N_msa={N_msa}, N_templates={N_templ}"
                            )
                    except Exception:
                        pass
                    self.print(oom_info)
                    self.print(f"[OOM ERROR] Error details: {str(e)}")
                    import traceback as _tb

                    self.print(f"[OOM ERROR] Traceback:\n{_tb.format_exc()}")

                    _oom_skip = True
                except Exception as e:
                    # Any other per-sample failure skips the sample instead of ending the job; main() lists the
                    # failures and exits non-zero.
                    import traceback as _tb

                    self.print(
                        f"[SAMPLE ERROR] Skipping sample {sample_name} (index {index}) of {test_name}: {e!r}\n"
                        f"{_tb.format_exc()}"
                    )
                    self.failed_samples.append((test_name, ema_suffix, str(sample_name), repr(e)))
                    _oom_skip = True
                finally:
                    # On the success path, restore the skip_amp / chunk-size
                    # settings we flipped for this sample (no-op if nothing
                    # changed).
                    try:
                        self._restore_memory_downgrade(_mem_prev)
                    except Exception:
                        pass

                if _oom_skip:
                    # Outside the except block, so the exception and its frames are gone. Drop the batch and the
                    # metric intermediates, then release the cached blocks before the next sample.
                    # batch_data holds the same dict (to_device moves tensors in place).
                    batch = batch_data = atom_array = metrics_dict = aggregated_metrics = loss = loss_dict = None
                    import gc

                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        self.print(
                            f"[OOM ERROR] after cleanup: {torch.cuda.memory_allocated() / 2**30:.2f} GiB allocated, "
                            f"{torch.cuda.memory_reserved() / 2**30:.2f} GiB reserved"
                        )
                    continue

                if getattr(self.configs, "eval_metrics", False):
                    _subset_ns = f"{test_name}_{cat_map[sample_name]}" if sample_name in cat_map else None
                    for key, value in simple_metrics.items():
                        simple_metric_wrapper.add(f"{ema_suffix}{key}", value, namespace=test_name)
                        # Mirror into the per-subset namespace (own wandb panel group).
                        if _subset_ns is not None:
                            simple_metric_wrapper.add(f"{ema_suffix}{key}", value, namespace=_subset_ns)

                del batch, simple_metrics
                # Locals that can hold this sample's GPU tensors; otherwise they live through the next forward pass.
                batch_data = atom_array = metrics_dict = aggregated_metrics = loss = loss_dict = None
                pred_chem_mapping_1D = pred_chem_mapping_2D = gt_chem_mapping_1D = gt_chem_mapping_2D = None
                if index % 5 == 0:
                    # Release some memory periodically
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            metrics = simple_metric_wrapper.calc()
            # Note: SimpleMetricAggregator with gather_before_calc=True automatically
            # gathers metrics from all ranks, so 'metrics' contains the aggregated results
            self.print(f"Step {self.step}, eval {test_name}: {metrics}")
            if self.configs.use_wandb and DIST_WRAPPER.rank == 0:
                wandb.log(metrics, step=self.step)

            # Log wandb table with structures and metrics
            if self.configs.use_wandb and eval_data_for_wandb:
                # Gather evaluation data from all ranks
                if DIST_WRAPPER.world_size > 1:
                    all_eval_data = DIST_WRAPPER.all_gather_object(eval_data_for_wandb)
                    # Flatten the list of lists from all ranks
                    eval_data_for_wandb = [item for sublist in all_eval_data for item in sublist]

                # Only rank 0 logs the combined data
                if DIST_WRAPPER.rank == 0:
                    self.log_wandb_table(eval_data_for_wandb, test_name)

    def gt_root(self, test_name, sample_name):
        """Root of one target's eval-written ground truth: the shared DATA_ROOT_DIR/groundtruth when it holds the target
        or this user can write that test set's folder, else a per-user root ($NUCLEO_EVAL_GT_ROOT, default
        <run_dir>/groundtruth), so a non-owner's new target gets a reference instead of a NaN score."""
        shared = f"{self.gt_base_dir}/{test_name}"
        if os.path.exists(f"{shared}/{sample_name}") or os.access(
            shared if os.path.isdir(shared) else self.gt_base_dir, os.W_OK
        ):
            return self.gt_base_dir
        return os.environ.get("NUCLEO_EVAL_GT_ROOT") or os.path.join(self.run_dir, "groundtruth")

    @torch.no_grad()
    def save_predicted_structures(self, batch_data: tuple, test_name: str, ema_suffix: str = ""):
        """
        Save predicted 3D structures to PDB files.

        Args:
            batch_data: Tuple containing (data_dict, atom_array, entity_poly_type)
            test_name: Name of the test dataset
            ema_suffix: EMA suffix for naming (if applicable)
        """
        try:
            # Unpack batch data - following InferenceDataset pattern
            data_dict, atom_array, entity_poly_type = batch_data
            if isinstance(entity_poly_type, dict):
                entity_poly_type_dict = entity_poly_type
            else:
                entity_poly_type_dict = {}

            # Extract predictions from batch (assuming they're already in data_dict after model forward)
            pred_dict = data_dict.get("pred_dict")
            if pred_dict is None:
                self.print("Warning: No pred_dict found in data, skipping structure saving")
                return

            sample_name = data_dict.get("sample_name", "unknown_sample")

            if atom_array is None:
                self.print("Warning: atom_array not found in batch, skipping structure saving")
                return

            # Create sample name with step and test information.
            # RFAM-style target_ids embed `/` (e.g. RF00029:..AF074613.1/60570-60649); strip them
            # at construction so every downstream path-building site (dumper, in-band OpenMM,
            # metrics dir) sees the same filesystem-safe name.
            output_sample_name = f"step_{self.step}_{test_name}_{ema_suffix}{sample_name}".replace("/", "_")

            # Create a prediction dict compatible with dumper
            if "coordinate" in pred_dict:
                pred_coords = pred_dict["coordinate"]

                # Handle different coordinate formats
                if pred_coords.dim() == 2:  # [N_atom, 3] - from training mode
                    pred_coords = pred_coords.unsqueeze(0)  # [1, N_atom, 3]
                elif pred_coords.dim() == 3:  # [N_sample, N_atom, 3] - from eval mode
                    pass  # Already in correct format
                else:
                    self.print(f"Warning: Unexpected coordinate tensor shape: {pred_coords.shape}")
                    return

                # Pull per-sample confidence scalars from the model output so
                # downstream consumers can rank samples or evaluate ranker quality.
                # Without them (a model output with no summary_confidence), every sample gets ranking_score 0.
                def _to_python(v):
                    if isinstance(v, torch.Tensor):
                        if v.numel() == 1:
                            return float(v.item())
                        return v.detach().cpu().tolist()
                    return v

                if "summary_confidence" in pred_dict and isinstance(pred_dict["summary_confidence"], list):
                    summary_confidence_list = []
                    for sc in pred_dict["summary_confidence"]:
                        # Keep only scalar/list-friendly fields; drop chain-level dicts of tensors
                        # we don't need per-sample (chain_pair_iptm, etc. blow up the JSON).
                        keep = {}
                        for k in (
                            "plddt",
                            "ptm",
                            "ptm_rna",
                            "iptm",
                            "gpde",
                            "ranking_score",
                            "disorder",
                            "has_clash",
                            "num_recycles",
                            "pb_ranking_score",
                            "has_vdw_pl_clash",
                            "pb_ranking_score_vdw_penalized",
                        ):
                            if k in sc:
                                keep[k] = _to_python(sc[k])
                        summary_confidence_list.append(keep)
                else:
                    summary_confidence_list = [{"ranking_score": 0.0} for _ in range(pred_coords.shape[0])]
                # Create minimal prediction dict for dumper
                dumper_pred_dict = {
                    "coordinate": pred_coords,
                    "summary_confidence": summary_confidence_list,
                }

                # Add confidence data if available in pred_dict
                if "full_data" in pred_dict and isinstance(pred_dict["full_data"], list):
                    dumper_pred_dict["full_data"] = pred_dict["full_data"]
                elif any(k in pred_dict for k in ["atom_plddt", "ptm", "iptm"]):
                    # Create full_data from available confidence metrics
                    full_data = []
                    for i in range(pred_coords.shape[0]):
                        sample_data = {}
                        if "atom_plddt" in pred_dict:
                            sample_data["atom_plddt"] = pred_dict["atom_plddt"]
                        if "ptm" in pred_dict:
                            sample_data["ptm"] = pred_dict["ptm"]
                        if "iptm" in pred_dict:
                            sample_data["iptm"] = pred_dict["iptm"]
                        full_data.append(sample_data)
                    dumper_pred_dict["full_data"] = full_data

                # Use step as seed for consistent naming
                pseudo_seed = self.step

                # Save structure using dumper
                self.dumper.dump(
                    dataset_name=test_name,
                    pdb_id=output_sample_name,
                    seed=pseudo_seed,
                    pred_dict=dumper_pred_dict,
                    atom_array=atom_array,
                    entity_poly_type=entity_poly_type_dict,
                )

                self.print(f"Saved predicted structure: {output_sample_name} with {pred_coords.shape[0]} samples")

            else:
                self.print("Warning: No coordinate predictions found in pred_dict")

        except Exception as e:
            self.print(f"Error saving predicted structure: {e}")
            self.print(traceback.format_exc())

    @torch.no_grad()
    def save_groundtruth_structure_once(self, batch_data: tuple, test_name: str):
        """
        Save ground truth structure to PDB file once for future reference.
        Checks if the structure already exists to avoid re-saving.
        Uses coordinates from label_dict which are already available.

        Args:
            batch_data: Tuple containing (data_dict, atom_array, entity_poly_type)
            test_name: Name of the test dataset
        """
        try:
            # Unpack batch data
            data_dict, atom_array, entity_poly_type = batch_data
            if isinstance(entity_poly_type, dict):
                entity_poly_type_dict = entity_poly_type
            else:
                entity_poly_type_dict = {}

            sample_name = data_dict.get("sample_name", "unknown_sample")

            if atom_array is None:
                self.print("Warning: atom_array not found for ground truth saving")
                return

            # Check if ground truth structure already exists
            gt_sample_name = f"{sample_name}"
            gt_structure_path = f"{self.gt_root(test_name, gt_sample_name)}/{test_name}/{gt_sample_name}/seed_0/predictions/{gt_sample_name}_seed_0_sample_0.{self.structure_format}"

            if os.path.exists(gt_structure_path):
                # Structure already exists, skip saving
                return
            self.gt_dumper.base_dir = self.gt_root(test_name, gt_sample_name)

            # Use ground truth coordinates from label_dict (much more efficient!)
            label_dict = data_dict.get("label_dict")
            if label_dict is None or "coordinate" not in label_dict:
                self.print(f"Warning: No ground truth coordinates found in label_dict for {sample_name}")
                return

            gt_coords = label_dict["coordinate"]
            coord_mask = label_dict.get("coordinate_mask")

            # Filter out atoms with missing coordinates using coordinate_mask
            if coord_mask is not None:
                # coord_mask is typically [N_atom] with 1 for valid atoms, 0 for missing
                valid_atom_mask = coord_mask.bool()
                gt_coords_filtered = gt_coords[valid_atom_mask]

                # Also filter the atom_array to match the filtered coordinates
                if atom_array is not None:
                    # Convert mask to numpy for biotite indexing
                    valid_atom_mask_np = valid_atom_mask.cpu().numpy()
                    atom_array_filtered = atom_array[valid_atom_mask_np]
                else:
                    atom_array_filtered = atom_array

                self.print(f"Filtered {valid_atom_mask.sum().item()}/{len(coord_mask)} atoms with valid coordinates")
            else:
                gt_coords_filtered = gt_coords
                atom_array_filtered = atom_array
                self.print("No coordinate mask found, using all atoms")

            # Ensure correct shape: [1, N_atom, 3] for dumper compatibility
            if gt_coords_filtered.dim() == 2:
                gt_coords_filtered = gt_coords_filtered.unsqueeze(0)

            # Create minimal prediction dict for ground truth
            gt_pred_dict = {
                "coordinate": gt_coords_filtered,
                "summary_confidence": [{"ranking_score": 1.0}],  # Perfect score for ground truth
            }

            # Save ground truth structure using dumper
            self.gt_dumper.dump(
                dataset_name=test_name,
                pdb_id=gt_sample_name,
                seed=0,  # Always use seed 0 for ground truth
                pred_dict=gt_pred_dict,
                atom_array=atom_array_filtered,
                entity_poly_type=entity_poly_type_dict,
            )

            self.print(f"Saved ground truth structure: {gt_sample_name}")

        except Exception as e:
            self.print(f"Error saving ground truth structure: {e}")
            self.print(traceback.format_exc())

    def create_1D_profile_heatmap(self, pred_profile_tensor, gt_profile_tensor):
        """
        Create a matplotlib heatmap image from predicted and ground truth 1D chemical mapping profile tensors.
        Profiles of shape [N_res, N_experiments], N_experiments = 10: one heatmap row per channel, predicted above
        ground truth.

        Args:
            pred_profile_tensor (torch.Tensor): Predicted chemical mapping profile of shape [N_res, N_experiments]
            gt_profile_tensor (torch.Tensor): Ground truth chemical mapping profile of shape [N_res, N_experiments]

        Returns:
            tuple: (wandb.Image, float) - Wandb image object containing the heatmap and overall MAE value
        """
        try:
            # Convert tensors to numpy
            if isinstance(pred_profile_tensor, torch.Tensor):
                pred_np = pred_profile_tensor.detach().cpu().numpy()
            else:
                pred_np = np.array(pred_profile_tensor)

            if isinstance(gt_profile_tensor, torch.Tensor):
                gt_np = gt_profile_tensor.detach().cpu().numpy()
            else:
                gt_np = np.array(gt_profile_tensor)

            # Ensure 2D shape [N_res, N_experiments]
            if pred_np.ndim == 1:
                pred_np = pred_np.reshape(-1, 1)
            if gt_np.ndim == 1:
                gt_np = gt_np.reshape(-1, 1)

            N_res, N_experiments = pred_np.shape

            # Define experiment labels for known 1D conditions
            conditions_1D = [
                "WT_DMS",
                "WT_2A3",
                "epPCR_DMS",
                "epPCR_2A3",
                "M2_complement_DMS",
                "M2_complement_2A3",
                "WT_DMS_bam_to_m2",
                "WT_2A3_bam_to_m2",
                "epPCR_DMS_bam_to_m2",
                "epPCR_2A3_bam_to_m2",
            ]

            # Use condition labels if we have the expected number, otherwise use indices
            if N_experiments == len(conditions_1D):
                y_tick_labels = conditions_1D
            else:
                y_tick_labels = [f"Exp {i}" for i in range(N_experiments)]

            # Calculate overall MAE and per-experiment MAE
            overall_mae = np.mean(np.abs(pred_np - gt_np))
            per_exp_mae = np.mean(np.abs(pred_np - gt_np), axis=0)

            # Create figure with subplots: one for predicted, one for ground truth
            fig, axes = plt.subplots(2, 1, figsize=(max(8, N_res * 0.05), 6))

            # Predicted profile heatmap
            im0 = axes[0].imshow(pred_np.T, cmap="Reds", aspect="auto", vmin=0, vmax=1, interpolation="nearest")
            axes[0].set_ylabel("Experiment", fontsize=10)
            axes[0].set_title("Predicted 1D Chemical Mapping", fontsize=12, fontweight="bold")
            axes[0].set_yticks(range(N_experiments))
            axes[0].set_yticklabels(y_tick_labels, fontsize=8)

            # Ground truth profile heatmap
            im1 = axes[1].imshow(gt_np.T, cmap="Reds", aspect="auto", vmin=0, vmax=1, interpolation="nearest")
            axes[1].set_ylabel("Experiment", fontsize=10)
            axes[1].set_xlabel("Residue Index", fontsize=10)
            axes[1].set_title("Ground Truth 1D Chemical Mapping", fontsize=12, fontweight="bold")
            axes[1].set_yticks(range(N_experiments))
            axes[1].set_yticklabels(y_tick_labels, fontsize=8)

            # Set x-axis ticks for both subplots
            x_tick_interval = max(1, N_res // 10)
            for ax in axes:
                ax.set_xticks(range(0, N_res, x_tick_interval))
                ax.set_xticklabels(range(0, N_res, x_tick_interval))

            # Add colorbar - use constrained_layout for proper spacing
            plt.tight_layout(rect=[0, 0, 0.95, 0.95])  # Leave space for colorbar on the right and text on top

            # Add colorbar to the right side, outside the plots
            cbar = fig.colorbar(im1, ax=axes, fraction=0.03, pad=0.02, label="Mapping Value")

            # Add overall MAE text annotation
            fig.text(
                0.02,
                0.98,
                f"Overall MAE: {overall_mae:.4f}",
                transform=fig.transFigure,
                fontsize=11,
                verticalalignment="top",
                fontweight="bold",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.9),
            )

            # Create wandb image
            wandb_image = wandb.Image(fig)

            # Clean up
            plt.close(fig)

            return wandb_image, overall_mae

        except Exception as e:
            self.print(f"Error creating 1D chemical mapping heatmap: {e}")
            self.print(traceback.format_exc())
            return "Error creating heatmap", 0.0

    def create_2D_profile_heatmap(self, pred_profile_tensor, gt_profile_tensor):
        """
        Create a matplotlib visualization from predicted and ground truth 2D chemical mapping profile tensors.
        Handles multi-channel profiles of shape [N_res, N_res, N_experiments] where N_experiments = 7.

        Args:
            pred_profile_tensor (torch.Tensor): Predicted 2D profile of shape [N_res, N_res, N_experiments]
            gt_profile_tensor (torch.Tensor): Ground truth 2D profile of shape [N_res, N_res, N_experiments]

        Returns:
            tuple: (wandb.Image, float) - Wandb image object containing the heatmap and overall MAE value
        """
        try:
            # Convert tensors to numpy
            if isinstance(pred_profile_tensor, torch.Tensor):
                pred_np = pred_profile_tensor.detach().cpu().numpy()
            else:
                pred_np = np.array(pred_profile_tensor)

            if isinstance(gt_profile_tensor, torch.Tensor):
                gt_np = gt_profile_tensor.detach().cpu().numpy()
            else:
                gt_np = np.array(gt_profile_tensor)

            N_res, _, N_experiments = pred_np.shape

            # Define experiment labels for known 2D conditions
            conditions_2D = [
                "WT_DMS_cov2d",
                "WT_2A3_cov2d",
                "epPCR_DMS_cov2d",
                "epPCR_2A3_cov2d",
                "M2_comp_DMS_Zscores",
                "M2_comp_2A3_Zscores",
                "pdb130_MOHCA_Asc",
            ]

            # Use condition labels if we have the expected number, otherwise use generic labels
            if N_experiments == len(conditions_2D):
                exp_labels = conditions_2D
            else:
                exp_labels = [f"Exp {i}" for i in range(N_experiments)]

            # Calculate overall MAE and per-experiment MAE
            overall_mae = np.mean(np.abs(pred_np - gt_np))
            per_exp_mae = np.mean(np.abs(pred_np - gt_np), axis=(0, 1))

            # Create figure with grid: N_experiments columns × 2 rows (pred vs gt)
            # Make each subplot square by setting appropriate figure size
            subplot_size = 2.5  # Size of each square subplot in inches
            fig_width = N_experiments * subplot_size + 1.5  # Extra space for colorbar and labels
            fig_height = 2 * subplot_size + 1.0  # Extra space for titles

            fig, axes = plt.subplots(2, N_experiments, figsize=(fig_width, fig_height))
            if N_experiments == 1:
                axes = axes.reshape(2, 1)

            for exp_idx in range(N_experiments):
                # Predicted profile for this experiment - use aspect='equal' for square plots
                im0 = axes[0, exp_idx].imshow(
                    pred_np[:, :, exp_idx], cmap="RdBu_r", aspect="equal", vmin=-5, vmax=5, interpolation="nearest"
                )
                axes[0, exp_idx].set_title(f"Pred {exp_labels[exp_idx]}\nMAE: {per_exp_mae[exp_idx]:.3f}", fontsize=8)
                if exp_idx == 0:
                    axes[0, exp_idx].set_ylabel("Residue i", fontsize=9)

                # Ground truth profile for this experiment - use aspect='equal' for square plots
                im1 = axes[1, exp_idx].imshow(
                    gt_np[:, :, exp_idx], cmap="RdBu_r", aspect="equal", vmin=-5, vmax=5, interpolation="nearest"
                )
                axes[1, exp_idx].set_title(f"GT {exp_labels[exp_idx]}", fontsize=8)
                if exp_idx == 0:
                    axes[1, exp_idx].set_ylabel("Residue i", fontsize=9)
                axes[1, exp_idx].set_xlabel("Residue j", fontsize=9)

            # Add overall MAE text annotation at the top
            fig.text(
                0.5,
                0.98,
                f"Overall 2D MAE: {overall_mae:.4f}",
                transform=fig.transFigure,
                fontsize=12,
                verticalalignment="top",
                horizontalalignment="center",
                fontweight="bold",
                bbox=dict(boxstyle="round", facecolor="lightblue", alpha=0.9),
            )

            # Adjust layout to make room for colorbar and text
            plt.tight_layout(rect=[0, 0, 0.92, 0.96])  # Leave space on right for colorbar, top for text

            # Add colorbar on the right side, outside the plots
            cbar = fig.colorbar(im1, ax=axes, fraction=0.05, pad=0.02, label="2D Mapping Value")

            # Create wandb image
            wandb_image = wandb.Image(fig)

            # Clean up
            plt.close(fig)

            return wandb_image, overall_mae

        except Exception as e:
            self.print(f"Error creating 2D chemical mapping heatmap: {e}")
            self.print(traceback.format_exc())
            return "Error creating heatmap", 0.0

    def log_wandb_table(self, eval_data_list, eval_name: str = ""):
        """
        Log predicted and ground truth structures to wandb as a table.

        Args:
            eval_data_list: List of evaluation data dictionaries containing structure info and metrics
            eval_name: Name of the evaluation set
        """
        try:
            # Define table columns (expanded for 2D profiles)
            columns = [
                "Step",
                "Sample_ID",
                "Predicted_3D",
                "Groundtruth_3D",
                "LDDT",
                "RMSD",
                "TM-score_CASP",
                "1D_Profile",
                "1D_MAE",
                "2D_Profile",
                "2D_MAE",
                "N_templates",
                "N_MSAs",
            ]

            # Create wandb table
            structure_table = wandb.Table(columns=columns)

            for eval_data in eval_data_list:
                sample_name = eval_data["sample_name"]
                test_name = eval_data["test_name"]
                ema_suffix = eval_data["ema_suffix"]
                step = eval_data["step"]
                metrics = eval_data["metrics"]

                # Create merged Sample ID that includes test set and EMA info
                merged_sample_id = f"{test_name}_{ema_suffix}{sample_name}"

                # Construct file paths for predicted and ground truth structures
                pred_sample_name = f"step_{self.step}_{test_name}_{ema_suffix}{sample_name}"
                gt_sample_name = f"{sample_name}"

                # Predicted structure path (prefer PDB for wandb viz, fall back to CIF)
                pseudo_seed = self.step
                _pred_base = f"{self.prediction_dir}/{test_name}/{pred_sample_name}/seed_{pseudo_seed}/predictions/{pred_sample_name}_seed_{pseudo_seed}_sample_0"
                pred_structure_path = (
                    f"{_pred_base}.pdb"
                    if os.path.exists(f"{_pred_base}.pdb")
                    else f"{_pred_base}.{self.structure_format}"
                )

                # Ground truth structure path (prefer PDB for wandb viz, fall back to CIF)
                _gt_base = f"{self.gt_root(test_name, gt_sample_name)}/{test_name}/{gt_sample_name}/seed_0/predictions/{gt_sample_name}_seed_0_sample_0"
                gt_structure_path = (
                    f"{_gt_base}.pdb" if os.path.exists(f"{_gt_base}.pdb") else f"{_gt_base}.{self.structure_format}"
                )

                # Create wandb.Molecule objects if files exist
                pred_3d = None
                gt_3d = None

                if os.path.exists(pred_structure_path):
                    try:
                        pred_3d = wandb.Molecule(pred_structure_path)
                    except Exception as e:
                        self.print(f"Warning: Could not load predicted structure {pred_structure_path}: {e}")
                        pred_3d = None
                else:
                    pred_3d = None

                if os.path.exists(gt_structure_path):
                    try:
                        gt_3d = wandb.Molecule(gt_structure_path)
                    except Exception as e:
                        self.print(f"Warning: Could not load ground truth structure {gt_structure_path}: {e}")
                        gt_3d = None
                else:
                    gt_3d = None

                # Extract only LDDT and RMSD metrics (with fallback values)
                lddt = metrics.get("lddt/complex/mean", "N/A")
                rmsd = metrics.get("rmsd/complex/mean", "N/A")
                tmscore_casp = metrics.get("tmscore_casp/rna/mean", "N/A")

                # Process 1D chemical mapping profiles if both are available
                profile_1D_img = "N/A"
                profile_1D_mae = "N/A"

                if (
                    "pred_1D" in eval_data
                    and eval_data["pred_1D"] is not None
                    and "gt_1D" in eval_data
                    and eval_data["gt_1D"] is not None
                ):
                    profile_1D_img, profile_1D_mae = self.create_1D_profile_heatmap(
                        eval_data["pred_1D"],
                        eval_data["gt_1D"],
                    )

                # Process 2D chemical mapping profiles if both are available
                profile_2D_img = "N/A"
                profile_2D_mae = "N/A"

                if (
                    "pred_2D" in eval_data
                    and eval_data["pred_2D"] is not None
                    and "gt_2D" in eval_data
                    and eval_data["gt_2D"] is not None
                ):
                    profile_2D_img, profile_2D_mae = self.create_2D_profile_heatmap(
                        eval_data["pred_2D"],
                        eval_data["gt_2D"],
                    )

                # Add data to table with both 1D and 2D profiles
                structure_table.add_data(
                    step,
                    sample_name,  # merged_sample_id
                    pred_3d,
                    gt_3d,
                    lddt,
                    rmsd,
                    tmscore_casp,
                    profile_1D_img,
                    profile_1D_mae,
                    profile_2D_img,
                    profile_2D_mae,
                    eval_data.get("n_templates", "N/A"),
                    eval_data.get("n_msas", "N/A"),
                )

            # Log table to wandb
            table_name = f"{eval_name}_{ema_suffix}Step_{self.step}"
            wandb.log({table_name: structure_table}, step=self.step)
            self.print(f"Logged {len(eval_data_list)} structures to wandb table: {table_name}")

        except Exception as e:
            self.print(f"Error logging structures to wandb table: {e}")
            self.print(traceback.format_exc())


def main():
    LOG_FORMAT = "%(asctime)s,%(msecs)-3d %(levelname)-8s [%(filename)s:%(lineno)s %(funcName)s] %(message)s"
    logging.basicConfig(
        format=LOG_FORMAT,
        level=logging.INFO,
        datefmt="%Y-%m-%d %H:%M:%S",
        filemode="w",
    )
    configs_base["triangle_attention"] = os.environ.get("TRIANGLE_ATTENTION", "triattention")
    configs_base["triangle_multiplicative"] = os.environ.get("TRIANGLE_MULTIPLICATIVE", "cuequivariance")
    pop_runner_args()  # --ckpt_config / --override_ckpt_config (runner/ckpt_config.py)
    configs = {**configs_base, **{"data": data_configs}}
    configs = parse_configs(
        configs,
        parse_sys_args(),
    )
    # The CCD files before any checkpoint is read.
    require_ccd_files("inference_rna.py")
    model_name = configs.model_name
    model_specfics_configs = ConfigDict(model_configs[model_name])
    # update model specific configs
    configs.update(model_specfics_configs)
    # The checkpoint's own config for every flag the command line leaves unset, on the path
    # actually loaded. A checkpoint sweep (eval_checkpoint_dir) takes only --ckpt_config: a run's checkpoints carry no
    # sidecar.
    apply_checkpoint_config(
        configs,
        None if configs.eval_checkpoint_dir else (configs.load_checkpoint_path or configs.load_ema_checkpoint_path),
        RUN_ARGS["ckpt_config"],
        RUN_ARGS["override_ckpt_config"],
        keys=cli_keys(),
    )
    require_supported_options("inference_rna.py", configs)

    print(configs.run_name)
    print(configs)
    evaluator = AF3RNAInference(configs)
    if configs.eval_checkpoint_dir:
        evaluator.evaluate_checkpoint_sweep()
    else:
        evaluator.evaluate()
    if evaluator.failed_samples:
        print(f"[SAMPLE ERROR] {len(evaluator.failed_samples)} sample(s) failed (test set, ema, sample, error):")
        for row in evaluator.failed_samples:
            print("  " + "\t".join(row))
        sys.exit(1)


if __name__ == "__main__":
    main()
