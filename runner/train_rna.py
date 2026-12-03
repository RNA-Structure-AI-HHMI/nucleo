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
import logging
import os
import random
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
from nucleo.data.dataloader_rna import get_dataloaders
from nucleo.metrics.clash_metrics import ClashMetrics
from nucleo.metrics.lddt_metrics import LDDTMetrics
from nucleo.metrics.rmsd_metrics import RMSDMetrics
from nucleo.metrics.tmscore_casp_metrics import TMScoreCASPMetrics
from nucleo.model.loss_rna import NucleoLoss
from nucleo.model.nucleo import Nucleo
from nucleo.utils.distributed import DIST_WRAPPER
from nucleo.utils.lr_scheduler import get_lr_scheduler
from nucleo.utils.metrics import SimpleMetricAggregator, load_category_map_for_test, load_combined_category_map
from nucleo.utils.permutation.permutation import SymmetricPermutation
from nucleo.utils.seed import seed_everything
from nucleo.utils.torch_utils import autocasting_disable_decorator, to_device
from nucleo.utils.training import get_optimizer, is_loss_nan_check, remap_optimizer_state_by_name
from runner.ccd_check import require_ccd_files
from runner.option_check import require_supported_options
from runner.ckpt_config import RUN_ARGS, apply_checkpoint_config, guard_load, pop_runner_args
from runner.ema import EMAWrapper
from runner.dumper import DataDumper
import warnings

warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message=".*not compatible with tight_layout.*",
    module="matplotlib.*",
)

# Disable WANDB's console output capture to reduce unnecessary logging
os.environ["WANDB_CONSOLE"] = "off"

torch.serialization.add_safe_globals([Namespace])

torch.backends.cuda.matmul.allow_tf32 = True


def best_sample_by_tm(metrics_dict):
    """(index, {"tm", "lddt", "rmsd"}) of the best sample by TM-score (tmscore_casp) for the eval wandb table (the best
    prediction by TM and its lDDT / RMSD; lDDT from the rna bucket, complex when a target has none); sample 0 and tm None without a TM-score."""
    tm = (metrics_dict.get("tmscore_casp") or {}).get("rna")
    tm = None if tm is None else torch.nan_to_num(torch.as_tensor(tm).float(), nan=-1.0)
    scored = tm is not None and float(tm.max()) >= 0
    i = int(tm.argmax()) if scored else 0
    lddt = metrics_dict["lddt"].get("rna", metrics_dict["lddt"]["complex"])
    return i, {
        "tm": float(tm[i]) if scored else None,
        "lddt": float(lddt[i]),
        "rmsd": float(metrics_dict["rmsd"]["complex"][i]),
    }


class AF3Trainer(object):
    def __init__(self, configs):
        self.configs = configs
        self.init_env()
        self.init_basics()
        self.init_log()
        self.init_model()
        self.init_loss()
        self.init_data()
        self.try_load_checkpoint()

    def init_basics(self):
        # Step means effective step considering accumulation
        self.step = 0
        # Global_step equals to self.step * self.iters_to_accumulate
        self.global_step = 0
        self.start_step = 0
        # Add for grad accumulation, it can increase real batch size
        self.iters_to_accumulate = self.configs.iters_to_accumulate

        self.run_name = self.configs.run_name + "_" + time.strftime("%Y%m%d_%H%M%S")
        run_names = DIST_WRAPPER.all_gather_object(self.run_name if DIST_WRAPPER.rank == 0 else None)
        self.run_name = [name for name in run_names if name is not None][0]
        self.run_dir = f"{self.configs.base_dir}/{self.run_name}"
        self.checkpoint_dir = f"{self.run_dir}/checkpoints"
        self.prediction_dir = f"{self.run_dir}/predictions"
        self.dump_dir = f"{self.run_dir}/dumps"
        self.error_dir = f"{self.run_dir}/errors"

        if DIST_WRAPPER.rank == 0:
            os.makedirs(self.run_dir)
            os.makedirs(self.checkpoint_dir)
            os.makedirs(self.prediction_dir)
            os.makedirs(self.dump_dir)
            os.makedirs(self.error_dir)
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
                resume="allow",  # resume the same run when wandb_id is set (crash-resume); creates a new run when id is None
                tags=["test_v311", "ribonanza"],
            )
        self.train_metric_wrapper = SimpleMetricAggregator(["avg"])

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
            dist.init_process_group(
                backend="nccl",
                timeout=datetime.timedelta(seconds=timeout_seconds),
                device_id=self.device if self.device.type == "cuda" else None,
            )
        if not self.configs.deterministic_seed:
            # use rank-specific seed
            hash_string = f"({self.configs.seed},{DIST_WRAPPER.rank},init_seed)"
            rank_seed = int(hashlib.sha256(hash_string.encode("utf8")).hexdigest(), 16)
            rank_seed = rank_seed % (2**32)
        else:
            rank_seed = self.configs.seed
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
                bucket_cap_mb=self.configs.ddp_bucket_cap_mb,
                gradient_as_bucket_view=self.configs.ddp_gradient_as_bucket_view,
            )
        else:
            self.model = self.raw_model

        def count_parameters(model):
            total_params = sum(p.numel() for p in model.parameters())
            return total_params / 1000.0 / 1000.0

        self.print(f"Model Parameters: {count_parameters(self.model)}")

        # Freeze non-target params for single-head finetuning. The forward path
        # already detaches trunk activations into the head when
        # train_confidence_only=True, but we also flip requires_grad so the
        # optimizer skips trunk params at step time and the printed trainable
        # count reflects what's actually being trained.
        if self.configs.get("train_confidence_only", False):
            n_train, n_freeze = 0, 0
            for name, p in self.raw_model.named_parameters():
                if "confidence_head" in name:
                    p.requires_grad = True
                    n_train += p.numel()
                else:
                    p.requires_grad = False
                    n_freeze += p.numel()
            self.print(f"train_confidence_only: trainable params = {n_train/1e6:.2f}M, frozen = {n_freeze/1e6:.2f}M")

        if self.configs.get("ema_decay", -1) > 0:
            assert self.configs.ema_decay < 1
            # When finetuning the confidence head alone, the
            # trunk is frozen but EMAWrapper would still shadow trunk params and
            # collapse them toward the frozen base at 1/(1-decay), erasing the
            # (typically better) EMA snapshot that was loaded. Default the EMA
            # to track only the head in that mode; users can still
            # override via --ema_mutable_param_keywords.
            _raw_kw = self.configs.ema_mutable_param_keywords
            # May be a plain list (default) or a ListValue (CLI override).
            ema_keywords = list(getattr(_raw_kw, "value", _raw_kw))
            user_set_keywords = any(k.strip() for k in ema_keywords)
            if not user_set_keywords:
                if self.configs.get("train_confidence_only", False):
                    ema_keywords = ["confidence_head"]
            self.ema_wrapper = EMAWrapper(
                self.model,
                self.configs.ema_decay,
                ema_keywords,
            )
            self.ema_wrapper.register()

        torch.cuda.empty_cache()
        self.optimizer = get_optimizer(self.configs, self.model)
        self.init_scheduler()

    def init_scheduler(self, **kwargs):
        self.lr_scheduler = get_lr_scheduler(self.configs, self.optimizer, **kwargs)

    def init_data(self):
        self.train_dl, self.test_dls = get_dataloaders(
            self.configs,
            DIST_WRAPPER.world_size,
            seed=self.configs.seed,
            error_dir=self.error_dir,
        )

    def save_checkpoint(self, ema_suffix=""):
        if DIST_WRAPPER.rank == 0:
            path = f"{self.checkpoint_dir}/{self.step}{ema_suffix}.pt"
            checkpoint = {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": (self.lr_scheduler.state_dict() if self.lr_scheduler is not None else None),
                "step": self.step,
            }
            torch.save(checkpoint, path)
            self.print(f"Saved checkpoint to {path}")

    def try_load_checkpoint(self):
        def _load_checkpoint(
            checkpoint_path: str,
            load_params_only: bool,
            skip_load_optimizer: bool = False,
            skip_load_step: bool = False,
            skip_load_scheduler: bool = False,
            load_step_for_scheduler: bool = True,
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

            # Drop keys matching skip_load_keywords (used to force a fresh
            # confidence head, etc). Combined with load_strict=False, those
            # modules retain their nn.Module.__init__ values.
            _raw_skip = getattr(self.configs, "skip_load_keywords", None)
            skip_kw = [kw for kw in list(getattr(_raw_skip, "value", _raw_skip) or []) if kw.strip()]
            if skip_kw:
                filtered = {}
                skipped = []
                for k, v in checkpoint["model"].items():
                    if any(kw in k for kw in skip_kw):
                        skipped.append(k)
                    else:
                        filtered[k] = v
                if skipped:
                    self.print(
                        f"Skipped {len(skipped)} ckpt keys matching {skip_kw} "
                        f"(re-init from module defaults). First 5: {skipped[:5]}"
                    )
                checkpoint["model"] = filtered

            # When load_strict=False, also drop keys whose shape does not match the
            # current model: the Protenix base's template_embedder weights (internal
            # dim c=64) do not fit the RNA template embedder (flat c_z=128), and
            # load_state_dict(strict=False) still errors on a size mismatch.
            if not self.configs.load_strict:
                own_state = self.model.state_dict()
                filtered = {}
                dropped = []
                for k, v in checkpoint["model"].items():
                    if k in own_state and own_state[k].shape != v.shape:
                        dropped.append((k, tuple(v.shape), tuple(own_state[k].shape)))
                    else:
                        filtered[k] = v
                if dropped:
                    self.print(
                        f"Dropped {len(dropped)} shape-mismatched keys from checkpoint "
                        f"(load_strict=False). First 5: {dropped[:5]}"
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
                self.model.state_dict().keys(),
                missing,
                unexpected,
                RUN_ARGS["override_ckpt_config"],
                self.print,
                fresh_ok=True,
            )
            if not load_params_only:
                if not skip_load_optimizer and self.configs.get("load_optimizer_by_name", False):
                    if len(self.optimizer.param_groups) != 1:
                        raise ValueError(
                            f"load_optimizer_by_name needs a one-group optimizer; this one has "
                            f"{len(self.optimizer.param_groups)} (adam.use_adamw builds two)."
                        )
                    named = [
                        (n[len("module.") :] if n.startswith("module.") else n, p)
                        for n, p in self.model.named_parameters()
                    ]
                    opt_sd, carried = remap_optimizer_state_by_name(checkpoint["optimizer"], named)
                    self.print(
                        f"Loading optimizer state by name: {carried} parameters carried, "
                        f"{len(named) - carried} without state (new modules or never updated)"
                    )
                    self.optimizer.load_state_dict(opt_sd)
                elif not skip_load_optimizer:
                    self.print("Loading optimizer state")
                    self.optimizer.load_state_dict(checkpoint["optimizer"])
                if not skip_load_optimizer:
                    # load_state_dict restores the checkpoint's betas; the configured ones apply
                    betas = (self.configs.adam.beta1, self.configs.adam.beta2)
                    for g in self.optimizer.param_groups:
                        if tuple(g["betas"]) != betas:
                            self.print(f"Adam betas {tuple(g['betas'])} from the checkpoint -> configured {betas}")
                        g["betas"] = betas
                if not skip_load_step:
                    self.print("Loading checkpoint step")
                    self.step = checkpoint["step"] + 1
                    self.start_step = self.step
                    self.global_step = self.step * self.iters_to_accumulate
                if not skip_load_scheduler:
                    self.print("Loading scheduler state")
                    self.lr_scheduler.load_state_dict(checkpoint["scheduler"])
                elif load_step_for_scheduler:
                    assert not skip_load_step, "if load_step_for_scheduler is True, you must load step first"
                    # reinitialize LR scheduler using the updated optimizer and step
                    self.init_scheduler(last_epoch=self.step - 1)

            self.print(f"Finish loading checkpoint, current step: {self.step}")

        # Load EMA model parameters
        if self.configs.load_ema_checkpoint_path:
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
                skip_load_optimizer=self.configs.skip_load_optimizer,
                skip_load_scheduler=self.configs.skip_load_scheduler,
                skip_load_step=self.configs.skip_load_step,
                load_step_for_scheduler=self.configs.load_step_for_scheduler,
            )
            # Without an EMA file the shadow still holds the random init it was registered on at construction: start it
            # from the loaded weights instead (else the EMA checkpoints mix in 0.999^step of random weights).
            if not self.configs.load_ema_checkpoint_path and getattr(self, "ema_wrapper", None) is not None:
                self.print("No EMA checkpoint given: EMA shadow registered on the loaded weights")
                self.ema_wrapper.register()

    def print(self, msg: str):
        if DIST_WRAPPER.rank == 0:
            logging.info(msg)

    def model_forward(
        self, batch: dict, mode: str = "train", current_step: Optional[int] = None, raw_model: bool = False
    ) -> tuple[dict, dict]:
        """current_step: the step the train-mode forward sees (it seeds the recycle count; default self.step).
        raw_model: call the unwrapped model (no DDP hooks), for per-rank work of uneven length."""
        assert mode in ["train", "eval"]

        # RNADataset uses a flat format: reconstruct label_dict from top-level keys.
        if "label_dict" not in batch:
            batch["label_dict"] = {
                "coordinate": batch["coordinate"],
                "coordinate_mask": batch["coordinate_mask"],
            }
            # Guard each chemmap branch on the batch carrying the feature, not only on
            # the global config flag: a test set built with chemmap disabled has no
            # `profile_1D` / `profile_2D` even when chemical_mapping.enable_1D=True.
            if self.configs.data.chemical_mapping.enable_1D == True and "profile_1D" in batch:
                batch["input_feature_dict"]["profile_1D"] = batch["profile_1D"]
                batch["input_feature_dict"]["profile_1D_mask"] = batch["profile_1D_mask"]
                batch["label_dict"]["profile_1D"] = batch["profile_1D"]
                batch["label_dict"]["profile_1D_mask"] = batch["profile_1D_mask"]
            if self.configs.data.chemical_mapping.enable_2D == True and "profile_2D" in batch:
                batch["input_feature_dict"]["profile_2D"] = batch["profile_2D"]
                batch["input_feature_dict"]["profile_2D_mask"] = batch["profile_2D_mask"]
                batch["label_dict"]["profile_2D"] = batch["profile_2D"]
                batch["label_dict"]["profile_2D_mask"] = batch["profile_2D_mask"]
            if "coordinate_multi" in batch.keys():
                batch["label_dict"]["coordinate_multi"] = batch["coordinate_multi"]

            batch["label_full_dict"] = {
                "entity_mol_id": batch["input_feature_dict"]["entity_mol_id"],
                "mol_id": batch["input_feature_dict"]["mol_id"],
                "mol_atom_index": batch["input_feature_dict"]["mol_atom_index"],
            }
            batch["label_full_dict"].update(batch["label_dict"])

        net = self.raw_model if raw_model else self.model
        batch["pred_dict"], batch["label_dict"], log_dict = net(
            input_feature_dict=batch["input_feature_dict"],
            label_dict=batch["label_dict"],
            label_full_dict=batch["label_full_dict"],
            mode=mode,
            current_step=(self.step if current_step is None else current_step) if mode == "train" else None,
            symmetric_permutation=self.symmetric_permutation,
        )
        return batch, log_dict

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
        records = []
        try:
            import json

            # Get number of samples from LDDT (all metrics should have same N_sample)
            N_samples = metrics_dict["lddt"]["complex"].shape[0]
            metrics_dir = f"{self.prediction_dir}/{test_name}/{output_sample_name}/seed_{pseudo_seed}/predictions"

            # Extract and save metrics for each sample
            for sample_idx in range(N_samples):
                sample_metrics = {}

                # Extract LDDT for this sample
                sample_metrics["lddt"] = float(metrics_dict["lddt"]["complex"][sample_idx].item())

                # Extract RMSD for this sample
                sample_metrics["rmsd"] = float(metrics_dict["rmsd"]["complex"][sample_idx].item())

                # key kept for the file layout; the TM-score is tmscore_casp
                sample_metrics["tmscore"] = None
                if metrics_dict.get("tmscore_casp"):
                    v = float(metrics_dict["tmscore_casp"]["rna"][sample_idx].item())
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
                        if torch.is_tensor(value) and value.numel() > 1:
                            sample_metrics[key] = value.tolist()
                        else:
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

                # Keep a compact scalar record for downstream correlation logging.
                rec = {"sample_name": str(sample_name), "sample_idx": int(sample_idx), "ema_suffix": ema_suffix}
                for k in ("lddt", "rmsd", "tmscore_casp", "plddt", "gpde", "ptm", "ranking_score"):
                    v = sample_metrics.get(k)
                    rec[k] = float(v) if isinstance(v, (int, float)) else None
                records.append(rec)

        except Exception as e:
            self.print(f"Error extracting and saving per-sample metrics: {e}")
            self.print(traceback.format_exc())
        return records

    @torch.no_grad()
    def _log_confidence_correlations_to_wandb(self, test_name: str, records: List[dict]) -> None:
        """Pearson correlations of per-sample metrics vs. confidence heads.

        For every (metric, confidence) pair, compute Pearson r across all
        (target, sample) pairs seen this eval pass, log r as a scalar, and log a
        scatter plot image under a `corr/<test_name>/...` namespace, which wandb
        renders as a dedicated panel.

        Only called when train_confidence_only=True.
        """
        try:
            from scipy.stats import pearsonr
        except Exception as e:
            self.print(f"[corr] skipped ({test_name}): scipy unavailable: {e}")
            return
        if not records:
            return

        metrics = ["lddt", "rmsd", "tmscore_casp"]
        confidences = ["plddt", "gpde", "ptm", "ranking_score"]

        # Per-ema-suffix buckets so non-EMA and EMA don't mix in one scatter.
        buckets: dict = {}
        for r in records:
            buckets.setdefault(r.get("ema_suffix", ""), []).append(r)

        wandb_payload: dict = {}
        for ema_suffix, bucket in buckets.items():
            tag = ema_suffix if ema_suffix else "raw"
            arrs = {
                k: np.array([r.get(k) if r.get(k) is not None else np.nan for r in bucket], dtype=np.float64)
                for k in metrics + confidences
            }

            for m in metrics:
                for c in confidences:
                    mv, cv = arrs[m], arrs[c]
                    mask = ~(np.isnan(mv) | np.isnan(cv))
                    n = int(mask.sum())
                    if n < 2:
                        continue
                    mvv, cvv = mv[mask], cv[mask]
                    if np.std(mvv) == 0 or np.std(cvv) == 0:
                        continue
                    try:
                        r_val, p_val = pearsonr(mvv, cvv)
                    except Exception:
                        continue
                    base = f"corr/{test_name}/{tag}/{m}_vs_{c}"
                    wandb_payload[f"{base}.r"] = float(r_val)
                    wandb_payload[f"{base}.n"] = n

                    # Scatter + linear fit (matplotlib → wandb.Image).
                    try:
                        fig, ax = plt.subplots(figsize=(5, 5))
                        ax.scatter(cvv, mvv, s=16, alpha=0.5, edgecolors="none", c="#2E86AB")
                        z = np.polyfit(cvv, mvv, 1)
                        xs = np.linspace(cvv.min(), cvv.max(), 100)
                        ax.plot(xs, np.poly1d(z)(xs), "-", color="#C0392B", linewidth=2, alpha=0.8)
                        ax.set_xlabel(c)
                        ax.set_ylabel(m)
                        ax.set_title(
                            f"{test_name} [{tag}] step {self.step}\n{m} vs {c}  r={r_val:.3f}  p={p_val:.1e}  n={n}"
                        )
                        ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.6)
                        fig.tight_layout()
                        wandb_payload[f"corr_plot/{test_name}/{tag}/{m}_vs_{c}"] = wandb.Image(fig)
                        plt.close(fig)
                    except Exception as e:
                        self.print(f"[corr] scatter failed {base}: {e}")

        if wandb_payload:
            wandb.log(wandb_payload, step=self.step)

    @torch.no_grad()
    def get_metrics(
        self,
        batch: dict,
        gt_pdb_path: Optional[str] = None,
        pred_pdb_paths: Optional[List[str]] = None,
        test_name: str = "",
        sample_name: str = "",
    ) -> dict:
        lddt_dict = self.lddt_metrics.compute_lddt(
            batch["pred_dict"], batch["label_dict"], batch.get("input_feature_dict")
        )

        rmsd_dict = self.rmsd_metrics.compute_rmsd(
            batch["pred_dict"], batch["label_dict"], batch.get("input_feature_dict")
        )

        metrics_dict = {"lddt": lddt_dict, "rmsd": rmsd_dict}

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

        # Graded clash metrics (intra vs inter), eval-only.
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
        # eval_fixed_seed: each target's eval forward is seeded from its name (_evaluate), so a frozen trunk gives the same
        # structures at every eval; the training RNG streams are saved here and restored after
        rng = None
        if self.configs.get("eval_fixed_seed", False):
            rng = (
                random.getstate(),
                np.random.get_state(),
                torch.get_rng_state(),
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            )
        if not self.configs.eval_ema_only:
            self._evaluate()
        if hasattr(self, "ema_wrapper"):
            self.ema_wrapper.apply_shadow()
            self._evaluate(ema_suffix=f"ema{self.ema_wrapper.decay}_", mode=mode)
            self.ema_wrapper.restore()
        if rng is not None:
            random.setstate(rng[0])
            np.random.set_state(rng[1])
            torch.set_rng_state(rng[2])
            if rng[3] is not None:
                torch.cuda.set_rng_state_all(rng[3])

    @torch.no_grad()
    def _evaluate(self, ema_suffix: str = "", mode: str = "eval"):
        # Disable DDP gradient sync during evaluation to prevent stale reducer state
        # that causes "Expected to have finished reduction" errors on the next train step
        if self.use_ddp:
            self.model.require_backward_grad_sync = False

        # Init Metric Aggregator
        simple_metric_wrapper = SimpleMetricAggregator(["avg"])
        eval_precision = torch.float32  # FP32 always: the RMSD metrics need it
        enable_amp = (
            torch.autocast(device_type="cuda", dtype=eval_precision) if torch.cuda.is_available() else nullcontext()
        )
        self.model.eval()
        # Categories pooled across test sets (data.category_combined), logged once after the last set.
        comb_name, comb_sets, comb_map = load_combined_category_map(self.configs.data)
        if comb_name is not None and not comb_sets <= set(self.test_dls):
            comb_name = None  # a pool over only some of its sets would log under a misleading name
        comb_wrapper = SimpleMetricAggregator(["avg"])

        for test_name, test_dl in self.test_dls.items():
            self.print(f"Testing on {test_name}")
            # Optional per-subset metric logging: {sample_name -> category}.
            # Empty {} for test sets that don't declare base_info.category_map.
            cat_map = load_category_map_for_test(self.configs.data, test_name)
            eval_data_for_wandb = []  # for wandb table logging
            conf_corr_records = []  # per-sample (metric, confidence) scalars for corr panel
            for index, batch_data in enumerate(tqdm(test_dl)):
                # Handle conditional dataset return format
                # When structure saving is enabled, test datasets return tuples
                # When structure saving is disabled, test datasets return dicts (like training)
                if isinstance(batch_data, tuple) and len(batch_data) == 3:
                    # Inference mode: tuple format for structure saving
                    batch, atom_array, entity_poly_type = batch_data
                    has_structure_data = True
                elif isinstance(batch_data, dict) and "cropped_atom_array" in batch_data:
                    # Dict format with cropped_atom_array (BaseSingleDatasetTrainAdapter)
                    batch = batch_data
                    atom_array = batch_data["cropped_atom_array"]
                    entity_poly_type = batch_data.get("entity_poly_type", {})
                    has_structure_data = True
                else:
                    # Normal mode: dict format for training compatibility
                    batch = batch_data
                    atom_array = None
                    entity_poly_type = {}
                    has_structure_data = False

                batch = to_device(batch, self.device)
                # Extract sample_name: flat format has it top-level, adapter flattens basic→top-level
                if "sample_name" not in batch:
                    batch["sample_name"] = batch.get("pdb_id", f"sample_{index}")
                sample_name = batch["sample_name"]

                # DistributedSampler (shuffle False) pads the set with copies of its first samples so every rank gets the
                # same count; this rank's global positions are rank, rank + W, ... and positions >= len(dataset) are those
                # copies. Skip them by position (a name check misses copies when a set is smaller than the world size).
                if DIST_WRAPPER.world_size > 1 and DIST_WRAPPER.rank + index * DIST_WRAPPER.world_size >= len(
                    test_dl.dataset
                ):
                    del batch
                    break
                if self.configs.get("eval_fixed_seed", False):
                    _name = str(sample_name[0] if isinstance(sample_name, (list, tuple)) else sample_name)
                    _seed = int(hashlib.sha256(f"{test_name}:{_name}".encode()).hexdigest(), 16) % (2**31)
                    random.seed(_seed)
                    np.random.seed(_seed)
                    torch.manual_seed(_seed)
                    torch.cuda.manual_seed_all(_seed)

                simple_metrics = {}
                try:
                    with enable_amp:
                        # Model forward
                        batch, _ = self.model_forward(batch, mode=mode)
                        # Loss forward
                        loss, loss_dict, batch = self.get_loss(batch, mode="eval")

                        # Initialize TM-score file paths
                        gt_pdb_path = None
                        pred_pdb_paths = None

                        # Save predicted structures to PDB files if enabled
                        if getattr(self.configs, "save_eval_structures", True) and has_structure_data:
                            # Save the ground truth structure once: it is the same for the EMA and non-EMA
                            # passes, and save_groundtruth_structure_once skips an existing file, so every
                            # ema_suffix (eval_ema_only=true included) calls it.
                            # Tuples passed inline: a named local would keep this sample's GPU batch alive through the next one.
                            self.save_groundtruth_structure_once((batch, atom_array, entity_poly_type), test_name)

                            # Construct file paths
                            sample_name = batch.get("sample_name", f"sample_{index}")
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

                        # Compute LDDT, RMSD, and TM-score metrics (per-sample tensors)
                        metrics_dict = self.get_metrics(
                            batch,
                            gt_pdb_path=gt_pdb_path,
                            pred_pdb_paths=pred_pdb_paths,
                            test_name=test_name,
                            sample_name=sample_name,
                        )

                        # Extract and save per-sample metrics from the computed metrics_dict
                        if getattr(self.configs, "save_eval_structures", True) and has_structure_data:
                            _recs = self.extract_and_save_per_sample_metrics(
                                metrics_dict, batch, test_name, output_sample_name, sample_name, ema_suffix, pseudo_seed
                            )
                            if _recs:
                                conf_corr_records.extend(_recs)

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
                            sample_name = batch.get("sample_name", f"sample_{index}")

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

                            best_idx, plain_metrics = best_sample_by_tm(metrics_dict)

                            sample_eval_data = {
                                "sample_name": sample_name,
                                "test_name": test_name,
                                "ema_suffix": ema_suffix,
                                "step": self.step,
                                "index": index,
                                "metrics": plain_metrics,
                                "best_idx": best_idx,
                                "has_structure_data": has_structure_data,
                                "pred_1D": pred_chem_mapping_1D.cpu().numpy()
                                if isinstance(pred_chem_mapping_1D, torch.Tensor)
                                else pred_chem_mapping_1D,
                                "gt_1D": gt_chem_mapping_1D.cpu().numpy()
                                if isinstance(gt_chem_mapping_1D, torch.Tensor)
                                else gt_chem_mapping_1D,
                                "pred_2D": pred_chem_mapping_2D.cpu().numpy()
                                if isinstance(pred_chem_mapping_2D, torch.Tensor)
                                else pred_chem_mapping_2D,
                                "gt_2D": gt_chem_mapping_2D.cpu().numpy()
                                if isinstance(gt_chem_mapping_2D, torch.Tensor)
                                else gt_chem_mapping_2D,
                                "n_templates": n_templates,
                                "n_msas": n_msas,
                            }
                            eval_data_for_wandb.append(sample_eval_data)

                except torch.OutOfMemoryError as e:
                    # Log batch stats to help diagnose which samples cause OOM
                    oom_info = f"[OOM] Skipping eval sample {sample_name} (index {index}): {e}"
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
                                f"\n[OOM]   N_token={N_token}, N_atom={N_atom}, "
                                f"N_msa={N_msa}, N_templates={N_templ}"
                            )
                    except Exception:
                        pass  # don't let stats logging itself fail
                    self.print(oom_info)
                    del batch
                    torch.cuda.empty_cache()
                    continue

                # Metrics
                _key = str(sample_name).lower()
                _subset_ns = f"{test_name}_{cat_map[_key]}" if _key in cat_map else None
                _comb_ns = f"{comb_name}_{comb_map[_key]}" if test_name in comb_sets and _key in comb_map else None
                for key, value in simple_metrics.items():
                    simple_metric_wrapper.add(f"{ema_suffix}{key}", value, namespace=test_name)
                    # Mirror into the per-subset namespace so each RNA class gets
                    # its own wandb panel group with the full metric keyset.
                    if _subset_ns is not None:
                        simple_metric_wrapper.add(f"{ema_suffix}{key}", value, namespace=_subset_ns)
                    if _comb_ns is not None:
                        comb_wrapper.add(f"{ema_suffix}{key}", value, namespace=_comb_ns)

                del batch, simple_metrics
                # Locals that can hold this sample's GPU tensors; otherwise they live through the next forward pass.
                batch_data = atom_array = metrics_dict = aggregated_metrics = loss = loss_dict = None
                pred_chem_mapping_1D = pred_chem_mapping_2D = gt_chem_mapping_1D = gt_chem_mapping_2D = None
                if index % 5 == 0:
                    # Release some memory periodically
                    torch.cuda.empty_cache()

            metrics = simple_metric_wrapper.calc()
            # Note: SimpleMetricAggregator with gather_before_calc=True automatically
            # gathers metrics from all ranks, so 'metrics' contains the aggregated results
            self.print(f"Step {self.step}, eval {test_name}: {metrics}")
            if self.configs.use_wandb and DIST_WRAPPER.rank == 0:
                wandb.log(metrics, step=self.step)

            # Confidence-metric correlation panel, meaningful only when training the
            # confidence head alone (train_confidence_only).
            if getattr(self.configs, "train_confidence_only", False) and self.configs.use_wandb:
                if DIST_WRAPPER.world_size > 1:
                    gathered = DIST_WRAPPER.all_gather_object(conf_corr_records)
                    all_records = [r for sub in gathered for r in sub]
                else:
                    all_records = conf_corr_records
                if DIST_WRAPPER.rank == 0 and all_records:
                    self._log_confidence_correlations_to_wandb(test_name, all_records)

            # Log wandb table with structures and metrics
            if self.configs.use_wandb:
                # Gather evaluation data from all ranks. Every rank joins the collective, also one with no target of this
                # set (more ranks than targets); a rank that skipped it would pair its next metric gather with this one
                # and crash in traverse_and_aggregate.
                if DIST_WRAPPER.world_size > 1:
                    all_eval_data = DIST_WRAPPER.all_gather_object(eval_data_for_wandb)
                    # Flatten the list of lists from all ranks
                    eval_data_for_wandb = [item for sublist in all_eval_data for item in sublist]

                # Only rank 0 logs the combined data
                if DIST_WRAPPER.rank == 0 and eval_data_for_wandb:
                    self.log_wandb_table(eval_data_for_wandb, test_name)

        if comb_name is not None:
            metrics = comb_wrapper.calc()
            self.print(f"Step {self.step}, eval {comb_name}: {metrics}")
            if self.configs.use_wandb and DIST_WRAPPER.rank == 0:
                wandb.log(metrics, step=self.step)

        self.fixed_val_loss(ema_suffix)

        # Re-enable DDP gradient sync for training
        if self.use_ddp:
            self.model.require_backward_grad_sync = True

    @torch.no_grad()
    def fixed_val_loss(self, ema_suffix: str = ""):
        """Fixed validation loss (docs/evaluation.md, section 3): the TRAINING forward + loss on each
        configured test set's items with every RNG seeded from sha256(target, seed index) and the recycle count fixed
        (current_step 0) and the loader's RNG fixed (its worker seeds, so the test_ref_pos_augment rotations): the inputs
        repeat exactly between evaluations. Same weights still differ by about 0.01 per target in the distogram loss
        (median; up to ~0.1), from the forward pass. Its distogram component tracks the 15-seed benchmark TM-score
        across checkpoints. Logs {test}/{ema_suffix}fixed_val/{component} (mean over targets of the
        mean over seeds) and appends per-(target, seed) rows to <run_dir>/fixed_val_loss.tsv. The caller's RNG
        state is restored afterwards."""
        cfg = self.configs.get("fixed_val_loss", {})
        if not cfg or not cfg.get("enable", False):
            return
        sets = cfg.get("test_sets", ["eval_internal"])
        sets = [t for t in (sets.value if hasattr(sets, "value") else sets) if t in self.test_dls]
        if not sets:
            return
        n_seed = int(cfg.get("n_seeds", 4))
        dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[self.configs.dtype]
        rng = (
            random.getstate(),
            np.random.get_state(),
            torch.get_rng_state(),
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        )
        rows = []
        self.raw_model.train()
        try:
            for test_name in sets:
                # the loader's worker seeds (and so the test_ref_pos_augment rotations) come from the torch RNG when
                # its iterator starts: fix it, so the inputs repeat from one evaluation to the next
                torch.manual_seed(int(hashlib.sha256(test_name.encode()).hexdigest(), 16) % (2**31))
                random.seed(0)
                np.random.seed(0)
                for batch_data in self.test_dls[test_name]:
                    b = batch_data[0] if isinstance(batch_data, tuple) else batch_data
                    pid = b.get("pdb_id", b.get("sample_name", "?"))  # the seed key
                    name = str(pid[0] if isinstance(pid, (list, tuple)) else pid)
                    for s in range(n_seed):
                        out = None
                        for _attempt in range(2):  # one retry after freeing the cache, then an "oom" row
                            seed = int(hashlib.sha256(f"{name}:{s}".encode()).hexdigest(), 16) % (2**31)
                            random.seed(seed)
                            np.random.seed(seed % (2**32))
                            torch.manual_seed(seed)
                            torch.cuda.manual_seed_all(seed)
                            try:
                                batch = to_device({k: v for k, v in b.items()}, self.device)
                                with torch.autocast(device_type="cuda", dtype=dtype, cache_enabled=False):
                                    batch, _ = self.model_forward(batch, mode="train", current_step=0, raw_model=True)
                                    loss, loss_dict, _ = self.get_loss(batch, mode="train")
                                out = {"loss": float(loss)}
                                out.update({k: float(v) for k, v in loss_dict.items() if "loss" in k})
                                break
                            except torch.OutOfMemoryError:
                                batch = loss = loss_dict = None
                                torch.cuda.empty_cache()
                        rows.append((test_name, name, s, out if out is not None else {"oom": 1.0}))
                        batch = None
                        torch.cuda.empty_cache()
        finally:
            self.raw_model.eval()
            random.setstate(rng[0])
            np.random.set_state(rng[1])
            torch.set_rng_state(rng[2])
            if rng[3] is not None:
                torch.cuda.set_rng_state_all(rng[3])
        if DIST_WRAPPER.world_size > 1:
            rows = [r for sub in DIST_WRAPPER.all_gather_object(rows) for r in sub]
        if DIST_WRAPPER.rank != 0:
            return
        uniq = {}
        for t, name, s, out in rows:  # DistributedSampler pads the last batch with duplicates
            uniq[(t, name, s)] = out
        metrics = {}
        for test_name in sets:
            per = {}
            for (t, name, s), out in uniq.items():
                if t == test_name:
                    per.setdefault(name, []).append(out)
            # a target with any failed (oom) seed is dropped from every component, so steps stay comparable
            ok = {n: v for n, v in per.items() if all("oom" not in o for o in v)}
            for comp in ("distogram_loss", "loss", "mse_loss", "smooth_lddt_loss"):
                vals = [np.mean([o[comp] for o in v]) for v in ok.values() if all(comp in o for o in v)]
                if vals:
                    metrics[f"{test_name}/{ema_suffix}fixed_val/{comp}"] = float(np.mean(vals))
            metrics[f"{test_name}/{ema_suffix}fixed_val/n_targets"] = len(ok)
            metrics[f"{test_name}/{ema_suffix}fixed_val/n_dropped"] = len(per) - len(ok)
        self.print(f"Step {self.step}, fixed val loss: {metrics}")
        if self.configs.use_wandb:
            wandb.log(metrics, step=self.step)
        tsv = os.path.join(self.run_dir, "fixed_val_loss.tsv")
        new = not os.path.exists(tsv)
        with open(tsv, "a") as fh:
            if new:
                fh.write("step\tema\tset\ttarget\tseed\tcomponent\tvalue\n")
            for (t, name, s), out in sorted(uniq.items()):
                for k, v in out.items():
                    fh.write(f"{self.step}\t{ema_suffix.rstrip('_') or 'raw'}\t{t}\t{name}\t{s}\t{k}\t{v:.6g}\n")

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

            # Create sample name with step and test information
            output_sample_name = f"step_{self.step}_{test_name}_{ema_suffix}{sample_name}"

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

                # Create minimal prediction dict for dumper
                dumper_pred_dict = {
                    "coordinate": pred_coords,
                    "summary_confidence": [{"ranking_score": 0.0} for _ in range(pred_coords.shape[0])],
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

            else:
                self.print("Warning: No coordinate predictions found in pred_dict")

        except Exception as e:
            self.print(f"Error saving predicted structure: {e}")
            self.print(traceback.format_exc())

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
    def save_groundtruth_structure_once(self, batch_data: tuple, test_name: str):
        """
        Save ground truth structure to CIF file once for future reference.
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
            return None, None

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
            return None, None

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
                "Target",
                "Predicted_3D (best of N by TM)",
                "Groundtruth_3D",
                "TM (best of N)",
                "lDDT_rna (that sample)",
                "RMSD (that sample)",
                "1D_Profile (mean of N)",
                "1D_MAE (mean profile)",
                "2D_Profile (mean of N)",
                "2D_MAE (mean profile)",
                "N_templates",
                "N_MSA_seqs",
            ]

            # Create wandb table
            structure_table = wandb.Table(columns=columns)

            # Per-sample values for scatter plots (collected, not logged)
            chem_mapping_1D_values = []
            chem_mapping_2D_values = []
            lddt_values = []
            rmsd_values = []
            tmscore_values = []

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
                _pred_base = f"{self.prediction_dir}/{test_name}/{pred_sample_name}/seed_{pseudo_seed}/predictions/{pred_sample_name}_seed_{pseudo_seed}_sample_{eval_data.get('best_idx', 0)}"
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
                lddt = metrics.get("lddt")
                rmsd = metrics.get("rmsd")
                tmscore = metrics.get("tm")
                # Missing cells are None, never a string: wandb types each column from its first row and drops the
                # whole table on a string in a Number column.

                # Process 1D chemical mapping profiles if both are available
                profile_1D_img = None
                profile_1D_mae = None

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

                    # Per-sample values for scatter plots (collected, not logged)
                    if lddt is not None and rmsd is not None and tmscore is not None and profile_1D_mae is not None:
                        chem_mapping_1D_values.append(float(profile_1D_mae))

                # Process 2D chemical mapping profiles if both are available
                profile_2D_img = None
                profile_2D_mae = None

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

                    # Per-sample values for scatter plots (collected, not logged)
                    if lddt is not None and rmsd is not None and tmscore is not None and profile_2D_mae is not None:
                        chem_mapping_2D_values.append(float(profile_2D_mae))

                # Structural metrics for scatter plots (collected, not logged)
                if lddt is not None and rmsd is not None and tmscore is not None:
                    if profile_1D_mae is not None or profile_2D_mae is not None:
                        lddt_values.append(float(lddt))
                        rmsd_values.append(float(rmsd))
                        tmscore_values.append(float(tmscore))

                # Add data to table with both 1D and 2D profiles
                structure_table.add_data(
                    step,
                    sample_name,  # merged_sample_id
                    pred_3d,
                    gt_3d,
                    tmscore,
                    lddt,
                    rmsd,
                    profile_1D_img,
                    profile_1D_mae,
                    profile_2D_img,
                    profile_2D_mae,
                    eval_data.get("n_templates"),
                    eval_data.get("n_msas"),
                )

            # Log table to wandb
            table_name = f"{eval_name}_{ema_suffix}Step_{self.step}"
            wandb.log({table_name: structure_table}, step=self.step)
            self.print(f"Logged {len(eval_data_list)} structures to wandb table: {table_name}")

        except Exception as e:
            self.print(f"Error logging structures to wandb table: {e}")
            self.print(traceback.format_exc())

    def update(self):
        """Clip the gradient; return the total gradient norm before clipping (computed once, fused, one host sync)."""
        if self.configs.grad_clip_norm != 0.0:
            total = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.configs.grad_clip_norm)
        else:
            total = torch.nn.utils.get_total_norm([p.grad for p in self.model.parameters() if p.grad is not None])
        return float(total)

    def train_step(self, batch: dict):
        self.model.train()
        # FP16 training has not been verified yet
        train_precision = {
            "fp32": torch.float32,
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
        }[self.configs.dtype]
        enable_amp = (
            torch.autocast(device_type="cuda", dtype=train_precision, cache_enabled=False)
            if torch.cuda.is_available()
            else nullcontext()
        )

        scaler = torch.GradScaler(
            device="cuda" if torch.cuda.is_available() else "cpu",
            enabled=(self.configs.dtype == "float16"),
        )

        with enable_amp:
            batch, _ = self.model_forward(batch, mode="train")
            loss, loss_dict, _ = self.get_loss(batch, mode="train")

        if self.configs.dtype in ["bf16", "fp32"]:
            if is_loss_nan_check(loss):
                self.print(f"Skip iteration with NaN loss: {self.step} steps")
                loss = torch.tensor(0.0, device=loss.device, requires_grad=True)
        scaler.scale(loss / self.iters_to_accumulate).backward()

        # Source dataset name for per-source telemetry.
        # WeightedMultiDataset.__getitem__ tags each sample with this.
        source_name = batch.get("dataset_name", "unknown")

        # For simplicity, the global training step is used
        if (self.global_step + 1) % self.iters_to_accumulate == 0:
            # Unscales the gradients of optimizer's assigned parameters in-place
            scaler.unscale_(self.optimizer)
            # Clip, and log the gradient norm after unscale, before clip. update() returns the norm the clip computes,
            # instead of a per-parameter .item() loop (~4,700 host syncs per step).
            total_grad_norm = self.update()
            self.train_metric_wrapper.add("grad_norm", total_grad_norm, namespace="train")
            # Per-source grad-norm bucket: only when the norm is one micro-batch's (no accumulation, one rank);
            # otherwise it mixes sources and would be filed under rank 0's last one.
            if source_name != "unknown" and self.iters_to_accumulate == 1 and DIST_WRAPPER.world_size == 1:
                self.train_metric_wrapper.add(f"grad_norm_by_source/{source_name}", total_grad_norm, namespace="train")
            scaler.step(self.optimizer)
            scaler.update()
            self.optimizer.zero_grad(set_to_none=True)
            self.lr_scheduler.step()
        for key, value in loss_dict.items():
            if "loss" not in key:
                continue
            self.train_metric_wrapper.add(key, value, namespace="train")
            if source_name != "unknown":
                self.train_metric_wrapper.add(f"loss_by_source/{source_name}/{key}", value, namespace="train")

        # Per-source sampling rate, to check that the weighted sampler draws at the configured rates: for every
        # configured source, add 1.0 if it matches this batch and 0.0 otherwise, so the aggregator's `avg` equals
        # n_fires_for_this_source / n_total_batches over the log-interval window. Over a large enough window it
        # matches the normalized `train_sample_weights`. The keys are named `sample_count/`.
        if source_name != "unknown":
            _train_sets_attr = self.configs.data.train_sets
            _train_sets = list(_train_sets_attr.value if hasattr(_train_sets_attr, "value") else _train_sets_attr)
            for src in _train_sets:
                self.train_metric_wrapper.add(
                    f"sample_count/{src}",
                    1.0 if src == source_name else 0.0,
                    namespace="train",
                )
            # Defensive: source_name not in train_sets (shouldn't happen but
            # keeps the rate visible if it does; sum over buckets stays = 1).
            if source_name not in _train_sets:
                self.train_metric_wrapper.add(f"sample_count/{source_name}", 1.0, namespace="train")

        # ----------------------------------------------------------------
        # Telemetry: per-batch input-presence rates + conditional means.
        #
        # Two flavors of metric here:
        #   * `has_*_rate` (1.0 / 0.0 per batch, no gate): the WandB EMA
        #     reports the firing rate of that modality / signal over time.
        #     Catches silent loader / featurizer failures (a template
        #     store that loads as empty shows `has_templates_rate` ~0.0).
        #     Logged on EVERY batch so the rate is interpretable as an
        #     actual frequency.
        #   * `*_mean` / `n_*_mean` (gated): conditional averages given
        #     the modality fired. Tells you "when the signal is present,
        #     how rich is it" (depth, count, coverage). Necessary
        #     complement: a rate of 0.5 with mean depth 1 is very
        #     different from 0.5 with depth 100.
        #
        # All of these are cheap (one scalar per batch, no extra forward pass).
        # ----------------------------------------------------------------

        # ---- diffusion sampling stats (catches σ-sampler regressions) ----
        if "noise_level" in batch.get("pred_dict", {}):
            noise_level = batch["pred_dict"]["noise_level"]
            if torch.is_tensor(noise_level) and noise_level.numel() > 0:
                diffusion_per_sample_scale = (noise_level**2 + self.configs.sigma_data**2) / (
                    self.configs.sigma_data * noise_level
                ) ** 2
                self.train_metric_wrapper.add("noise_level_mean", noise_level.float().mean(), namespace="train")
                self.train_metric_wrapper.add(
                    "diffusion_scale_mean",
                    diffusion_per_sample_scale.float().mean(),
                    namespace="train",
                )

        # ---- token/atom shape (catches crop-config / featurizer truncation) ----
        if "token_index" in batch["input_feature_dict"]:
            self.train_metric_wrapper.add(
                "n_token_mean",
                float(batch["input_feature_dict"]["token_index"].shape[-1]),
                namespace="train",
            )
        if "atom_to_token_idx" in batch["input_feature_dict"]:
            self.train_metric_wrapper.add(
                "n_atom_mean",
                float(batch["input_feature_dict"]["atom_to_token_idx"].shape[-1]),
                namespace="train",
            )

        # ---- MSA presence + depth (would catch MSA-load silent failures) ----
        if "msa" in batch["input_feature_dict"]:
            msa_depth = float(batch["input_feature_dict"]["msa"].shape[-2])
            self.train_metric_wrapper.add("has_msa_rate", 1.0 if msa_depth > 1 else 0.0, namespace="train")
            self.train_metric_wrapper.add("n_msa_mean", msa_depth, namespace="train")
        else:
            self.train_metric_wrapper.add("has_msa_rate", 0.0, namespace="train")

        # ---- Token-templates: rate + depth + per-token coverage ----
        if "template_coords" in batch["input_feature_dict"]:
            self.train_metric_wrapper.add("has_templates_rate", 1.0, namespace="train")
            n_templates = batch["input_feature_dict"]["n_templates"]
            self.train_metric_wrapper.add("n_templates_mean", n_templates.float().mean(), namespace="train")
            # `template_coords_mask` shape: (N_template_slots, N_token).
            # `perc_res_with_template` = fraction of tokens covered by AT LEAST
            # ONE slot (after chain-isolated slot fill + 15% residue dropout).
            # Low values can reflect (a) many non-RNA/DNA tokens in the crop
            # (chain-isolated slots can't fill protein/ligand), (b) partial
            # per-chain template coverage, or (c) residue dropout.
            template_coords_mask = batch["input_feature_dict"]["template_coords_mask"]
            perc_with_template = (template_coords_mask.sum(dim=-2) > 0).float().mean()
            self.train_metric_wrapper.add("perc_res_with_template", perc_with_template, namespace="train")
            # Per-slot density: avg tokens covered per populated slot. Combined
            # with `n_templates_mean`, lets you tell "few small slots vs many
            # large slots" apart from `perc_res_with_template` alone:
            #   perc_res ≈ (mean_per_slot × n_templates) / N_token   (no overlap)
            # since chain-isolation prevents slot-overlap on the same token.
            # Divide by max(n_templates, 1) to avoid 0/0; only firing on
            # template-present batches anyway so n_templates >= 1.
            n_tok_per_slot = template_coords_mask.float().sum(dim=-1)  # (N_template,)
            n_valid_slots = (n_tok_per_slot > 0).float().sum().clamp(min=1.0)
            self.train_metric_wrapper.add(
                "n_tokens_per_template_slot_mean",
                n_tok_per_slot.sum() / n_valid_slots,
                namespace="train",
            )
        else:
            self.train_metric_wrapper.add("has_templates_rate", 0.0, namespace="train")

        # ---- Precomputed distogram (the same silent-load risk; has_templates_rate does not see it)
        # A distogram-conditioned run supplies rna_pred_distogram and never template_coords, so
        # has_templates_rate reads 0.0 while the model is conditioned. This metric tells a working
        # distogram run from one whose input failed to load.
        if "rna_pred_distogram_mask" in batch["input_feature_dict"]:
            _m = batch["input_feature_dict"]["rna_pred_distogram_mask"]
            self.train_metric_wrapper.add("has_distogram_rate", 1.0, namespace="train")
            self.train_metric_wrapper.add("n_distogram_pairs_mean", _m.float().sum() / 2.0, namespace="train")
        else:
            self.train_metric_wrapper.add("has_distogram_rate", 0.0, namespace="train")

        # ---- Atom-templates (parallel bug class; same silent-load risk) ----
        if "atom_template_coords" in batch["input_feature_dict"]:
            self.train_metric_wrapper.add("has_atom_template_rate", 1.0, namespace="train")
            if "n_atom_templates" in batch["input_feature_dict"]:
                self.train_metric_wrapper.add(
                    "n_atom_templates_mean",
                    batch["input_feature_dict"]["n_atom_templates"].float().mean(),
                    namespace="train",
                )
        else:
            self.train_metric_wrapper.add("has_atom_template_rate", 0.0, namespace="train")

        # ---- Contact-map presence (gates enable_contact + leak_contact) ----
        cm_mask = batch["input_feature_dict"].get("contact_map_mask")
        has_contact = cm_mask is not None and torch.is_tensor(cm_mask) and cm_mask.float().sum().item() > 0
        self.train_metric_wrapper.add("has_contact_rate", 1.0 if has_contact else 0.0, namespace="train")

        # ---- Chemmap 1D / 2D presence (each modality independently) ----
        p1_mask = batch["input_feature_dict"].get("profile_1D_mask")
        has_1D = (
            p1_mask is not None
            and torch.is_tensor(p1_mask)
            and p1_mask.float().sum().item() > 0
            and not batch["input_feature_dict"].get("_drop_profile_1D", False)
        )
        self.train_metric_wrapper.add("has_chemmap_1D_rate", 1.0 if has_1D else 0.0, namespace="train")

        p2_mask = batch["input_feature_dict"].get("profile_2D_mask")
        has_2D = (
            p2_mask is not None
            and torch.is_tensor(p2_mask)
            and p2_mask.float().sum().item() > 0
            and not batch["input_feature_dict"].get("_drop_profile_2D", False)
        )
        self.train_metric_wrapper.add("has_chemmap_2D_rate", 1.0 if has_2D else 0.0, namespace="train")

        # ---- GT-coords presence + missing-atom ratio ----
        # `has_gt_coords_rate` catches "all distillation" / "all chemmap-only"
        # epochs; `missing_atom_ratio` tracks per-batch GT density.
        if "coordinate_mask" in batch.get("label_dict", {}):
            coord_mask = batch["label_dict"]["coordinate_mask"]
            if torch.is_tensor(coord_mask) and coord_mask.numel() > 0:
                valid_atoms = coord_mask.float().sum()
                total_atoms = float(coord_mask.numel())
                self.train_metric_wrapper.add(
                    "missing_atom_ratio",
                    1.0 - (valid_atoms.item() / total_atoms),
                    namespace="train",
                )
                self.train_metric_wrapper.add(
                    "has_gt_coords_rate",
                    1.0 if valid_atoms.item() > 0 else 0.0,
                    namespace="train",
                )

        # ---- Distillation routing (catches sampler-weight regressions) ----
        if "is_distillation" in batch["input_feature_dict"]:
            is_distill = batch["input_feature_dict"]["is_distillation"]
            if torch.is_tensor(is_distill):
                self.train_metric_wrapper.add(
                    "is_distillation_rate",
                    is_distill.float().mean(),
                    namespace="train",
                )

        torch.cuda.empty_cache()

    def progress_bar(self, desc: str = ""):
        if DIST_WRAPPER.rank != 0:
            return
        if self.global_step % (self.configs.eval_interval * self.iters_to_accumulate) == 0 or (
            not hasattr(self, "_ipbar")
        ):
            # Start a new progress bar
            self._pbar = tqdm(
                range(
                    self.global_step % (self.iters_to_accumulate * self.configs.eval_interval),
                    self.iters_to_accumulate * self.configs.eval_interval,
                )
            )
            self._ipbar = iter(self._pbar)

        step = next(self._ipbar)
        self._pbar.set_description(
            f"[step {self.step}: {step}/{self.iters_to_accumulate * self.configs.eval_interval}] {desc}"
        )
        return

    def run(self):
        """
        Main entry for the AF3Trainer.

        This function handles the training process, evaluation, logging, and checkpoint saving.
        """
        if self.configs.eval_only or self.configs.eval_first:
            self.evaluate()
            if self.configs.eval_only:
                return
        use_ema = hasattr(self, "ema_wrapper")
        self.print(f"Using ema: {use_ema}")

        while True:
            for batch in self.train_dl:
                is_update_step = (self.global_step + 1) % self.iters_to_accumulate == 0
                is_last_step = (self.step + 1) == self.configs.max_steps
                step_need_log = (self.step + 1) % self.configs.log_interval == 0

                step_need_eval = self.configs.eval_interval > 0 and (self.step + 1) % self.configs.eval_interval == 0
                step_need_save = (
                    self.configs.checkpoint_interval > 0 and (self.step + 1) % self.configs.checkpoint_interval == 0
                )

                is_last_step &= is_update_step
                step_need_log &= is_update_step
                step_need_eval &= is_update_step
                step_need_save &= is_update_step

                batch = to_device(batch, self.device)
                self.progress_bar()
                self.train_step(batch)
                if use_ema and is_update_step:
                    self.ema_wrapper.update()
                if step_need_log or is_last_step:
                    metrics = self.train_metric_wrapper.calc()
                    self.print(f"Step {self.step} train: {metrics}")
                    last_lr = self.lr_scheduler.get_last_lr()
                    if DIST_WRAPPER.rank == 0:
                        if self.configs.use_wandb:
                            lr_dict = {"train/lr": last_lr[0]}
                            for group_i, group_lr in enumerate(last_lr):
                                lr_dict[f"train/group{group_i}_lr"] = group_lr
                            wandb.log(lr_dict, step=self.step)
                        self.print(f"Step {self.step}, lr: {last_lr}")
                    if self.configs.use_wandb and DIST_WRAPPER.rank == 0:
                        wandb.log(metrics, step=self.step)

                if step_need_save or is_last_step:
                    self.save_checkpoint()
                    if use_ema:
                        self.ema_wrapper.apply_shadow()
                        self.save_checkpoint(ema_suffix=f"_ema_{self.ema_wrapper.decay}")
                        self.ema_wrapper.restore()

                if step_need_eval or is_last_step:
                    self.evaluate()
                self.global_step += 1
                if self.global_step % self.iters_to_accumulate == 0:
                    self.step += 1
                if self.step >= self.configs.max_steps:
                    self.print(f"Finish training after {self.step} steps")
                    break
            if self.step >= self.configs.max_steps:
                break


def main():
    LOG_FORMAT = "%(asctime)s,%(msecs)-3d %(levelname)-8s [%(filename)s:%(lineno)s %(funcName)s] %(message)s"
    logging.basicConfig(
        format=LOG_FORMAT,
        level=logging.INFO,
        datefmt="%Y-%m-%d %H:%M:%S",
        filemode="w",
    )
    configs_base["triangle_attention"] = os.environ.get("TRIANGLE_ATTENTION", "cuequivariance")
    configs_base["triangle_multiplicative"] = os.environ.get("TRIANGLE_MULTIPLICATIVE", "cuequivariance")
    pop_runner_args()  # --ckpt_config / --override_ckpt_config (runner/ckpt_config.py)
    configs = {**configs_base, **{"data": data_configs}}
    configs = parse_configs(
        configs,
        parse_sys_args(),
    )
    # The CCD files before any checkpoint is read.
    require_ccd_files("train_rna.py")
    model_name = configs.model_name
    model_specfics_configs = ConfigDict(model_configs[model_name])
    # update model specific configs
    configs.update(model_specfics_configs)
    # The initial checkpoint's architecture keys (its own config) and an explicit --ckpt_config in full; the training
    # flags stay the run's (runner/ckpt_config.py).
    apply_checkpoint_config(
        configs,
        configs.load_checkpoint_path or configs.load_ema_checkpoint_path,
        RUN_ARGS["ckpt_config"],
        RUN_ARGS["override_ckpt_config"],
        arch_only=True,
    )
    require_supported_options("train_rna.py", configs)

    print(configs.run_name)
    print(configs)
    trainer = AF3Trainer(configs)
    trainer.run()


if __name__ == "__main__":
    main()
