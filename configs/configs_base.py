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

# pylint: disable=C0114,C0301
from nucleo.config.extend_types import (
    GlobalConfigValue,
    ListValue,
    RequiredValue,
    ValueMaybeNone,
)

basic_configs = {
    "project": RequiredValue(str),
    "run_name": RequiredValue(str),
    "base_dir": RequiredValue(str),
    # training
    "eval_interval": RequiredValue(int),
    "log_interval": RequiredValue(int),
    "checkpoint_interval": 500,
    "eval_first": False,  # run evaluate() before training steps
    # Fixed validation loss at every evaluate() (Trainer.fixed_val_loss; docs/evaluation.md, section 3): training
    # forward + loss on these test sets' items, RNG seeded per (target, seed), recycle count fixed. Logged only; the
    # checkpoint is selected by the evaluation TM-score.
    "fixed_val_loss": {
        "enable": True,
        "test_sets": ListValue(["eval_internal", "eval_external"]),
        "n_seeds": 4,
    },
    "iters_to_accumulate": 1,
    "eval_only": False,
    "load_checkpoint_path": "",
    "load_ema_checkpoint_path": "",
    "load_strict": False,
    "load_params_only": True,
    "skip_load_step": False,
    "skip_load_optimizer": False,
    # Load the optimizer state by parameter NAME onto a model that adds new modules (e.g. the conditioning
    # modules): the checkpoint's parameters keep their Adam moments, the new modules' parameters start fresh.
    "load_optimizer_by_name": False,
    "skip_load_scheduler": False,
    # Keys whose name contains any of these substrings are dropped from the checkpoint state dict (EMA and non-EMA)
    # before load_state_dict. With load_strict=False the matched modules keep their nn.Module.__init__ values, e.g.
    # a fresh confidence head for finetuning with train_confidence_only.
    "skip_load_keywords": [""],
    "load_step_for_scheduler": False,
    "train_confidence_only": False,
    # train_confidence_only: per training forward, the probability that the frozen pairformer_stack runs in train mode
    # (dropout on), the same switch as inference_dropout, so the confidence head also learns dropout-perturbed rollouts
    "confidence_trunk_dropout_prob": 0.0,
    "use_wandb": False,
    "wandb_id": "",
    "wandb_entity": "",  # your wandb entity; empty: wandb's default for the login
    "seed": 42,
    "deterministic": False,
    "deterministic_seed": False,
    "ema_decay": 0.999,
    "eval_ema_only": False,  # whether wandb only tracking ema checkpoint metrics
    # Inference-time dropout: keep dropout active in pairformer_stack at eval for sample diversity. Read by
    # predict_rna.py and inference_rna.py; train_rna.py ignores it.
    "inference_dropout": False,
    # train_rna.py in-training eval: seed each target's forward from (test set, target name), so with a frozen trunk
    # every eval scores the same structures (a paired curve); training RNG state is restored after the eval
    "eval_fixed_seed": False,
    "ema_mutable_param_keywords": [""],
    "model_name": "protenix_base_default_v1.0.0",  # train model name
    # Structure saving options
    "save_eval_structures": True,  # Save predicted structures during validation (RNA only)
    "save_atom_confidence": False,  # Include atom confidence in saved structure files (RNA only)
    "structure_format": "cif",  # Output format for saved structures: "pdb" or "cif"
    # Structure-dumper knobs (consumed by runner/dumper.py:DataDumper for any structure-saving inference).
    "gzip_output": False,  # gzip PDB + summary-confidence JSON on write
    "eval_metrics": True,  # Whether to compute evaluation metrics during inference (training script always computes metrics)
    "max_eval_samples": -1,  # Maximum number of samples to evaluate per test set (-1 for all)
    # Multi-checkpoint evaluation sweep
    "eval_checkpoint_dir": "",  # Directory of checkpoints to sweep (empty = single checkpoint mode)
    "eval_checkpoint_start_step": -1,  # Start step filter (-1 = no filter)
    "eval_checkpoint_end_step": -1,  # End step filter (-1 = no filter)
    "eval_checkpoint_step_interval": 1,  # Step interval filter (1 = all checkpoints)
    "eval_checkpoint_reverse": False,  # If True, evaluate newest-first
}
data_configs = {
    # Data
    "train_crop_size": 512,
    "train_max_n_token": 2048,  # Maximum sequence length for training
    "test_max_n_token": 1024,  # Maximum sequence length for validation/test (-1 means no limit)
    "train_lig_atom_rename": False,
    "train_shuffle_mols": False,
    "train_shuffle_sym_ids": False,
    "test_lig_atom_rename": False,
    "test_shuffle_mols": False,
    "test_shuffle_sym_ids": False,
}
optim_configs = {
    # Optim
    "lr": 0.0018,
    "lr_scheduler": "af3",
    "warmup_steps": 1000,
    "max_steps": RequiredValue(int),
    "min_lr_ratio": 0.1,
    "decay_every_n_steps": 10000,
    "grad_clip_norm": 10,
    # Optim - Adam
    "adam": {
        "beta1": 0.9,
        "beta2": 0.95,
        "weight_decay": 1e-8,
        "lr": GlobalConfigValue("lr"),
        "use_adamw": False,
    },
    # Optim - LRScheduler
    "af3_lr_scheduler": {
        "warmup_steps": GlobalConfigValue("warmup_steps"),
        "decay_every_n_steps": GlobalConfigValue("decay_every_n_steps"),
        "decay_factor": 0.95,
        "lr": GlobalConfigValue("lr"),
    },
}
model_configs = {
    # Model
    "c_s": 384,
    "c_z": 128,
    "c_s_inputs": 449,  # c_s_inputs == c_token + 32 + 32 + 1
    "c_atom": 128,
    "c_atompair": 16,
    "c_token": 384,
    # Number of atom-template slots (T); data.template, model.input_embedder and
    # model.diffusion_module.atom_encoder read it through GlobalConfigValue("max_atom_templates").
    "max_atom_templates": 3,
    "n_blocks": 48,
    "max_atoms_per_token": 24,  # DNA G max_atoms = 23
    "no_bins": 64,
    "sigma_data": 16.0,
    "diffusion_batch_size": 32,
    "diffusion_chunk_size": ValueMaybeNone(4),  # chunksize of diffusion_batch_size
    "blocks_per_ckpt": ValueMaybeNone(
        1
    ),  # NOTE: Number of blocks in each activation checkpoint, if None, no checkpointing is performed.
    "hidden_scale_up": False,  # whether to scale up hidden dim in pairformer and confidence head
    # switch of kernels
    "triangle_multiplicative": "cuequivariance",  # cuequivariance, torch
    "triangle_attention": "cuequivariance",  # triattention, cuequivariance, torch
    "enable_diffusion_shared_vars_cache": False,
    "enable_efficient_fusion": False,
    "enable_tf32": True,
    "find_unused_parameters": True,
    # DDP all-reduce bucket size (torch default 25 MB) and gradients as views into the buckets (no copy)
    "ddp_bucket_cap_mb": 100,
    "ddp_gradient_as_bucket_view": True,
    "dtype": "bf16",  # default training dtype: bf16
    "loss_metrics_sparse_enable": True,  # the swicth for both sparse lddt metrics and sparse bond/smooth lddt loss
    "skip_amp": {
        "sample_diffusion": True,
        # If confidence_head (below) set to True and triangle_attention set to cuequivariance,
        # RuntimeError: ERROR: Full precision FP32 backward pass for triangle attention is not
        # implemented yet! Please set torch.backends.cuda.matmul.allow_tf32=True.
        "confidence_head": False,
        "sample_diffusion_training": True,
        "loss": True,
    },
    "infer_setting": {
        "chunk_size": ValueMaybeNone(
            256
        ),  # should set to null for normal training and small dataset eval [for efficiency]
        "sample_diffusion_chunk_size": ValueMaybeNone(
            5
        ),  # should set to null for normal training and small dataset eval [for efficiency]
        "lddt_metrics_chunk_size": ValueMaybeNone(1),  # only works if loss_metrics_sparse_enable, can set as default 1
    },
    "train_noise_sampler": {
        "p_mean": -1.2,
        "p_std": 1.5,
        "sigma_data": 16.0,  # NOTE: in EDM, this is 1.0
    },
    "inference_noise_scheduler": {
        "s_max": 160.0,
        "s_min": 4e-4,
        "rho": 7,
        "sigma_data": 16.0,  # NOTE: in EDM, this is 1.0
    },
    "sample_diffusion": {
        "gamma0": 0.8,
        "gamma_min": 1.0,
        "noise_scale_lambda": 1.003,
        "step_scale_eta": 1.5,
        "N_step": 200,
        "N_sample": 5,
        "N_step_mini_rollout": 20,
        "N_sample_mini_rollout": 1,
    },
    "model": {
        "N_model_seed": 1,  # for inference
        # Protenix v1.0.0's value.
        "N_cycle": 10,
        "condition_embedding_drop_rate": 0.0,
        "confidence_embedding_drop_rate": 0.0,
        "input_embedder": {
            "c_atom": GlobalConfigValue("c_atom"),
            "c_atompair": GlobalConfigValue("c_atompair"),
            "c_token": GlobalConfigValue("c_token"),
            "max_atom_templates": GlobalConfigValue("max_atom_templates"),
        },
        "relative_position_encoding": {
            "r_max": 32,
            "s_max": 2,
            "c_z": GlobalConfigValue("c_z"),
        },
        "template_embedder": {  # RNA Template Embedder (custom; flat c_z architecture)
            "n_blocks": 2,
            "c_s": GlobalConfigValue("c_s"),
            "c_z": GlobalConfigValue("c_z"),
            "c_s_inputs": GlobalConfigValue("c_s_inputs"),
            "dropout_1D": 0.15,
            "dropout_2D": 0.15,
            "dropout_3D": 0.15,
            "explicit_dropout_1D": 0.5,  # training only
            "explicit_dropout_2D": 0.5,
            "n_bins_1D": 8,
            "bin_start_1D": 0.0,
            "bin_end_1D": 1.0,
            "n_bins_2D": 8,
            "bin_start_2D": -5.0,
            "bin_end_2D": 5.0,
            "pairformer_dropout": 0.15,
            "dropout_contact": 0.15,
            "blocks_per_ckpt": GlobalConfigValue("blocks_per_ckpt"),
            # True: a sample with no template / chemmap / contact content adds nothing to z. False: the module returns
            # z there and the caller's `z +=` doubles it, as the CASP fleet and the specialists trained.
            "empty_returns_zero": True,  # each checkpoint's config records its own value (docs/checkpoints.md)
        },
        "contact_map_module": {
            "enable": True,  # each checkpoint's config records its own value (docs/checkpoints.md)
            "n_blocks": 4,
            "c_s": GlobalConfigValue("c_s"),
            "c_z": GlobalConfigValue("c_z"),
            "c_s_inputs": GlobalConfigValue("c_s_inputs"),
            "n_heads": 16,
            "dropout": 0.15,
            "blocks_per_ckpt": GlobalConfigValue("blocks_per_ckpt"),
        },
        "msa_module": {
            "c_m": 64,
            "c_z": GlobalConfigValue("c_z"),
            "c_s_inputs": GlobalConfigValue("c_s_inputs"),
            "n_blocks": 4,
            "msa_dropout": 0.15,
            "pair_dropout": 0.25,
            "blocks_per_ckpt": GlobalConfigValue("blocks_per_ckpt"),
            "hidden_scale_up": GlobalConfigValue("hidden_scale_up"),
            "msa_chunk_size": ValueMaybeNone(2048),
            "msa_max_size": 16384,
        },
        "pairformer": {
            "n_blocks": GlobalConfigValue("n_blocks"),
            "c_z": GlobalConfigValue("c_z"),
            "c_s": GlobalConfigValue("c_s"),
            "n_heads": 16,
            "dropout": 0.25,
            "blocks_per_ckpt": GlobalConfigValue("blocks_per_ckpt"),
            "hidden_scale_up": GlobalConfigValue("hidden_scale_up"),
        },
        "diffusion_module": {
            "use_fine_grained_checkpoint": True,
            "sigma_data": GlobalConfigValue("sigma_data"),
            "c_token": 768,
            "c_atom": GlobalConfigValue("c_atom"),
            "c_atompair": GlobalConfigValue("c_atompair"),
            "c_z": GlobalConfigValue("c_z"),
            "c_s": GlobalConfigValue("c_s"),
            "c_s_inputs": GlobalConfigValue("c_s_inputs"),
            "atom_encoder": {
                "n_blocks": 3,
                "n_heads": 4,
                "max_atom_templates": GlobalConfigValue("max_atom_templates"),
            },
            "transformer": {
                "n_blocks": 24,
                "n_heads": 16,
            },
            "atom_decoder": {
                "n_blocks": 3,
                "n_heads": 4,
            },
            "blocks_per_ckpt": GlobalConfigValue("blocks_per_ckpt"),
        },
        "confidence_head": {
            "c_z": GlobalConfigValue("c_z"),
            "c_s": GlobalConfigValue("c_s"),
            "c_s_inputs": GlobalConfigValue("c_s_inputs"),
            "n_blocks": 4,
            "max_atoms_per_token": GlobalConfigValue("max_atoms_per_token"),
            "pairformer_dropout": 0.0,
            "blocks_per_ckpt": GlobalConfigValue("blocks_per_ckpt"),
            "hidden_scale_up": GlobalConfigValue("hidden_scale_up"),
            "distance_bin_start": 3.25,
            "distance_bin_end": 52.0,
            "distance_bin_step": 1.25,
            "stop_gradient": True,
        },
        "distogram_head": {
            "c_z": GlobalConfigValue("c_z"),
            "no_bins": GlobalConfigValue("no_bins"),
        },
        "chemical_mapping_head": {
            "n_blocks": 4,
            "c_s": GlobalConfigValue("c_s"),
            "c_z": GlobalConfigValue("c_z"),
            "c_s_inputs": GlobalConfigValue("c_s_inputs"),
            "max_atoms_per_token": 20,
            "pairformer_dropout": 0.15,
            "blocks_per_ckpt": GlobalConfigValue("blocks_per_ckpt"),
            "distance_bin_start": 3.25,
            "distance_bin_end": 52.0,
            "distance_bin_step": 1.25,
            "stop_gradient": False,
            "mlp_hidden": 256,
            "c_out_1D": 10,
            "c_out_2D": 7,
            # The head reads s_inputs and the predicted coordinates (Supplementary Algorithm 5); in training, the
            # least-noised denoised sample.
            "distance_dropout": 0.15,
        },
    },
}
perm_configs = {
    # Chain and Atom Permutation
    "chain_permutation": {
        "train": {
            "mini_rollout": True,
            "diffusion_sample": False,
        },
        "test": {
            "diffusion_sample": True,
        },
        "configs": {
            "use_center_rmsd": False,
            "find_gt_anchor_first": False,
            "accept_it_as_it_is": False,
        },
    },
    "atom_permutation": {
        "train": {
            "mini_rollout": True,
            "diffusion_sample": False,
        },
        "test": {
            "diffusion_sample": True,
        },
        "global_align_wo_symmetric_atom": False,
    },
}
loss_configs = {
    "loss": {
        "diffusion_lddt_chunk_size": ValueMaybeNone(1),
        "diffusion_bond_chunk_size": ValueMaybeNone(1),
        "diffusion_chunk_size_outer": ValueMaybeNone(-1),
        "diffusion_sparse_loss_enable": GlobalConfigValue("loss_metrics_sparse_enable"),
        "diffusion_lddt_loss_dense": True,  # only set true in initial training for training speed
        "resolution": {"min": 0.1, "max": 4.0},
        "weight": {
            "alpha_confidence": 1e-4,
            "alpha_pae": 1.0,
            "alpha_except_pae": 1.0,
            "alpha_diffusion": 4.0,
            "alpha_distogram": 3e-2,
            "alpha_bond": 1.0,
            "smooth_lddt": 0.0,
            "chemical_mapping_1D": 0.5,
            "chemical_mapping_2D": 0.1,
        },
        "plddt": {
            "min_bin": 0,
            "max_bin": 1.0,
            "no_bins": 50,
            "normalize": True,
            "eps": 1e-6,
        },
        "pde": {
            "min_bin": 0,
            "max_bin": 32,
            "no_bins": 64,
            "eps": 1e-6,
        },
        "resolved": {
            "eps": 1e-6,
        },
        "pae": {
            "min_bin": 0,
            "max_bin": 32,
            "no_bins": 64,
            "eps": 1e-6,
        },
        "diffusion": {
            "mse": {
                "weight_mse": 1 / 3,
                "weight_dna": 5.0,
                "weight_rna": 5.0,
                "weight_ligand": 10.0,
                "eps": 1e-6,
            },
            "bond": {
                "eps": 1e-6,
            },
            "smooth_lddt": {
                "eps": 1e-6,
            },
        },
        "distogram": {
            "min_bin": 2.3125,
            "max_bin": 21.6875,
            "no_bins": 64,
            "eps": 1e-6,
        },
        "chemical_mapping_2D": {
            "diagonal_mask_width": 4,
        },
    },
    "metrics": {
        # Per-entity-type metric breakdown. True: lDDT / RMSD / clash are also computed on the RNA-only, DNA-only,
        # protein-only and (where present) ligand-only subsets of every eval sample. Cheap (tensor ops).
        "per_entity_metrics": True,
        # tmscore_casp: the benchmark's TM-score (benchmark/scoring score_tm: reference-normalised, all chains under
        # the benchmark's correspondence, sequence-dependent), keys tmscore_casp/rna/*.
        "tmscore_casp": True,
        "lddt": {
            "eps": 1e-6,
        },
        "rmsd": {
            "eps": 1e-10,
            "allowing_reflection": False,
        },
        "complex_ranker_keys": ListValue(["plddt", "gpde", "ptm"]),  # <metric>/<bucket>/<key>.rank1
        "clash": {
            "af3_clash_threshold": 1.1,
            "vdw_clash_threshold": 0.75,
            # Graded clash metric (nucleo/metrics/clash_metrics.py). Eval only; logged from _evaluate() with lDDT / RMSD.
            "compute_clash_metrics": True,
            "vdw_thresholds": ListValue([0.75, 0.60]),
            "distance_thresholds": ListValue([1.1, 1.5]),
            "top_k_worst": 20,
            # chunk_size > 0 forces row-chunked streaming (peak mem O(chunk*N)
            # instead of O(N^2)). 0 = auto: activates chunking when any chain
            # exceeds auto_chunk_threshold atoms. Set <=0 on auto_chunk_threshold
            # to disable auto-chunking entirely.
            "chunk_size": 1024,
            "auto_chunk_threshold": 4096,
        },
    },
}

configs = {
    **basic_configs,
    **data_configs,
    **optim_configs,
    **model_configs,
    **perm_configs,
    **loss_configs,
}
