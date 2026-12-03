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

"""The RNA template module (Supplementary Algorithm 3), with its input embedding (Supplementary Algorithm 2).

`RnaTemplateEmbedder` replaces the AF3 template embedder (AF3 Algorithm 16) in the trunk (Supplementary Algorithm 1,
line 10). It builds pair features from the sequence and the 1D and 2D chemical mapping profiles, adds the binned C1'
distances of each 3D template slot, runs a two-block Pairformer stack per slot and returns the zero-initialised
projection of the slot average.
"""

from typing import Any, Optional

import torch
import torch.nn as nn

from nucleo.model.modules.pairformer import PairformerStack
from nucleo.model.modules.primitives import Linear
from nucleo.model.triangular.layers import LayerNorm
from nucleo.model.utils import one_hot
from nucleo.utils.logger import get_logger

logger = get_logger(__name__)


class RnaTemplateEmbedder(nn.Module):
    """
    The RNA template module (Supplementary Algorithm 3) and its input embedding (Supplementary Algorithm 2).

    The input embedding u_ij is the sequence term LinearNoBias(s_inputs_i) + LinearNoBias(s_inputs_j), plus the 1D
    profile (raw values, an 8-bin one-hot on [0, 1] and the mask, outer-summed over i and j) and the 2D profile (raw
    values, an 8-bin one-hot on [-5, 5] and the mask). Checkpoints without a contact map module also add the contact map
    here (enable_contact); with the module, the model turns this path off. Each 3D template slot adds the C1' distance
    in 39 bins of 1.25 A from 3.25 A, plus the raw distance, to u_ij + z; distances count only within a slot (the slot
    mask of both tokens). The module returns LinearNoBias(mean over slots of LayerNorm(Pairformer(...))), with the
    final projection zero-initialised. Without a 3D template it runs the stack once on u_ij + z.

    The constructor defaults are not the trained values: the model configuration sets them (configs/configs_base.py,
    with each checkpoint's config on top; for example dropout 0.15, whole-profile dropout 0.5 in training,
    empty_returns_zero true for Nucleo post-CASP).

    Args:
        n_blocks (int): Number of pairformer blocks for processing. Default: 2
        c_s (int): Dimension of single representation. Default: 64
        c_z (int): Dimension of pair representation. Default: 128
        c_s_inputs (int): Input dimension of single features. Default: 256
        c_profile_1D (int): Dimension of 1D chemical mapping profile features. Default: 10
        c_profile_2D (int): Dimension of 2D profile features. Default: 7
        dropout_1D (float): Feature-level dropout rate for 1D profile embeddings. Default: 0.0
        dropout_2D (float): Feature-level dropout rate for 2D profile embeddings. Default: 0.0
        dropout_3D (float): Feature-level dropout rate for 3D template features. Default: 0.0
        explicit_dropout_1D (float): Probability of dropping entire 1D profile per sample (training only). Default: 0.25
        explicit_dropout_2D (float): Probability of dropping entire 2D profile per sample (training only). Default: 0.25
        n_bins_1D (int): Number of bins for 1D profile one-hot encoding. Default: 8
        bin_start_1D (float): Lower bound of 1D binning range. Default: 0.0
        bin_end_1D (float): Upper bound of 1D binning range. Default: 1.0
        n_bins_2D (int): Number of bins for 2D profile one-hot encoding. Default: 8
        bin_start_2D (float): Lower bound of 2D binning range. Default: -5.0
        bin_end_2D (float): Upper bound of 2D binning range. Default: 5.0
        pairformer_dropout (float): Dropout rate for pairformer blocks. Default: 0.0
        blocks_per_ckpt (Optional[int]): Number of blocks per checkpoint for memory efficiency. Default: None
        distance_bin_start (float): Start of distance binning range in Angstroms. Default: 3.25
        distance_bin_end (float): End of distance binning range in Angstroms. Default: 52.0
        distance_bin_step (float): Step size for distance binning in Angstroms. Default: 1.25
        dropout_contact (float): Feature-level dropout rate for the contact embedding. Default: 0.15
        template_configs (dict): The data.template switches enable_3D, enable_2D, enable_1D and enable_contact; a
            modality whose switch is off is not read.
        empty_returns_zero (bool): Return None instead of `z` for a sample with no template, profile or contact
            content (see `_empty_output`). Default: False
    """

    def __init__(
        self,
        n_blocks: int = 2,
        c_s: int = 64,
        c_z: int = 128,
        c_s_inputs: int = 256,
        c_profile_1D: int = 10,
        c_profile_2D: int = 7,
        dropout_1D: float = 0.0,
        dropout_2D: float = 0.0,
        dropout_3D: float = 0.0,
        explicit_dropout_1D: float = 0.25,
        explicit_dropout_2D: float = 0.25,
        n_bins_1D: int = 8,
        bin_start_1D: float = 0.0,
        bin_end_1D: float = 1.0,
        n_bins_2D: int = 8,
        bin_start_2D: float = -5.0,
        bin_end_2D: float = 5.0,
        pairformer_dropout: float = 0.0,
        dropout_contact: float = 0.15,
        blocks_per_ckpt: Optional[int] = None,
        distance_bin_start: float = 3.25,
        distance_bin_end: float = 52.0,
        distance_bin_step: float = 1.25,
        template_configs: dict = None,
        empty_returns_zero: bool = False,
    ) -> None:
        super(RnaTemplateEmbedder, self).__init__()

        self.n_blocks = n_blocks
        # True: a sample with no template / chemmap / contact content returns None (the caller adds nothing) instead
        # of `z`, which the caller's `z += ...` turns into 2z (see `_empty_output`). Off by default:
        # checkpoints trained without it expect the doubling.
        self.empty_returns_zero = bool(empty_returns_zero)
        self._warned_doubling = False
        self.c_s = c_s
        self.c_z = c_z
        self.c_s_inputs = c_s_inputs
        self.c_profile_1D = c_profile_1D
        self.c_profile_2D = c_profile_2D

        self.template_configs = {
            "enable_3D": template_configs.get("enable_3D", False),
            "enable_2D": template_configs.get("enable_2D", False),
            "enable_1D": template_configs.get("enable_1D", False),
            "enable_contact": template_configs.get("enable_contact", False),
        }

        # Distance binning parameters
        self.distance_bin_start = distance_bin_start
        self.distance_bin_end = distance_bin_end
        self.distance_bin_step = distance_bin_step

        # Calculate distance bins
        self.lower_bins = torch.arange(distance_bin_start, distance_bin_end, distance_bin_step)
        self.upper_bins = self.lower_bins + distance_bin_step
        self.n_distance_bins = len(self.lower_bins)

        # Input processing layers
        self.input_s_ln = LayerNorm(self.c_s)

        # Explicit sample-level dropout rates
        self.explicit_dropout_1D = explicit_dropout_1D
        self.explicit_dropout_2D = explicit_dropout_2D

        # 1D chemical mapping profile embedding layers (raw float + binned one-hot)
        # Projects per-token 1D profiles into pair representation via outer-sum:
        #   z_init += proj_1D_i(embed)[..., :, None, :] + proj_1D_j(embed)[..., None, :, :]
        # This gives 1D features a direct gradient path to z_template (the output);
        # s is a dead end in PairformerBlock (no OuterProductMean s->z).
        self.n_bins_1D = n_bins_1D
        bin_step_1D = (bin_end_1D - bin_start_1D) / n_bins_1D
        self.lower_bins_1D = torch.arange(bin_start_1D, bin_end_1D, bin_step_1D)
        self.upper_bins_1D = self.lower_bins_1D + bin_step_1D
        # Combined 1D embedding dimension: raw + binned + mask
        c_1D_embed = self.c_profile_1D + self.c_profile_1D * n_bins_1D + self.c_profile_1D
        # Outer-sum projections: per-token -> per-pair (like linear_no_bias_s1/s2)
        self.linear_no_bias_1D_i = Linear(in_features=c_1D_embed, out_features=self.c_z, bias=False)
        self.linear_no_bias_1D_j = Linear(in_features=c_1D_embed, out_features=self.c_z, bias=False)
        self.dropout_1D = nn.Dropout(dropout_1D)

        # 2D chemical mapping profile embedding layers (raw float + binned one-hot)
        self.linear_no_bias_2D = Linear(in_features=self.c_profile_2D, out_features=self.c_z, bias=False)
        self.n_bins_2D = n_bins_2D
        bin_step_2D = (bin_end_2D - bin_start_2D) / n_bins_2D
        self.lower_bins_2D = torch.arange(bin_start_2D, bin_end_2D, bin_step_2D)
        self.upper_bins_2D = self.lower_bins_2D + bin_step_2D
        self.linear_no_bias_2D_binned = Linear(
            in_features=self.c_profile_2D * n_bins_2D, out_features=self.c_z, bias=False
        )
        self.linear_no_bias_2D_mask = Linear(in_features=self.c_profile_2D, out_features=self.c_z, bias=False)
        self.dropout_2D = nn.Dropout(dropout_2D)

        # Contact map embedding layers (binary contact → pair features)
        self.linear_no_bias_contact = Linear(in_features=1, out_features=self.c_z, bias=False)
        self.linear_no_bias_contact_mask = Linear(in_features=1, out_features=self.c_z, bias=False)
        self.dropout_contact = nn.Dropout(dropout_contact)

        # Linear layers for combining s_inputs with pair features
        self.linear_no_bias_s1 = Linear(in_features=self.c_s_inputs, out_features=self.c_z, bias=False)
        self.linear_no_bias_s2 = Linear(in_features=self.c_s_inputs, out_features=self.c_z, bias=False)

        # Distance embedding layers
        self.linear_no_bias_d = Linear(in_features=self.n_distance_bins, out_features=self.c_z, bias=False)
        self.linear_no_bias_d_wo_onehot = Linear(in_features=1, out_features=self.c_z, bias=False)
        self.dropout_3D = nn.Dropout(dropout_3D)

        # Pairformer stack for processing combined features
        self.pairformer_stack = PairformerStack(
            n_blocks=n_blocks,
            c_s=c_s,
            c_z=c_z,
            dropout=pairformer_dropout,
            blocks_per_ckpt=blocks_per_ckpt,
        )

        # LayerNorm after Pairformer stack per template
        self.layernorm_z = LayerNorm(self.c_z)

        # Final linear after averaging templates
        self.final_linear_no_bias = Linear(in_features=self.c_z, out_features=self.c_z, bias=False)
        # Zero-initialize only the final output projection so the pretrained
        # model is unaffected initially (template embedder output = 0).
        # 1D, 2D, and contact embedding layers keep default init: they
        # project into z_init which flows through the pairformer to z_template,
        # giving them a direct gradient path. The final_linear_no_bias
        # bootstraps: step 1 learns final_linear, step 2+ gradients flow
        # to inner layers.
        with torch.no_grad():
            nn.init.zeros_(self.final_linear_no_bias.weight)

    def _empty_output(self, z: torch.Tensor) -> Optional[torch.Tensor]:
        """Output for a sample with no template / chemmap / contact content: None with empty_returns_zero, else `z`,
        which the caller's `z += ...` doubles. A templated run without a template hit doubles as the CASP fleet and the
        specialists did in training; with enable_3D False the doubling means another channel was left on, which is
        warned once."""
        if self.empty_returns_zero:
            return None
        if not self._warned_doubling and not self.template_configs["enable_3D"]:
            self._warned_doubling = True
            logger.warning(
                "Template embedder: --data.template.enable_3D is False but enable_2D, enable_1D or enable_contact is on, "
                "so the embedder ran on empty input and model.template_embedder.empty_returns_zero False doubles the "
                "pair representation (z += z). fleet_predict.py passes all four False for a template-free member only "
                "where the checkpoint config does not pin the switch (a config-less checkpoint); a pinned switch "
                "keeps the config's value. A checkpoint trained with empty_returns_zero true (Nucleo post-CASP) needs "
                "--model.template_embedder.empty_returns_zero true. Logged once."
            )
        return z

    def forward(
        self,
        input_feature_dict: dict[str, Any],
        s_inputs: torch.Tensor,
        s: torch.Tensor,
        z: torch.Tensor,
        pair_mask: torch.Tensor,
        triangle_multiplicative: str = "torch",
        triangle_attention: str = "torch",
        inplace_safe: bool = False,
        chunk_size: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Supplementary Algorithm 3. Its input embedding, Supplementary Algorithm 2, is the first part of this method: it
        builds z_init (u_ij) from s_inputs and the 1D and 2D profiles, and ends where z_template is allocated. The
        template loop below it is Supplementary Algorithm 3, lines 6-21.

        Args:
            input_feature_dict (dict[str, Any]): Dictionary containing template features:
                - 'n_templates' (int): Number of template structures
                - 'template_coords' (torch.Tensor): Template 3D coordinates [..., n_templates, N_token, 3]
                - 'template_coords_mask' (torch.Tensor): Coordinate validity mask [..., n_templates, N_token]
                - 'profile_1D' (torch.Tensor, optional): 1D chemical mapping profile [..., N_token, c_profile_1D]
                - 'profile_2D' (torch.Tensor, optional): 2D chemical mapping profile
                  [..., N_token, N_token, c_profile_2D]
                - 'rna_pred_distogram', 'rna_pred_distogram_mask', 'rna_pred_expdist' (optional): a precomputed
                  distance map per slot (nucleo.data.conditioning.distogram), read in place of the slot coordinates
            s_inputs (torch.Tensor): Input single representations [..., N_token, c_s_inputs]
            s (torch.Tensor): Processed single representations [..., N_token, c_s]
            z (torch.Tensor): Input pair representations [..., N_token, N_token, c_z]
            pair_mask (torch.Tensor): Pair validity mask [..., N_token, N_token]
            triangle_multiplicative (str): Triangle multiplicative method. Defaults to "torch".
            triangle_attention (str): Triangle attention method. Defaults to "torch".
            inplace_safe (bool): Enable in-place operations for memory efficiency
            chunk_size (Optional[int]): Chunk size for memory-efficient processing

        Returns:
            torch.Tensor: The pair update [..., N_token, N_token, c_z] that the caller adds to z; `z` itself or None
            when the sample has no content (see `_empty_output`).
        """
        if self.n_blocks < 1:
            return self._empty_output(z)

        if (
            self.template_configs["enable_3D"] == False
            and self.template_configs["enable_2D"] == False
            and self.template_configs["enable_1D"] == False
            and self.template_configs["enable_contact"] == False
        ):
            return self._empty_output(z)

        # Initialize single features
        s = self.input_s_ln(torch.clamp(s, min=-512, max=512))

        # --- 1D profile processing ---
        use_1D = (
            self.template_configs["enable_1D"] == True
            and "profile_1D" in input_feature_dict
            and input_feature_dict.get("profile_1D_mask", None) is not None
            and input_feature_dict["profile_1D_mask"].sum() > 0
            and not input_feature_dict.get("_drop_profile_1D", False)
        )

        # Initialize pair features with single feature projections
        z_init = self.linear_no_bias_s1(s_inputs)[..., None, :, :] + self.linear_no_bias_s2(s_inputs)[..., None, :]
        # Add 1D profile features to z_init via outer-sum (per-token -> per-pair).
        # Projecting into z (not s) is required: s is a dead end in PairformerBlock.
        if use_1D:
            profile = input_feature_dict["profile_1D"]  # [..., N_token, c_profile_1D]
            mask = input_feature_dict["profile_1D_mask"].float()  # [..., N_token, c_profile_1D]
            profile = profile * mask

            # Move 1D bins to correct device if needed
            if self.lower_bins_1D.device != profile.device:
                self.lower_bins_1D = self.lower_bins_1D.to(profile.device)
                self.upper_bins_1D = self.upper_bins_1D.to(profile.device)

            # Binned one-hot: [..., N_token, c_profile_1D] -> [..., N_token, c_profile_1D * n_bins]
            profile_binned = one_hot(profile, self.lower_bins_1D, self.upper_bins_1D)
            profile_binned = profile_binned.flatten(-2, -1)

            # Concatenate raw + binned + mask into single per-token embedding
            profile_1D_embed = torch.cat([profile, profile_binned, mask], dim=-1)

            # Outer-sum: per-token embedding -> per-pair features added to z_init.
            # Under inplace_safe, use += to avoid holding old_z_init + delta + new_z_init
            # (3× pair-rep at N=8540 ≈ 52 GiB).
            _tpl_delta = self.dropout_1D(
                self.linear_no_bias_1D_i(profile_1D_embed)[..., :, None, :]
                + self.linear_no_bias_1D_j(profile_1D_embed)[..., None, :, :]
            )
            if inplace_safe:
                z_init += _tpl_delta
            else:
                z_init = z_init + _tpl_delta
            del _tpl_delta

        # --- 2D profile processing ---
        use_2D = (
            self.template_configs["enable_2D"] == True
            and "profile_2D" in input_feature_dict
            and input_feature_dict.get("profile_2D_mask", None) is not None
            and input_feature_dict["profile_2D_mask"].sum() > 0
            and not input_feature_dict.get("_drop_profile_2D", False)
        )
        if use_2D:
            profile_2D = input_feature_dict["profile_2D"]  # [..., N_token, N_token, c_profile_2D]
            mask_2D = input_feature_dict["profile_2D_mask"].float()  # [..., N_token, N_token, c_profile_2D]
            profile_2D = profile_2D * mask_2D

            # Move 2D bins to correct device if needed
            if self.lower_bins_2D.device != profile_2D.device:
                self.lower_bins_2D = self.lower_bins_2D.to(profile_2D.device)
                self.upper_bins_2D = self.upper_bins_2D.to(profile_2D.device)

            # Binned one-hot path: [..., N, N, c_profile_2D] -> [..., N, N, c_profile_2D * n_bins]
            profile_2D_binned = one_hot(profile_2D, self.lower_bins_2D, self.upper_bins_2D)
            profile_2D_binned = profile_2D_binned.flatten(-2, -1)

            # Raw float + binned one-hot + mask embedding, then feature dropout.
            # In-place add under inplace_safe for memory efficiency.
            _tpl_delta = self.dropout_2D(
                self.linear_no_bias_2D(profile_2D)
                + self.linear_no_bias_2D_binned(profile_2D_binned)
                + self.linear_no_bias_2D_mask(mask_2D)
            )
            if inplace_safe:
                z_init += _tpl_delta
            else:
                z_init = z_init + _tpl_delta
            del _tpl_delta

        # --- Contact map processing ---
        use_contact = (
            self.template_configs["enable_contact"] == True
            and "contact_map" in input_feature_dict
            and input_feature_dict.get("contact_map_mask", None) is not None
            and input_feature_dict["contact_map_mask"].sum() > 0
        )
        if use_contact:
            contact = input_feature_dict["contact_map"].float().unsqueeze(-1)  # [..., N, N, 1]
            contact_mask = input_feature_dict["contact_map_mask"].float().unsqueeze(-1)  # [..., N, N, 1]
            contact = contact * contact_mask
            _tpl_delta = self.dropout_contact(
                self.linear_no_bias_contact(contact) + self.linear_no_bias_contact_mask(contact_mask)
            )
            if inplace_safe:
                z_init += _tpl_delta
            else:
                z_init = z_init + _tpl_delta
            del _tpl_delta

        # Initialize z_template to accumulate results
        z_template = torch.zeros_like(z_init)

        if (
            self.template_configs["enable_3D"] == True
            and "n_templates" in input_feature_dict
            and input_feature_dict["n_templates"] > 0
        ):
            # Two 3D-template sources, both reduced to a per-pair distogram and a
            # scalar distance that feed linear_no_bias_d / _wo_onehot:
            #  (a) coords -> cdist -> one-hot distogram (the token-template path).
            #  (b) a precomputed soft distogram (`rna_pred_distogram`), with
            #      `rna_pred_expdist` as the scalar-distance channel. The model reads
            #      only the distogram of the coordinates, so a soft distogram takes
            #      the place of the one-hot.
            n_templates = input_feature_dict["n_templates"]
            # rna_pred_distogram: a precomputed distance map (nucleo.data.conditioning.distogram), read in place of
            # the slot coordinates.
            use_dgram_input = "rna_pred_distogram" in input_feature_dict
            if not use_dgram_input:
                template_coords = input_feature_dict["template_coords"]  # [..., n_templates, N_token, 3]
                template_coords_mask = input_feature_dict["template_coords_mask"]  # [..., n_templates, N_token]

            # Process each 3D template individually
            for idx in range(n_templates):
                # Start with initial pair features
                z_pair = z_init + z

                # Build per-pair distogram (_dgram), scalar distance (distance_pred),
                # and pair mask (_mask) from whichever source is active.
                with torch.amp.autocast("cuda", enabled=False):
                    if use_dgram_input:
                        _dgram = input_feature_dict["rna_pred_distogram"][..., idx, :, :, :].to(
                            torch.float32
                        )  # [..., N, N, n_bins]
                        _mask = input_feature_dict["rna_pred_distogram_mask"][..., idx, :, :].to(
                            torch.float32
                        )  # [..., N, N]
                        distance_pred = input_feature_dict["rna_pred_expdist"][..., idx, :, :].to(torch.float32) * _mask
                    else:
                        _template_coords = template_coords[..., idx, :, :].to(torch.float32)
                        _mask = (
                            template_coords_mask[..., idx, :][..., :, None]
                            * template_coords_mask[..., idx, :][..., None, :]
                        )
                        distance_pred = torch.cdist(_template_coords, _template_coords)
                        distance_pred = distance_pred * _mask

                # Move distance bins to the correct device
                if self.lower_bins.device != distance_pred.device:
                    self.lower_bins = self.lower_bins.to(distance_pred.device)
                    self.upper_bins = self.upper_bins.to(distance_pred.device)

                # one-hot the cdist distances (coords path) or use the soft distogram directly.
                if not use_dgram_input:
                    _dgram = one_hot(
                        x=distance_pred,
                        lower_bins=self.lower_bins,
                        upper_bins=self.upper_bins,
                    )

                if inplace_safe:
                    z_pair += self.linear_no_bias_d(_dgram * _mask[..., None])
                    z_pair += self.linear_no_bias_d_wo_onehot(distance_pred.unsqueeze(dim=-1)) * _mask[..., None]
                else:
                    z_pair = z_pair + self.linear_no_bias_d(_dgram * _mask[..., None])
                    z_pair = (
                        z_pair + self.linear_no_bias_d_wo_onehot(distance_pred.unsqueeze(dim=-1)) * _mask[..., None]
                    )

                # Apply dropout to 3D features
                z_pair = self.dropout_3D(z_pair)

                # Process through pairformer stack
                _, z_pair = self.pairformer_stack(
                    s,
                    z_pair,
                    pair_mask,
                    triangle_multiplicative=triangle_multiplicative,
                    triangle_attention=triangle_attention,
                    inplace_safe=inplace_safe,
                    chunk_size=chunk_size,
                )
                z_pair = self.layernorm_z(z_pair)

                # Accumulate results
                z_template += z_pair

            # Average over templates
            z_template = z_template / n_templates

        else:
            # If no 3D templates are available, but 1D/2D features are used
            # run pairformer stack on initial features only
            if use_1D or use_2D or use_contact:
                z_pair = z_init + z
                _, z_pair = self.pairformer_stack(
                    s,
                    z_pair,
                    pair_mask,
                    triangle_multiplicative=triangle_multiplicative,
                    triangle_attention=triangle_attention,
                    inplace_safe=inplace_safe,
                    chunk_size=chunk_size,
                )
                z_template = self.layernorm_z(z_pair)
            else:
                # No 1D/2D/3D template content: `_empty_output` returns z (the caller doubles it) or None.
                # For N > 4096 the caller skips the module on such a sample.
                return self._empty_output(z)

        # Final linear transformation
        z_template = self.final_linear_no_bias(z_template)
        return z_template
