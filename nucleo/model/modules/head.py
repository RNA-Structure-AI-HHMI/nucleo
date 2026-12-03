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

"""Output heads: the distogram head (AF3) and the chemical mapping head (Supplementary Algorithm 5)."""

import torch
import torch.nn as nn
from typing import Optional, Union

from nucleo.model.modules.primitives import Linear
from nucleo.model.modules.pairformer import PairformerStack
from nucleo.model.triangular.layers import LayerNorm
from nucleo.model.utils import one_hot


# Adapted From openfold.model.heads
class DistogramHead(nn.Module):
    """Implements Algorithm 1 [Line17] in AF3
    Computes a distogram probability distribution.
    For use in computation of distogram loss, subsection 1.9.8 (AF2)
    """

    def __init__(self, c_z: int = 128, no_bins: int = 64) -> None:
        """
        Args:
            c_z (int, optional): hidden dim [for pair embedding]. Defaults to 128.
            no_bins (int, optional): Number of distogram bins. Defaults to 64.
        """
        super(DistogramHead, self).__init__()

        self.c_z = c_z
        self.no_bins = no_bins

        self.linear = Linear(in_features=self.c_z, out_features=self.no_bins, initializer="zeros")

    def forward(self, z: torch.Tensor) -> torch.Tensor:  # [*, N, N, C_z]
        """
        Args:
            z (torch.Tensor): pair embedding
                [*, N_token, N_token, C_z]

        Returns:
            torch.Tensor: distogram probability distribution
                [*, N_token, N_token, no_bins]
        """
        # [*, N, N, no_bins]
        logits = self.linear(z)
        logits = logits + logits.transpose(-2, -3)
        return logits


class ChemicalMappingHead(nn.Module):
    """
    The chemical mapping head (Supplementary Algorithm 5): 1D and 2D reactivity profiles from each predicted structure.

    It embeds the distances between the representative atoms of a predicted structure as the confidence head does (AF3
    Algorithm 31), adds the sequence terms of s_inputs, and runs its own Pairformer stack from a zero single track. The
    1D head reads the layer-normed single track with the masked mean of the pair track over j (sigmoid, [0, 1]); the 2D
    head reads the layer-normed pair track (5 tanh, [-5, 5]). The head reads neither the trunk single nor the trunk
    pair representation.
    """

    def __init__(
        self,
        n_blocks: int = 2,
        c_s: int = 384,
        c_z: int = 128,
        c_s_inputs: int = 449,
        max_atoms_per_token: int = 20,
        pairformer_dropout: float = 0.0,
        blocks_per_ckpt: Optional[int] = None,
        distance_bin_start: float = 3.25,
        distance_bin_end: float = 52.0,
        distance_bin_step: float = 1.25,
        stop_gradient: bool = False,
        mlp_hidden: int = 256,
        c_out_1D: int = 10,
        c_out_2D: int = 7,
        distance_dropout: float = 0.0,
    ) -> None:
        """
        Args:
            n_blocks (int): Number of pairformer blocks. Defaults to 2.
            c_s (int): Single embedding dimension. Defaults to 384.
            c_z (int): Pair embedding dimension. Defaults to 128.
            c_s_inputs (int): Input single embedding dimension. Defaults to 449.
            max_atoms_per_token (int): Maximum atoms per token. Defaults to 20.
            pairformer_dropout (float): Dropout rate for pairformer. Defaults to 0.0.
            blocks_per_ckpt (Optional[int]): Blocks per checkpoint for gradient checkpointing.
            distance_bin_start (float): Start of distance bins. Defaults to 3.25.
            distance_bin_end (float): End of distance bins. Defaults to 52.0.
            distance_bin_step (float): Step size for distance bins. Defaults to 1.25.
            stop_gradient (bool): Whether to stop gradients. Defaults to False.
            mlp_hidden (int): Hidden dimension for final MLP. Defaults to 256.
            c_out_1D (int): Output dimension for 1D predictions. Defaults to 10.
            c_out_2D (int): Output dimension for 2D predictions. Defaults to 7.
            distance_dropout (float): Dropout rate for distance features from predicted coords. Defaults to 0.0.

        The head reads s_inputs and the predicted coordinates only. The defaults are not the trained values: the
        model configuration sets them (configs/configs_base.py, with each checkpoint's config on top: four blocks,
        dropout 0.15).
        """
        super(ChemicalMappingHead, self).__init__()

        self.n_blocks = n_blocks
        self.c_s = c_s
        self.c_z = c_z
        self.c_s_inputs = c_s_inputs
        self.stop_gradient = stop_gradient
        self.mlp_hidden = mlp_hidden
        self.c_out_1D = c_out_1D
        self.c_out_2D = c_out_2D

        # Distance binning parameters
        self.distance_bin_start = distance_bin_start
        self.distance_bin_end = distance_bin_end
        self.distance_bin_step = distance_bin_step

        # Calculate distance bins
        self.lower_bins = torch.arange(distance_bin_start, distance_bin_end, distance_bin_step)
        self.upper_bins = self.lower_bins + distance_bin_step
        self.n_distance_bins = len(self.lower_bins)

        # Not used in forward; kept so the checkpoints' tensor names load.
        self.input_strunk_ln = LayerNorm(self.c_s)

        # Linear layers for combining s_inputs with pair features
        self.linear_no_bias_s1 = Linear(in_features=self.c_s_inputs, out_features=self.c_z, bias=False)
        self.linear_no_bias_s2 = Linear(in_features=self.c_s_inputs, out_features=self.c_z, bias=False)

        # Distance embedding layers
        self.linear_no_bias_d = Linear(in_features=self.n_distance_bins, out_features=self.c_z, bias=False)
        self.linear_no_bias_d_wo_onehot = Linear(in_features=1, out_features=self.c_z, bias=False)

        # Dropout on the distance features (following RnaTemplateEmbedder pattern)
        self.distance_dropout = nn.Dropout(distance_dropout)

        # Pairformer stack for processing combined features
        self.pairformer_stack = PairformerStack(
            n_blocks=n_blocks,
            c_s=c_s,
            c_z=c_z,
            dropout=pairformer_dropout,
            blocks_per_ckpt=blocks_per_ckpt,
        )

        # Final 1D prediction layers
        self.profile_1D_ln = LayerNorm(self.c_s)
        self.combiner_2D_to_1D = Linear(
            in_features=self.c_s + self.c_z,  # single + pooled pair features
            out_features=self.mlp_hidden,
        )
        self.profile_1D_mlp = nn.Sequential(
            Linear(self.mlp_hidden, self.mlp_hidden),
            nn.ReLU(),
            Linear(self.mlp_hidden, self.c_out_1D),
        )

        # Final 2D prediction layers
        self.profile_2D_ln = LayerNorm(self.c_z)
        self.profile_2D_mlp = nn.Sequential(
            Linear(self.c_z, self.mlp_hidden),
            nn.ReLU(),
            Linear(self.mlp_hidden, self.c_out_2D),
        )

        # Initialize weights for the bounded outputs ([0, 1] in 1D, [-5, 5] in 2D)
        self._initialize_for_bounded_output()

    def _initialize_for_bounded_output(self):
        """
        Initialize the final output layer to produce
        - 1D values in [0, 1] range.
        - 2D values in [-5, 5] range.

        Strategy:
        1D: Initialize final layer with small weights so sigmoid(output) ≈ 0.5 initially
            - This provides a reasonable starting point for reactivity prediction
            - Avoids saturation at sigmoid extremes during early training

        2D: Initialize final layer with small weights so tanh(output) ≈ 0 initially
            - After scaling by 5.0, this gives initial predictions centered at 0
            - Provides good starting point for 2D chemical mapping in [-5, 5] range
            - Avoids saturation at tanh extremes during early training
        """
        with torch.no_grad():
            # Initialize 1D prediction layer
            final_layer_1D = self.profile_1D_mlp[-1]

            # Initialize with small weights (Xavier normal scaled down)
            # This makes pre-sigmoid values close to 0, so sigmoid(0) = 0.5
            nn.init.xavier_normal_(final_layer_1D.weight, gain=0.1)

            # Initialize bias to 0 (so sigmoid(0) = 0.5 as starting point)
            nn.init.zeros_(final_layer_1D.bias)

            # Initialize 2D prediction layer
            final_layer_2D = self.profile_2D_mlp[-1]

            # Initialize with small weights (Xavier normal scaled down)
            # This makes pre-tanh values close to 0, so 5.0 * tanh(0) = 0
            nn.init.xavier_normal_(final_layer_2D.weight, gain=0.1)

            # Initialize bias to 0 (so 5.0 * tanh(0) = 0 as starting point)
            nn.init.zeros_(final_layer_2D.bias)

    def _single_sample_forward(
        self,
        s_single: torch.Tensor,
        z_pair: torch.Tensor,
        pair_mask: torch.Tensor,
        x_pred_rep_coords: torch.Tensor,
        triangle_multiplicative: str = "torch",
        triangle_attention: str = "torch",
        inplace_safe: bool = False,
        chunk_size: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Run the chemical mapping head for a single sample's coordinates.

        Args:
            s_single (torch.Tensor): single features (shared across samples)
                [..., N_tokens, c_s]
            z_pair (torch.Tensor): pair features before distance embedding (shared across samples)
                [..., N_tokens, N_tokens, c_z]
            pair_mask (torch.Tensor): pair mask
                [..., N_token, N_token]
            x_pred_rep_coords (torch.Tensor): representative atom coordinates for one sample
                [..., N_tokens, 3]
            triangle_multiplicative (str): Triangle multiplicative attention type.
            triangle_attention (str): Triangle attention type.
            inplace_safe (bool): Whether to use inplace operations.
            chunk_size (Optional[int]): Chunk size for memory efficiency.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: (profile_1D_pred, profile_2D_pred)
                - profile_1D_pred: [..., N_token, c_out_1D]
                - profile_2D_pred: [..., N_token, N_token, c_out_2D]
        """
        # Add distance information to pair features
        with torch.amp.autocast("cuda", enabled=False):
            x_pred_rep_coords = x_pred_rep_coords.to(torch.float32)
            distance_pred = torch.cdist(x_pred_rep_coords, x_pred_rep_coords)

        # Move distance bins to the correct device
        if self.lower_bins.device != distance_pred.device:
            self.lower_bins = self.lower_bins.to(distance_pred.device)
            self.upper_bins = self.upper_bins.to(distance_pred.device)

        # Compute distance embeddings
        d_onehot = self.linear_no_bias_d(
            one_hot(
                x=distance_pred,
                lower_bins=self.lower_bins,
                upper_bins=self.upper_bins,
            )
        )
        d_raw = self.linear_no_bias_d_wo_onehot(distance_pred.unsqueeze(dim=-1))

        # Apply distance dropout (following RnaTemplateEmbedder pattern)
        d_combined = self.distance_dropout(d_onehot + d_raw)

        if inplace_safe:
            z_pair += d_combined
        else:
            z_pair = z_pair + d_combined

        # Process through pairformer stack
        s_single, z_pair = self.pairformer_stack(
            s_single,
            z_pair,
            pair_mask,
            triangle_multiplicative=triangle_multiplicative,
            triangle_attention=triangle_attention,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
        )

        # Upcast to float32 for final predictions
        s_single = s_single.to(torch.float32)
        z_pair = z_pair.to(torch.float32)

        # Pool pair features for each residue (mean over second dimension, masked)
        if pair_mask is not None:
            mask = pair_mask.float()
            z_pooled = (z_pair * mask.unsqueeze(-1)).sum(dim=-2) / (mask.sum(dim=-1, keepdim=True) + 1e-6)
        else:
            z_pooled = z_pair.mean(dim=-2)

        # Combine single and pooled pair features
        s_normalized = self.profile_1D_ln(s_single)
        combined_features = torch.cat([s_normalized, z_pooled], dim=-1)

        # Pass through feature combiner and final MLP
        s_combined = self.combiner_2D_to_1D(combined_features)
        profile_1D_logits = self.profile_1D_mlp(s_combined)

        # Apply sigmoid to ensure output is in [0, 1] range for reactivity
        profile_1D_pred = torch.sigmoid(profile_1D_logits)

        # Predict 2D chemical mapping profile
        profile_2D_logits = self.profile_2D_mlp(self.profile_2D_ln(z_pair))
        # Ensure output is in [-5, 5] range
        profile_2D_pred = 5.0 * torch.tanh(profile_2D_logits)

        return profile_1D_pred, profile_2D_pred

    def forward(
        self,
        input_feature_dict: dict[str, Union[torch.Tensor, int, float, dict]],
        s_inputs: torch.Tensor,
        s_trunk: torch.Tensor,
        z_trunk: torch.Tensor,
        pair_mask: torch.Tensor,
        x_pred_coords: torch.Tensor,
        triangle_multiplicative: str = "torch",
        triangle_attention: str = "torch",
        inplace_safe: bool = False,
        chunk_size: Optional[int] = None,
        noise_level: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Supplementary Algorithm 5, lines 1-10.

        Args:
            input_feature_dict: Dictionary containing input features (reads distogram_rep_atom_mask, the
                representative atom of each token as in AF3 Algorithm 31).
            s_inputs (torch.Tensor): single embedding from InputFeatureEmbedder
                [..., N_tokens, c_s_inputs]
            s_trunk (torch.Tensor): used for its shape only (the head starts its single track at zero)
                [..., N_tokens, c_s]
            z_trunk (torch.Tensor): not read; kept in the signature of the call site
                [..., N_tokens, N_tokens, c_z]
            pair_mask (torch.Tensor): pair mask
                [..., N_token, N_token]
            x_pred_coords (torch.Tensor): predicted coordinates
                [..., N_sample, N_atoms, 3]
            triangle_multiplicative (str): Triangle multiplicative attention type.
            triangle_attention (str): Triangle attention type.
            inplace_safe (bool): Whether to use inplace operations.
            chunk_size (Optional[int]): Chunk size for memory efficiency.
            noise_level (Optional[torch.Tensor]): Per-sample noise level sigma,
                shape [..., N_sample]. Only consulted during training: picks
                argmin(sigma) instead of sample 0, so the supervised sample
                is the cleanest of the batch (most informative distance map
                for chemmap). Pass None where sigma isn't defined (inference).

        Returns:
            tuple[torch.Tensor, torch.Tensor]: (profile_1D_pred, profile_2D_pred)
                - profile_1D_pred: [..., N_sample, N_token, c_out_1D]
                - profile_2D_pred: [..., N_sample, N_token, N_token, c_out_2D]
                In training the sample dimension holds one structure, the least-noised one (noise_level.argmin).
        """

        if self.stop_gradient:
            s_inputs = s_inputs.detach()

        # Single features start at zero (shared across samples); s_trunk gives the shape only.
        s_single = torch.zeros_like(s_trunk)

        # Initialize pair features with single feature projections (shared across samples)
        z_pair_base = self.linear_no_bias_s1(s_inputs)[..., None, :, :] + self.linear_no_bias_s2(s_inputs)[..., None, :]

        # Get representative atom coordinates for ALL samples
        x_rep_atom_mask = input_feature_dict["distogram_rep_atom_mask"].bool()
        x_pred_rep_coords = x_pred_coords[..., x_rep_atom_mask, :]  # [..., N_sample, N_token, 3]
        N_sample = x_pred_rep_coords.size(-3)

        # During training, collapse to one sample so the chemmap loss
        # supervises one structure -> one profile (x_denoised samples differ in
        # structure across noise levels, so averaging them against one
        # ground-truth profile is inconsistent): the sample with the smallest
        # noise level, or sample 0 without noise_level or with N_sample == 1.
        if self.training:
            if noise_level is not None and N_sample > 1:
                sample_indices = [int(noise_level.argmin(dim=-1).item())]
            else:
                sample_indices = [0]
        else:
            sample_indices = list(range(N_sample))

        # Loop over selected samples (following ConfidenceHead pattern)
        profile_1D_preds = []
        profile_2D_preds = []
        for i in sample_indices:
            profile_1D_pred, profile_2D_pred = self._single_sample_forward(
                s_single=s_single.clone() if inplace_safe else s_single,
                z_pair=z_pair_base.clone() if inplace_safe else z_pair_base,
                pair_mask=pair_mask,
                x_pred_rep_coords=x_pred_rep_coords[..., i, :, :],
                triangle_multiplicative=triangle_multiplicative,
                triangle_attention=triangle_attention,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
            )
            profile_1D_preds.append(profile_1D_pred)
            profile_2D_preds.append(profile_2D_pred)

        # Stack along sample dimension
        profile_1D_preds = torch.stack(profile_1D_preds, dim=-3)  # [..., n_used, N_token, c_out_1D]
        profile_2D_preds = torch.stack(profile_2D_preds, dim=-4)  # [..., n_used, N_token, N_token, c_out_2D]

        return profile_1D_preds, profile_2D_preds
