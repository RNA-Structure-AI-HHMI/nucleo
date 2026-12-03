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

"""Input embedders of the trunk.

`InputFeatureEmbedder` is AF3 Algorithm 2 with the atom-level template embedding of Supplementary Algorithm 7 added to
its token embedding. `RelativePositionEncoding` is AF3 Algorithm 3 and `FourierEmbedding` AF3 Algorithm 22.
"""

from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from nucleo.model.modules.primitives import LinearNoBias
from nucleo.model.modules.transformer import AtomAttentionEncoder
from nucleo.model.utils import aggregate_atom_to_token
from nucleo.utils.logger import get_logger


def _memefficient_one_hot(indices: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Memory-efficient int8 one-hot for huge [N, N] index tensors.

    F.one_hot returns int64 (about 36 GiB for N=8540 and num_classes=66).
    Building the one-hot in int8 via scatter stores one byte per element; the
    later cast in generate_relp produces the same final tensor.
    """
    out_shape = indices.shape + (num_classes,)
    out = torch.zeros(out_shape, dtype=torch.int8, device=indices.device)
    out.scatter_(-1, indices.unsqueeze(-1).to(torch.int64), 1)
    return out


logger = get_logger(__name__)


class InputFeatureEmbedder(nn.Module):
    """
    Implements Algorithm 2 in AF3, plus the atom-template embedding of Supplementary Algorithm 7.

    With atom_template_coords [..., T, N_atom, 3] and atom_template_mask [..., T, N_atom] in the input, each atom's
    coordinates over the T slots pass a two-layer MLP (zeroed where no slot holds the atom), plus an embedding of its
    slot mask; the sum passes a ReLU, is averaged over each token's atoms and is added to the token embedding through
    a zero-initialised projection. Without them the module is AF3 Algorithm 2.

    Args:
        c_atom (int, optional): atom embedding dim. Defaults to 128.
        c_atompair (int, optional): atom pair embedding dim. Defaults to 16.
        c_token (int, optional): token embedding dim. Defaults to 384.
        max_atom_templates (int, optional): number of atom-template slots (T). The input projections map
            ``3*T -> c_atom`` (coords) and ``T -> c_atom`` (mask), and slot order matters: the featurizer fixes the
            slot assignment per sample. Defaults to 4; the model configuration sets T (3 for the atom template and
            contacts specialist).
    """

    def __init__(
        self,
        c_atom: int = 128,
        c_atompair: int = 16,
        c_token: int = 384,
        max_atom_templates: int = 4,
    ) -> None:
        super(InputFeatureEmbedder, self).__init__()
        self.c_atom = c_atom
        self.c_atompair = c_atompair
        self.c_token = c_token
        self.max_atom_templates = int(max_atom_templates)
        self.atom_attention_encoder = AtomAttentionEncoder(
            c_atom=c_atom,
            c_atompair=c_atompair,
            c_token=c_token,
            has_coords=False,
        )

        # Multi-slot atom-template injection. Stacks T slots' coords (3*T)
        # and masks (T) along the per-atom feature dim, projects to c_atom,
        # aggregates atom→token, and projects to c_token (Supplementary
        # Algorithm 7). Only out_proj is zero-init, so the addition is a no-op
        # until trained while inner layers receive gradient from the start.
        # With atom_template_inject_mode both the diffusion atom encoder also
        # reads the atom templates (transformer.py, prepare_cache).
        T = self.max_atom_templates
        self.atom_template_mlp = nn.Sequential(
            LinearNoBias(3 * T, c_atom),
            nn.ReLU(),
            LinearNoBias(c_atom, c_atom),
        )
        self.atom_template_mask_embed = LinearNoBias(T, c_atom)
        self.atom_template_out_proj = LinearNoBias(c_atom, c_token)
        with torch.no_grad():
            nn.init.zeros_(self.atom_template_out_proj.weight)

        # Line2
        self.input_feature = {"restype": 32, "profile": 32, "deletion_mean": 1}

    def forward(
        self,
        input_feature_dict: dict[str, Any],
        inplace_safe: bool = False,
        chunk_size: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Args:
            input_feature_dict (Dict[str, Any]): dict of input features
            inplace_safe (bool): Whether it is safe to use inplace operations. Defaults to False.
            chunk_size (Optional[int]): Chunk size for memory-efficient operations. Defaults to None.

        Returns:
            torch.Tensor: token embedding
                [..., N_token, 384 (c_token) + 32 + 32 + 1 :=449]
        """
        # Embed per-atom features.
        a, _, _, _ = self.atom_attention_encoder(
            input_feature_dict["atom_to_token_idx"],
            input_feature_dict["ref_pos"],
            input_feature_dict["ref_charge"],
            input_feature_dict["ref_mask"],
            input_feature_dict["ref_atom_name_chars"],
            input_feature_dict["ref_element"],
            input_feature_dict["d_lm"],
            input_feature_dict["v_lm"],
            input_feature_dict["pad_info"],
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
        )  # [..., N_token, c_token]

        # Supplementary Algorithm 7, lines 1-4 (both inject modes, 'input' and 'both', use it).
        atom_tmpl_coords = input_feature_dict.get("atom_template_coords")
        atom_tmpl_mask = input_feature_dict.get("atom_template_mask")
        if atom_tmpl_coords is not None and atom_tmpl_mask is not None:
            T = self.max_atom_templates
            # [..., T, N_atom, 3] -> [..., N_atom, T, 3] -> [..., N_atom, 3*T]
            coords_stacked = atom_tmpl_coords.movedim(-3, -2)
            coords_stacked = coords_stacked.reshape(*coords_stacked.shape[:-2], T * 3)
            coords_stacked = coords_stacked.to(dtype=a.dtype)
            # [..., T, N_atom] -> [..., N_atom, T]
            mask_stacked = atom_tmpl_mask.movedim(-2, -1).to(dtype=a.dtype)
            any_mask_f = (mask_stacked.sum(dim=-1, keepdim=True) > 0).to(dtype=a.dtype)
            atom_tmpl_embed = self.atom_template_mlp(coords_stacked) * any_mask_f + self.atom_template_mask_embed(
                mask_stacked
            )  # [..., N_atom, c_atom]
            atom_tmpl_token = aggregate_atom_to_token(
                F.relu(atom_tmpl_embed),
                input_feature_dict["atom_to_token_idx"],
                n_token=a.shape[-2],
                reduce="mean",
            )  # [..., N_token, c_atom]
            a = a + self.atom_template_out_proj(atom_tmpl_token)  # [..., N_token, c_token]

        # Concatenate the per-token features.
        batch_shape = input_feature_dict["restype"].shape[:-1]
        s_inputs = torch.cat(
            [a] + [input_feature_dict[name].reshape(*batch_shape, d) for name, d in self.input_feature.items()],
            dim=-1,
        )

        return s_inputs


class RelativePositionEncoding(nn.Module):
    """
    Implements Algorithm 3 in AF3

    Args:
        r_max (int, optional): Relative position indices clip value. Defaults to 32.
        s_max (int, optional): Relative chain indices clip value. Defaults to 2.
        c_z (int, optional): hidden dim [for pair embedding]. Defaults to 128.
    """

    def __init__(self, r_max: int = 32, s_max: int = 2, c_z: int = 128) -> None:
        super(RelativePositionEncoding, self).__init__()
        self.r_max = r_max
        self.s_max = s_max
        self.c_z = c_z
        self.linear_no_bias = LinearNoBias(in_features=(4 * self.r_max + 2 * self.s_max + 7), out_features=self.c_z)
        self.input_feature = {
            "asym_id": 1,
            "residue_index": 1,
            "entity_id": 1,
            "sym_id": 1,
            "token_index": 1,
        }

    def generate_relp(self, input_feature_dict: dict[str, Any]) -> dict[str, Any]:
        """asym_id, residue_index, entity_id, token_index, sym_id"""
        with torch.no_grad():
            asym_id = input_feature_dict["asym_id"]
            residue_index = input_feature_dict["residue_index"]
            entity_id = input_feature_dict["entity_id"]
            token_index = input_feature_dict["token_index"]
            sym_id = input_feature_dict["sym_id"]

            # int16 N×N masks: at N=8540 each of the three masks costs 146 MB
            # (583 MB in int64). With the del of intermediates below, this
            # bounds the RPE-prep peak for large targets.
            b_same_chain = (asym_id[..., :, None] == asym_id[..., None, :]).to(torch.int16)
            b_same_residue = (residue_index[..., :, None] == residue_index[..., None, :]).to(torch.int16)
            b_same_entity = (entity_id[..., :, None] == entity_id[..., None, :]).to(torch.int16)
            d_residue = torch.clip(
                input=residue_index[..., :, None] - residue_index[..., None, :] + self.r_max,
                min=0,
                max=2 * self.r_max,
            ).to(torch.int16) * b_same_chain + (1 - b_same_chain) * (2 * self.r_max + 1)  # [..., N_token, N_token]
            a_rel_pos = _memefficient_one_hot(d_residue, 2 * (self.r_max + 1))
            del d_residue
            _sr_mask = b_same_chain * b_same_residue
            d_token = torch.clip(
                input=token_index[..., :, None] - token_index[..., None, :] + self.r_max,
                min=0,
                max=2 * self.r_max,
            ).to(torch.int16) * _sr_mask + (1 - _sr_mask) * (2 * self.r_max + 1)  # [..., N_token, N_token]
            del _sr_mask
            a_rel_token = _memefficient_one_hot(d_token, 2 * (self.r_max + 1))
            del d_token, b_same_chain, b_same_residue
            d_chain = torch.clip(
                input=sym_id[..., :, None] - sym_id[..., None, :] + self.s_max,
                min=0,
                max=2 * self.s_max,
            ).to(torch.int16) * b_same_entity + (1 - b_same_entity) * (2 * self.s_max + 1)  # [..., N_token, N_token]
            a_rel_chain = _memefficient_one_hot(d_chain, 2 * (self.s_max + 1))
            del d_chain

            # For N > 4096, cast the components to bf16 before the cat, so
            # relp is bf16 (an fp32 relp is about 38 GiB at N=8540). RPE's
            # consumer is a linear layer under autocast. Smaller targets cat
            # the integer tensors and cast the result to fp32.
            _N_token = a_rel_pos.shape[-2]
            if _N_token > 4096:
                relp = torch.cat(
                    [
                        a_rel_pos.to(torch.bfloat16),
                        a_rel_token.to(torch.bfloat16),
                        b_same_entity[..., None].to(torch.bfloat16),
                        a_rel_chain.to(torch.bfloat16),
                    ],
                    dim=-1,
                )
            else:
                relp = torch.cat(
                    [a_rel_pos, a_rel_token, b_same_entity[..., None], a_rel_chain],
                    dim=-1,
                ).float()
            input_feature_dict["relp"] = relp
        return input_feature_dict

    def forward(self, relp_feature) -> torch.Tensor:
        """
        Args:
            asym_id / residue_index / entity_id / sym_id / token_index
                [..., N_tokens]
        Returns:
            torch.Tensor: relative position encoding
                [..., N_token, N_token, c_z]
        """
        return self.linear_no_bias(relp_feature)


class FourierEmbedding(nn.Module):
    """
    Implements Algorithm 22 in AF3

    Args:
        c (int): embedding dim.
        seed (int, optional): random seed. Defaults to 42.
    """

    def __init__(self, c: int, seed: int = 42) -> None:
        super(FourierEmbedding, self).__init__()
        self.c = c
        self.seed = seed
        generator = torch.Generator()
        generator.manual_seed(seed)
        w_value = torch.randn(size=(c,), generator=generator)
        self.w = nn.Parameter(w_value, requires_grad=False)
        b_value = torch.randn(size=(c,), generator=generator)
        self.b = nn.Parameter(b_value, requires_grad=False)

    def forward(self, t_hat_noise_level: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t_hat_noise_level (torch.Tensor): the noise level
                [..., N_sample]

        Returns:
            torch.Tensor: the output fourier embedding
                [..., N_sample, c]
        """
        return torch.cos(input=2 * torch.pi * (t_hat_noise_level.unsqueeze(dim=-1) * self.w + self.b))
