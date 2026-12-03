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

"""The contact map module (Supplementary Algorithm 4).

Per cycle the trunk runs the RNA template module, the MSA module, this module and the Pairformer stack (Supplementary
Algorithm 1, lines 10-16). The module has its own weights and a four-block Pairformer stack, and returns residual
updates whose final projections are zero-initialised, so a checkpoint without the module is reproduced exactly at
step 0. The trunk skips it when the input holds no contact map.
"""

from typing import Any, Optional

import torch
import torch.nn as nn

from nucleo.model.modules.pairformer import PairformerStack
from nucleo.model.modules.primitives import LinearNoBias
from nucleo.model.triangular.layers import LayerNorm


class ContactMapModule(nn.Module):
    """The contact map module (Supplementary Algorithm 4): contacts -> its own Pairformer stack -> updates of z and s.

    Each pair carries e_ij = (in contact, far apart, in between, value, mask) from contact_map (+w in contact, -w far
    apart, 0 in between) and contact_map_mask (0 where the pair is unknown). The stack reads LayerNorm(s) and
    LinearNoBias(LayerNorm(z)) + the sequence terms + LinearNoBias(e_ij); both outputs pass a layer norm and a
    zero-initialised projection. The single update trains the stack's single track, since s never feeds z inside a
    Pairformer block.
    """

    def __init__(
        self,
        n_blocks: int = 4,
        c_s: int = 384,
        c_z: int = 128,
        c_s_inputs: int = 449,
        n_heads: int = 16,
        dropout: float = 0.15,
        blocks_per_ckpt: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.lin_contact = LinearNoBias(5, c_z)
        self.ln_z_in = LayerNorm(c_z)  # Linear(LayerNorm(z))
        self.lin_z_in = LinearNoBias(c_z, c_z)
        self.lin_s1 = LinearNoBias(c_s_inputs, c_z)
        self.lin_s2 = LinearNoBias(c_s_inputs, c_z)
        self.ln_s = LayerNorm(c_s)
        self.pairformer_stack = PairformerStack(
            n_blocks=n_blocks, n_heads=n_heads, c_z=c_z, c_s=c_s, dropout=dropout, blocks_per_ckpt=blocks_per_ckpt
        )
        self.ln_z_out = LayerNorm(c_z)
        self.final_z = LinearNoBias(c_z, c_z, initializer="zeros")
        self.ln_s_out = LayerNorm(c_s)
        self.final_s = LinearNoBias(c_s, c_s, initializer="zeros")

    @staticmethod
    def has_input(input_feature_dict: dict[str, Any]) -> bool:
        """True when the input holds a contact map with at least one known pair (Supplementary Algorithm 1, line 12)."""
        m = input_feature_dict.get("contact_map_mask")
        return input_feature_dict.get("contact_map") is not None and m is not None and bool((m > 0).any())

    def forward(
        self,
        input_feature_dict,
        s_inputs,
        s,
        z,
        triangle_multiplicative="torch",
        triangle_attention="torch",
        inplace_safe=False,
        chunk_size=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Supplementary Algorithm 4, lines 1-8.

        Args:
            input_feature_dict: holds contact_map [N_token, N_token] and contact_map_mask [N_token, N_token].
            s_inputs: [N_token, c_s_inputs]; s: [N_token, c_s]; z: [N_token, N_token, c_z].

        Returns:
            (Δz [N_token, N_token, c_z], Δs [N_token, c_s]), pair update first; the caller adds both.
        """
        mask = (input_feature_dict["contact_map_mask"] > 0).to(z.dtype)
        cm = input_feature_dict["contact_map"].to(z.dtype) * mask
        feats = torch.stack([(cm > 0).to(z.dtype), (cm < 0).to(z.dtype), (cm == 0).to(z.dtype) * mask, cm, mask], -1)
        z_in = (
            self.lin_z_in(self.ln_z_in(z))
            + self.lin_s1(s_inputs)[:, None]
            + self.lin_s2(s_inputs)[None]
            + self.lin_contact(feats)
        )
        s_out, z_out = self.pairformer_stack(
            self.ln_s(s),
            z_in,
            None,
            triangle_multiplicative=triangle_multiplicative,
            triangle_attention=triangle_attention,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
        )
        return self.final_z(self.ln_z_out(z_out)), self.final_s(self.ln_s_out(s_out))
