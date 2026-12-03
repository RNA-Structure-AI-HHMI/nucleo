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

"""Conditioning inputs: what a user or the training loader tells the model beyond the sequence.

One module per input (token-level templates, contacts, atom-level templates, distance maps), over three shared types:
QueryTokens (the query's tokens), TemplateSlots (token-level template positions) and ConditioningSpec (the
`conditioning` block of an input). build_conditioning turns one block into model features.
"""

from nucleo.data.conditioning.build import build_conditioning
from nucleo.data.conditioning.slots import MAX_TEMPLATE_SLOTS, TemplateSlots, interleave
from nucleo.data.conditioning.spec import AtomTemplateSource, ConditioningSpec, ContactPair
from nucleo.data.conditioning.tokens import QueryTokens, chain_letter

__all__ = [
    "MAX_TEMPLATE_SLOTS",
    "AtomTemplateSource",
    "ConditioningSpec",
    "ContactPair",
    "QueryTokens",
    "TemplateSlots",
    "build_conditioning",
    "chain_letter",
    "interleave",
]
