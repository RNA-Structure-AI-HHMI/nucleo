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

"""Exception base for the training loader's data contracts (imported by nucleo/data/pipeline/dataset.py and
nucleo/data/per_chain_template_featurizer.py)."""


class DataContractError(RuntimeError):
    """A data contract of the loader broke: a code, config or data bug, never a bad sample. BaseSingleDataset.__getitem__
    re-raises it instead of resampling under random_sample_if_failed, so the run stops rather than training on a sample
    set that silently skips the affected entries. Subclasses: StripInvariantError (dataset.py), TemplateGTColumnsError
    (per_chain_template_featurizer.py)."""
