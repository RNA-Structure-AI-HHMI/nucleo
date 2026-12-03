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

# Model configs for inference and training, applied after the command line.
# Names follow Protenix: protenix_{model_size}_{features}_{version}.

"""
| Model name                      | Note                                                        |
|---------------------------------|-------------------------------------------------------------|
| `protenix_base_default_v1.0.0`  | base model with RNA MSA and templates; the Nucleo default   |
| `protenix_base_20250630_v1.0.0` | the same settings (the Protenix base with the 2025-06-30 wwPDB cutoff) |
"""

model_configs = {
    "protenix_base_default_v1.0.0": {
        "model": {
            "N_cycle": 10,
            "template_embedder": {
                "n_blocks": 2,
            },
        },
        "sample_diffusion": {
            "N_step": 200,
        },  # the default inference setting for base model
    },
    "protenix_base_20250630_v1.0.0": {
        "model": {
            "N_cycle": 10,
            "template_embedder": {
                "n_blocks": 2,
            },
        },
        "sample_diffusion": {
            "N_step": 200,
        },  # the default inference setting for base model
    },
}
