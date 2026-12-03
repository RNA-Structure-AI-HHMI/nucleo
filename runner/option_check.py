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

"""Start-up check of option values this code does not support.

A few options take a fixed set of values. The model and the relax code refuse any other value where they use it,
which in predict_rna.py is inside the per-target error handling: the run would end with exit status 0 and no
structure. The runners call require_supported_options() once their configs are resolved (command line, model type,
checkpoint config), before a checkpoint is loaded or a target is read: an unsupported value stops the run with one
message, exit status 2. fleet_predict.py runs the same check on every member's flags before it starts the first one.
"""

import sys
from typing import Any, Callable, Mapping, Optional

# Dotted config key -> the values it takes. A key a runner's config does not have (postprocess.* outside
# predict_rna.py) is skipped.
SUPPORTED_VALUES = {
    "data.template.atom_template_inject_mode": ("input", "both"),  # nucleo/model/nucleo.py
    "triangle_attention": ("cuequivariance", "triattention", "torch"),  # nucleo/model/triangular/layers.py
    "postprocess.recipe": ("none", "openmm"),  # runner/postprocess.py RECIPES
    "postprocess.model_family": ("v1", "auto"),  # runner/postprocess.py OPENMM_ITER_BY_FAMILY
}


def _config_value(configs: Any, key: str) -> Optional[Any]:
    node = configs
    for part in key.split("."):
        if not hasattr(node, "keys") or part not in node:
            return None
        node = node[part]
    return node


def unsupported_options(value_of: Callable[[str], Optional[Any]]) -> list:
    """One message per key of SUPPORTED_VALUES whose value (value_of(key); None = not set) is not supported."""
    out = []
    for key, supported in SUPPORTED_VALUES.items():
        value = value_of(key)
        if value is not None and str(value) not in supported:
            out.append(f"--{key} {value!r} is not supported: use {' or '.join(supported)}")
    return out


def require_supported_options(runner: str, configs: Any) -> None:
    """Stop the process (exit 2) with one message when a resolved config holds an unsupported option value."""
    problems = unsupported_options(lambda key: _config_value(configs, key))
    if problems:
        print(f"[options] {runner}: nothing was run.\n  " + "\n  ".join(problems), file=sys.stderr, flush=True)
        raise SystemExit(2)


def require_supported_flags(runner: str, member: str, flags: Mapping[str, Any]) -> None:
    """The same check on a flat {dotted key: value} mapping: the flags one fleet member will run with."""
    problems = unsupported_options(flags.get)
    if problems:
        print(
            f"[options] {runner}: member {member}: nothing was run.\n  " + "\n  ".join(problems),
            file=sys.stderr,
            flush=True,
        )
        raise SystemExit(2)
