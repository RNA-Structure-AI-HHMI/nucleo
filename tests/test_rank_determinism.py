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

"""Two CLI / seeding checks:

* runner/rank_predictions.py seeds its per-checkpoint "random" pick with an offset derived from the checkpoint id
  without `hash()`, which PYTHONHASHSEED salts, so the pick is reproducible across processes.
* the runner/postprocess.py CLI accepts --recipe openmm, the documented CASP default.
"""

import subprocess
import sys

# --- seed offset ------------------------------------------------------------------

from runner.rank_predictions import _deterministic_seed_offset


def test_seed_offset_is_deterministic_across_invocations():
    """The helper returns the same seed offset in every process, whatever PYTHONHASHSEED is."""
    code = (
        "from runner.rank_predictions import _deterministic_seed_offset; "
        "print(_deterministic_seed_offset('seed1234'))"
    )
    out1 = subprocess.check_output([sys.executable, "-c", code]).decode().strip()
    out2 = subprocess.check_output([sys.executable, "-c", code]).decode().strip()
    assert out1 == out2, f"non-deterministic across processes: {out1!r} vs {out2!r}"


def test_seed_offset_in_uint32_range():
    """Caller does `random_seed + offset` and feeds to np.random.default_rng,
    which accepts up to 2**64. Cap at 32 bits is a safe sub-range."""
    for s in ["", "a", "9zcc__1", "very_long_target_id_with_underscores_42"]:
        v = _deterministic_seed_offset(s)
        assert 0 <= v < 2**32, f"out of range for {s!r}: {v}"


def test_seed_offset_distinguishes_different_inputs():
    seen = {_deterministic_seed_offset(f"target_{i}") for i in range(1000)}
    assert len(seen) > 950, "too many collisions for unrelated cids"


# --- postprocess --recipe ------------------------------------------------------

POSTPROCESS_MOD = "runner.postprocess"


def _argparse_choices_for_recipe():
    """--recipe's accepted choices, read from the source of _cli (calling _cli() would parse sys.argv)."""
    import importlib

    mod = importlib.import_module(POSTPROCESS_MOD)
    import inspect

    src = inspect.getsource(mod._cli)
    # the line that adds --recipe
    for line in src.splitlines():
        if "--recipe" in line and "choices=" in line:
            # eval-extract the list literal between '[' and ']'
            start = line.index("[")
            end = line.index("]") + 1
            return eval(line[start:end])
    # Multi-line form: walk a few lines.
    lines = src.splitlines()
    for i, line in enumerate(lines):
        if "--recipe" in line:
            block = "\n".join(lines[i : i + 5])
            start = block.index("[")
            end = block.index("]") + 1
            return eval(block[start:end])
    raise AssertionError("could not find --recipe choices in _cli source")


def test_cli_recipe_accepts_openmm():
    """--recipe openmm is the CASP default; the CLI must accept it."""
    choices = _argparse_choices_for_recipe()
    assert "openmm" in choices, f"--recipe rejects 'openmm'; choices={choices}"


def test_cli_recipe_has_no_arena_choices():
    """Arena is not a user-facing recipe; --recipe none stays."""
    choices = _argparse_choices_for_recipe()
    assert "none" in choices, f"--recipe lost 'none'; choices={choices}"
    assert not [c for c in choices if "arena" in c], f"--recipe still offers Arena; choices={choices}"
