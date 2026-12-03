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

"""The fleet route of the structure evals: a fleet card through fleet_predict.py (evals/scoring/pipeline.py does the
rest: expected, score, aggregate, the result files).

  tasks    one fleet_predict.py job per target of the eval's part whose input folder exists: the part's
           `fleet_inputs`/<target>/input.json, with the per-chain MSAs and template CSVs beside it (fleet_predict.py
           reads them through INPUT_MSA_DIR / INPUT_TEMPLATES_DIR), the card's fleet spec, its seeds and n_sample and
           the protocol's fleet_predict args. Each attempt writes a new folder, <run_dir>/<part>/<target>/attempt_<n>/
           (a retry never overwrites an earlier attempt): <member id>/<name>/seed_<s>/predictions/<name>_sample_<k>.cif
           with each structure's confidence JSON beside it. A target without an input folder is skipped
           (missing_inputs(); `plan` lists them, expected.json records them as `no_input`)
  collect  every sample of every member of each target's used attempt (of its attempt folders, the one with the most
           structures, the latest on a tie); `member` is the member's release name (PDB-1 ... Distilled-3); `shipped`
           is the fleet's ship rule (each member's top raw-pLDDT structure, then the five by pLDDT)
"""

import glob
import re
import shlex
from pathlib import Path

from evals.lib import lsf
from evals.lib.util import repo_path, resolve, sha256_file

SAMPLE = re.compile(r"_sample_(\d+)\.cif$")


def input_dir(pc, target):
    """The target's input folder; an unset NUCLEO_DATA_ROOT stops here (util.resolve)."""
    return Path(resolve(pc["fleet_inputs"])) / target


def missing_inputs(ctx):
    """The eval's targets without a fleet input folder."""
    from evals.scoring.pipeline import target_ids

    _, pc = ctx.protocol.part(ctx.eval_name)
    return [t for t in target_ids(ctx) if not (input_dir(pc, t) / "input.json").is_file()]


def tasks(card, protocol, ctx):
    """The GPU tasks of a fleet card: one fleet_predict.py run per target that has an input folder."""
    from evals.scoring.pipeline import refs, target_ids

    refs(ctx)  # integrity before any GPU work
    part, pc = protocol.part(ctx.eval_name)
    route, fp = ctx.route(), protocol["fleet_predict"]
    spec = card.spec_path()
    out = []
    for t in target_ids(ctx):
        d = input_dir(pc, t)
        js = d / "input.json"
        if not js.is_file():
            continue
        argv = [
            "python",
            *card.fleet_predict_args(spec, js, route["seeds"], route["n_sample"], shlex.split(fp["args"])),
        ]
        o = ctx.run_dir / part / t
        env = {
            **(fp.get("env") or {}),
            "OUTPUT_DIR": "{attempt_dir}",
            "INPUT_MSA_DIR": str(d),
            "INPUT_TEMPLATES_DIR": str(d),
        }
        out.append(
            lsf.Task(
                f"{part}_{t}", part, argv, str(o / "_task"), env=env, inputs={str(js): sha256_file(js)}, attempts=str(o)
            )
        )
    return out


def attempt_cifs(card, base, seeds):
    """[(member release name, seed, cif)] of the used attempt under a target's folder: of its attempt_<n> folders, the
    one with the most structures, the latest on a tie."""
    names = {sid: m["model_name"] for sid, m in card.fleet_members().items()}
    best = []
    for a in lsf.attempt_dirs(base):
        found = [
            (name, seed, cif)
            for sid, name in names.items()
            for seed in seeds
            for cif in sorted(glob.glob(str(a / sid / "*" / f"seed_{seed}" / "predictions" / "*_sample_*.cif")))
            if SAMPLE.search(cif)
        ]
        if len(found) >= len(best):
            best = found
    return best


def task_outputs(card, protocol, ctx):
    """{task id: [(target, member, seed, cif)]} of every target with a run folder."""
    from evals.scoring.pipeline import target_ids

    part, _ = protocol.part(ctx.eval_name)
    seeds = ctx.route()["seeds"]
    return {
        f"{part}_{t}": [(t, name, seed, cif) for name, seed, cif in attempt_cifs(card, ctx.run_dir / part / t, seeds)]
        for t in target_ids(ctx)
        if (ctx.run_dir / part / t).is_dir()
    }


def weights_ok(card):
    """[(member, problem)] of the fleet's release files: present and of the card's sha256 (the CPU preflight)."""
    bad = []
    for name, m in card.raw["members"].items():
        p = repo_path(m["weights"]["path"])
        if not p.is_file():
            bad.append((name, f"{p} missing"))
        elif sha256_file(p) != m["weights"]["sha256"]:
            bad.append((name, f"{p} differs from the card's sha256"))
    return bad
