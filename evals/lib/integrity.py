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

"""Post-run checks; a failure voids the run (fix and rerun), it never counts against the candidate.

  counts     exactly n_sample structures, of distinct samples, for every (part, target, member, seed) that the run's
             expected.json (written at submit, before any GPU work) asks for, none unexpected; a target the run had no
             input for was declared there and is not counted;
  structure  each structure file and its confidence JSON have the sha256 collect recorded (a later attempt did not
             overwrite them), no NaN coordinate, finite pLDDT and B-factors, and the confidence JSON's pLDDT equals the
             mean B-factor of the structure it is paired with (the dumper writes atom pLDDT into the B column), within
             0.5; a mismatch is a file / JSON mis-pairing;
  tasks      every GPU task's last attempt ran to exit 0 (lsf.element_status);
  gpu        every GPU task logged its GPU: under LSF the GPU of its part's queue in this run, under the local
             executor one GPU type per part.
structures: DataFrame with columns part, target, member, seed, sample, model (CIF path), optional model_sha256 /
json_sha256 (checked when present) and json (default: the dumper's `_summary_confidence_sample_` sibling).
"""

import json
import math
from collections import Counter
from pathlib import Path

from evals.lib.lsf import GPU_LINE
from evals.lib.util import sha256_file

TOL = 0.5


def confidence_json(model):
    p = Path(model)
    return str(p.with_name(p.stem.replace("_sample_", "_summary_confidence_sample_") + ".json"))


def counts(structures, want):
    """want: {(part, target, member, seed): n_sample}. Problems as strings."""
    members = structures.member.fillna("") if "member" in structures.columns else [""] * len(structures)
    keys = list(zip(structures.part, structures.target, members, structures.seed.astype(int)))
    got, samples = Counter(keys), {}
    for k, s in zip(keys, structures["sample"].astype(int)):
        samples.setdefault(k, set()).add(s)

    def name(p, t, m, s):
        return f"{p}/{t}{'/' + m if m else ''}/seed {s}"

    bad = [f"{name(*k)}: {got.get(k, 0)} structures (want {n})" for k, n in sorted(want.items()) if got.get(k, 0) != n]
    bad += [
        f"{name(*k)}: {got[k]} structures of {len(samples[k])} distinct samples"
        for k in sorted(got)
        if k in want and len(samples[k]) != got[k]
    ]
    return bad + [f"{name(*k)}: unexpected ({n})" for k, n in sorted(got.items()) if k not in want]


def written_b(model, b):
    """The B-factors as written. gemmi reads a non-numeric B as 50.0, so a CIF's column is taken from the file; `b` (read
    through gemmi) for other formats."""
    import gemmi

    if Path(model).suffix.lower() not in (".cif", ".mmcif"):
        return b
    out = []
    for v in gemmi.cif.read(str(model))[0].find_values("_atom_site.B_iso_or_equiv"):
        try:
            out.append(float(v))
        except ValueError:  # ? or .
            out.append(math.nan)
    return out


def check_structure(model, json_path=None, tol=TOL, model_sha256=None, json_sha256=None):
    """(problem or None, mean B, JSON pLDDT) for one structure file."""
    import gemmi

    js = json_path or confidence_json(model)
    for f, want in ((model, model_sha256), (js, json_sha256)):
        if want and (not Path(f).is_file() or sha256_file(f) != want):
            return (
                f"{Path(f).name} differs from the sha256 collect recorded: run --stage collect and score again",
                None,
                None,
            )
    st = gemmi.read_structure(str(model))
    xyz, b = [], []
    for a in (a for ch in st[0] for res in ch for a in res):
        xyz += [a.pos.x, a.pos.y, a.pos.z]
        b.append(a.b_iso)
    if not b:
        return "no atoms", None, None
    if any(math.isnan(v) for v in xyz):
        return "NaN coordinates", None, None
    mean_b = sum(b) / len(b)
    plddt = float(json.loads(Path(js).read_text())["plddt"])
    if not math.isfinite(plddt) or not all(
        math.isfinite(v) for v in written_b(model, b)
    ):  # NaN would pass the check below
        return f"non-finite pLDDT or B-factor (JSON pLDDT {plddt}, mean B {mean_b})", mean_b, plddt
    if abs(plddt - mean_b) >= tol:
        return f"JSON pLDDT {plddt:.2f} != mean B {mean_b:.2f}", mean_b, plddt
    return None, mean_b, plddt


def structures_ok(structures, tol=TOL):
    """The problems of a structures table, one line per structure that fails check_structure(); empty when
    every structure passes."""
    n = len(structures)
    col = {
        c: (list(structures[c]) if c in structures.columns else [None] * n)
        for c in ("json", "model_sha256", "json_sha256")
    }
    out = []
    for model, js, ms, jss in zip(structures.model, col["json"], col["model_sha256"], col["json_sha256"]):
        why = check_structure(model, js, tol, ms, jss)[0]
        if why:
            out.append(f"{model}: {why}")
    return out


def gpu_census(log_dir, part_of_task, expected_gpu=None):
    """part_of_task: {task id: part}; expected_gpu: {part: nvidia-smi name} (LSF), or None (the local executor: one GPU
    type per part). (census {"part | gpu": n}, problems)."""
    census, problems, seen = Counter(), [], set()
    for log in sorted(Path(log_dir).glob("*.out")):
        for line in log.read_text(errors="replace").splitlines():
            m = GPU_LINE.match(line)
            if not m or m.group(1) not in part_of_task:
                continue
            task, gpu = m.group(1), m.group(2)
            part = part_of_task[task]
            seen.add(task)
            census[(part, gpu)] += 1
            if expected_gpu is not None and gpu != expected_gpu[part]:
                problems.append(f"{log.name}: task {task} ran on {gpu!r}, the run's queue has {expected_gpu[part]!r}")
    if expected_gpu is None:
        for part in sorted(set(part_of_task.values())):
            kinds = sorted({g for (p, g) in census if p == part})
            if len(kinds) > 1:
                problems.append(f"part {part}: tasks ran on {kinds}; a run uses one GPU type per part")
    problems += [f"task {t}: no job log" for t in sorted(set(part_of_task) - seen)]
    return {f"{p} | {g}": n for (p, g), n in sorted(census.items())}, problems


def tasks_ok(tasks_files):
    """Problems of the GPU tasks whose last attempt did not run to exit 0 (no provenance.json, a refusal, a non-zero
    exit)."""
    from evals.lib.lsf import element_status

    return [f"{Path(tf).stem}[{i}]: {why}" for tf in tasks_files for i, why in sorted(element_status(tf).items())]


def run(structures, want, log_dir, part_of_task, expected_gpu=None, tasks_files=()):
    """All checks; {ok, problems, census, n_structures}. want: counts()'s {(part, target, member, seed): n_sample}."""
    problems = counts(structures, want) + structures_ok(structures) + tasks_ok(tasks_files)
    census, gp = gpu_census(log_dir, part_of_task, expected_gpu)
    problems += gp
    return {"ok": not problems, "n_structures": len(structures), "census": census, "problems": problems}
