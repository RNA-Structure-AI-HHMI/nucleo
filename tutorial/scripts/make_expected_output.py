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

"""Write tutorial/expected_output/<archetype>/MANIFEST.md from a real run of the tutorial (measured, not estimated).

For every archetype and variant under tutorial/outputs/, reads the run's top_5_by_plddt/manifest.tsv and scores the
five kept predictions against the example's groundtruth.cif with benchmark/scoring (the CASP16-validated scorer).
Reports top-1 pLDDT, the TM-score and stereochecked lDDT of the top-1 prediction, and the best TM-score of the five.

Usage (after `bash tutorial/scripts/run_tutorial.sh <archetype> <variant>` for the variants you want; CPU is enough):
    python tutorial/scripts/make_expected_output.py [--gpu "NVIDIA H200 (...)"] [--walltimes <tsv: archetype variant seconds>]
"""
import argparse
import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "benchmark"))
from scoring.score import score_pair  # noqa: E402

TUT = REPO / "tutorial"
VARIANTS = ("msa_off_tpl_off", "msa_on_tpl_off", "msa_off_tpl_on", "msa_on_tpl_on")
CKPT = "nucleo_post_casp"


def metric(rec, name):
    for k, mv in rec.metric_items():
        if k == name and isinstance(mv.value, float):
            return mv.value
    return None


def score_variant(arch, variant):
    """Scores of one archetype and variant: top-1 pLDDT, top-1 TM-score and lDDT, best TM-score of the
    five; None when the variant was not run."""
    out = TUT / "outputs" / arch / variant
    manifests = sorted(out.glob("*/top_5_by_plddt/manifest.tsv"))
    if not manifests:
        return None
    rows = list(csv.DictReader(open(manifests[0]), delimiter="\t"))
    gt = TUT / "examples" / arch / "groundtruth.cif"
    scored = []
    for r in rows:
        rec = score_pair(r["cif"], str(gt))
        scored.append((float(r["plddt"]), metric(rec, "tm"), metric(rec, "lddt_ost")))
    top = scored[0]
    return {"plddt": top[0], "tm": top[1], "lddt": top[2], "best_tm": max(s[1] for s in scored if s[1] is not None)}


def fmt(v, d=3):
    return "n/a" if v is None else f"{v:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="NVIDIA L4", help="the GPU and software the run used, as the MANIFEST states it")
    ap.add_argument("--walltimes", help="TSV: archetype, variant, seconds (optional)")
    a = ap.parse_args()
    wall = {}
    if a.walltimes:
        for r in csv.reader(open(a.walltimes), delimiter="\t"):
            wall[(r[0], r[1])] = int(r[2])
    for arch_dir in sorted((TUT / "examples").iterdir()):
        arch = arch_dir.name
        lines = [f"# {arch}: expected output", "",
                 f"Measured on one {a.gpu}.", "",
                 f"Checkpoint `{CKPT}` (the tutorial default), seed 101, 5 samples, `bash tutorial/scripts/run_tutorial.sh`;",
                 "the wall time includes loading the checkpoint. Scores against `groundtruth.cif` with `benchmark/scoring`;",
                 "\"top-1\" = the highest-pLDDT prediction. Your numbers will differ: diffusion sampling is not",
                 "bit-reproducible across runs or GPU types (README of this folder).", "",
                 "| Variant | Top-1 pLDDT | Top-1 TM-score | Top-1 lDDT | Best TM of 5 | Wall time |", "|---|---|---|---|---|---|"]
        any_row = False
        for v in VARIANTS:
            s = score_variant(arch, v)
            if s is None:
                continue
            any_row = True
            w = wall.get((arch, v))
            lines.append(f"| `{v}` | {fmt(s['plddt'], 1)} | {fmt(s['tm'])} | {fmt(s['lddt'])} | {fmt(s['best_tm'])} | "
                         f"{'n/a' if w is None else f'{w // 60} min {w % 60} s'} |")
        if not any_row:
            print(f"{arch}: no outputs, manifest left as is")
            continue
        dst = TUT / "expected_output" / arch / "MANIFEST.md"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text("\n".join(lines) + "\n")
        print(f"wrote {dst}")


if __name__ == "__main__":
    main()
