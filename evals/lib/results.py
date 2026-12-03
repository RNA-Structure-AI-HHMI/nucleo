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

"""Self-describing run folders: every run dir holds a RESULTS_README.md that describes each file and each column of
its tables (readme()). A column nobody documents is written "(undocumented)", and a test refuses that.

  tsv_text(df)       a table's canonical text (floats at full precision)
  write_exports()    {name: DataFrame | str | bytes} into a folder
"""

import io
import re
from pathlib import Path

import pandas as pd

FILES = {
    "run.json": "the run's registration: eval sha, protocol sha256, the code (git HEAD and whether the tree had "
    "changes), the card, the executor, the LSF queues, template source, inputs",
    "expected.json": "the structures the run must produce, written at submit before any GPU work: per GPU task its "
    "targets, members and seeds (n_sample each); no_input = targets the route had no input for "
    "(target: reason), no_reference = targets predicted but never scored",
    "preflight.json": "the CPU preflight's checks (weights hash, the release file's step and EMA, strict load of "
    "both runner paths); ok = all passed",
    "structures.tsv": "every structure of each task's used attempt (a fleet target's attempt_<n>/ folder), one row "
    "each: identifiers, its reference, confidences, the sha256 of the structure and its confidence "
    "JSON, the ship flag",
    "scored_structures.tsv": "every scored structure: structures.tsv joined to its latest score row bound to the same "
    "structure file, reference and scoring key (raw and relaxed scores with their status, "
    "the relax outcome) and the ship rank",
    "per_target.tsv": "one row per scored target with every metric of the protocol block (structure evals); one row "
    "per arm, quantity and statistic (calibration)",
    "integrity.json": "aggregate's checks: structure counts against expected.json, the files' sha256, NaN "
    "coordinates, JSON pLDDT vs B-factor, the GPU tasks' exit status, GPU census, reruns; "
    "not_predicted (target: why, from expected.json), not_scored, n_targets (cell, expected, "
    "predicted, scored); the code at submit and at aggregate (a record); ok = no problem",
    "compare.tsv": "the run against the published numbers (evals/paper_results/) on the targets both hold; the "
    "targets in `rescored` are read from evals/compare_baseline/ (the paper's structures rescored "
    "against the shipped references)",
    "provenance.tar.gz": "one JSON per task (provenance/<task id>.json): command, code, environment, GPU, exit code; "
    "the originals stay beside each task's outputs",
    "reruns.json": "the failure policy's resubmissions, per array element",
    "RESULTS_README.md": "this file",
}

COLUMNS = {
    "target": "target id, lower case",
    "part": "protocol part the structure / target belongs to (internal | external)",
    "group": "calibration group: the source eval's part (internal | external)",
    "source_eval": "the structure eval whose scored structures calibration read",
    "member": "fleet member (release name) that made the structure; empty for a single checkpoint",
    "seed": "inference seed",
    "sample": "diffusion sample index within the seed",
    "model": "the raw predicted structure file",
    "relaxed_model": "the OpenMM-relaxed structure file (or the raw file when OpenMM failed)",
    "reference": "the reference structure file the scores are against",
    "shipped": "True for the structures the ship rule ships (the five with the highest raw pLDDT; a fleet: each "
    "member's top structure first)",
    "ship_rank": "rank among the shipped structures (1 = top pLDDT), empty when not shipped",
    "plddt": "pLDDT of the raw structure (0-100)",
    "gpde": "gPDE of the raw structure (A, lower = more confident)",
    "ptm": "pTM of the raw structure (all chains)",
    "ptm_rna": "RNA pTM of the raw structure (RNA tokens only, US-align's RNA d0)",
    "ranking_score": "the model's ranking_score (not used by any metric)",
    "model_sha256": "sha256 of the raw structure file when collect read it (score and aggregate refuse a changed "
    "file)",
    "json_sha256": "sha256 of the structure's confidence JSON when collect read it",
    "scored_at": "when the score row was written (the latest valid row of a structure counts)",
    "rescored": "the targets compare read from evals/compare_baseline/ instead of evals/paper_results/",
    "n_ref_res": "residues of the reference the scorer matched (benchmark/scoring score_pair), the length covariate",
    "relax_status": "OpenMM outcome: ok | openmm_failed (raw coordinates kept and scored as relaxed: an outcome)",
    "tm": "TM-score vs the reference, raw structure (US-align, C1', normalised by the reference)",
    "lddt_ost": "lDDT (OpenStructure 2.11.1, stereochemistry checks), raw structure",
    "gdtts_ost": "GDT-TS (OpenStructure), raw structure",
    "rmsd_allatom_kabsch": "all-atom RMSD after a Kabsch superposition (A, lower is better), raw structure",
    "n_structures": "structures of the target (structure evals) or of the arm (calibration)",
    "n_relax_fallback": "structures where OpenMM failed and the raw coordinates were scored as relaxed",
    "mean_plddt": "mean raw pLDDT over the target's structures",
    "arm": "calibration arm: the card, or one fleet member",
    "quantity": "the confidence vs accuracy pair, or the bias",
    "statistic": "pooled (Spearman over structures) | partial (length-partialled) | within (median within-target "
    "Spearman) | mean (bias)",
    "value": "the statistic",
    "lo": "2.5th percentile of the target bootstrap (pooled and mean rows)",
    "hi": "97.5th percentile of the target bootstrap (pooled and mean rows)",
    "n_targets": "targets of the arm",
    "n_internal": "internal targets of the arm",
    "n_external": "external targets of the arm",
}
PATTERNS = [
    (r"^relaxed_(.+)__status$", "status of relaxed_{0}: OK = scored; anything else = failed (refused) or not run"),
    (r"^(.+)__status$", "status of {0}: OK = scored; anything else = why it is missing"),
    (r"^relaxed_(.+)$", "{0} of the OpenMM-relaxed structure"),
]


def tsv_text(df, float_format=None):
    buf = io.StringIO()
    df.to_csv(buf, sep="\t", index=False, lineterminator="\n", float_format=float_format)
    return buf.getvalue()


def columns_of(path):
    with open(path) as fh:
        return fh.readline().rstrip("\n").split("\t")


def describe(col, docs):
    if col in docs:
        return docs[col]
    for pat, text in PATTERNS:
        m = re.match(pat, col)
        if m:
            return text.format(m.group(1))
    return "(undocumented)"


def cell(text):
    """A markdown table cell: a literal | is escaped."""
    return text.replace("|", "\\|")


def metric_docs(cfg):
    return {
        m: f"[{'higher' if mc['higher_is_better'] else 'lower'} is better] {mc['definition']}"
        for m, mc in (cfg.get("metrics") or {}).items()
    }


def readme(folder, eval_name, card_id, cfg, notes=()):
    """RESULTS_README.md of a run dir: every file present, each table's columns described."""
    folder = Path(folder)
    docs = {**COLUMNS, **metric_docs(cfg)}
    lines = [
        f"# {eval_name} / {card_id}: result files",
        "",
        "Written by evals/lib/results.py from the run's own structures. The eval's README.md holds the method; "
        "evals/protocol.yaml holds every metric's definition.",
        "",
    ]
    lines += [f"- {n}" for n in notes]
    if notes:
        lines.append("")
    for name in sorted(
        p.name for p in folder.iterdir() if p.is_file() and p.name in FILES and p.name != "RESULTS_README.md"
    ):
        p = folder / name
        lines += [f"## {name}", "", FILES[name]]
        if name.endswith(".tsv"):
            lines += ["", "| column | meaning |", "|---|---|"]
            lines += [f"| `{c}` | {cell(describe(c, docs))} |" for c in columns_of(p)]
        lines.append("")
    lines += ["## RESULTS_README.md", "", FILES["RESULTS_README.md"], ""]
    return "\n".join(lines)


def undocumented(text):
    """Columns a RESULTS_README.md leaves undocumented (a test refuses any)."""
    return re.findall(r"^\| `([^`]+)` \| \(undocumented\) \|$", text, re.M)


def write_exports(folder, files):
    """Write {name: DataFrame | str | bytes} into folder. Returns the paths."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for name, obj in files.items():
        p = folder / name
        if isinstance(obj, pd.DataFrame):
            obj = tsv_text(obj)
        p.write_bytes(obj) if isinstance(obj, bytes) else p.write_text(obj)
        out.append(p)
    return out
