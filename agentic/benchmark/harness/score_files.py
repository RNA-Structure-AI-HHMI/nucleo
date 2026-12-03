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

"""Score a TSV of (id, model, reference) rows with the campaign checkout's benchmark/scoring (BENCH, default checkout/benchmark;
binaries from NUCLEO_USALIGN / NUCLEO_OST, else PATH) and append one JSON row per model to
OUT_DIR/scores_<shard>.jsonl with the model file's sha256, the reference file's sha256 and the scorer's identity
(scorer_sha256: scorer_identity(), the code of BENCH/scoring). It skips a model only when a row with the same
(id, model sha256, reference sha256, scorer identity) has both a TM and an OST lDDT, and scores it again after an
error, a withheld TM, a failed lDDT, a rewritten model or reference, or a changed scorer.
A failure is recorded as an error row, never a zero.
Shard with SHARD/NSHARD (LSF array: SHARD=$LSB_JOBINDEX-1).
Also the staged inputs' identity (inputs_identity(): per target, its staged files and cutoff), which new_campaign.sh
records in config/campaign.env.
Usage: python harness/score_files.py LIST.tsv OUT_DIR
       python harness/score_files.py --inputs-identity INPUTS_DIR    (prints target<TAB>inputs_sha256 per target)"""

import csv, hashlib, json, os, sys
from pathlib import Path

BENCH = Path(os.environ.get("BENCH", str(Path(__file__).resolve().parent.parent / "checkout/benchmark")))
REQUIRED = ("tm", "lddt_ost")  # the metrics score.py summary reads; a row missing either is not complete


def num(x):
    """A metric value, None when failed or absent (contract.to_row writes a failed metric as "")."""
    return float(x) if x not in (None, "", "None") else None


def file_sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest() if Path(p).exists() else None


def scorer_identity(bench=BENCH):
    """sha256 over the scoring package's code (every BENCH/scoring/*.py but its selftest, by name and content): any
    change to the correspondence, TM, lDDT or failure policy code gives a new identity."""
    h = hashlib.sha256()
    for f in sorted(Path(bench, "scoring").glob("*.py")):
        if f.name != "selftest.py":
            h.update(f"{f.name}\0{file_sha256(f)}\n".encode())
    return h.hexdigest()


def cache_key(r):
    """What a score row is valid for: the model, its reference and the scorer, by content."""
    return r.get("id"), r.get("model_sha256"), r.get("reference_sha256"), r.get("scorer_sha256")


def complete(r):
    return not r.get("error") and all(num(r.get(m)) is not None for m in REQUIRED)


def inputs_identity(inputs):
    """{target: sha256} of a staged input set (targets.tsv and one folder per target): every
    file of the target's folder by relative path and content (its README.md and MANIFEST.tsv, notes about the files, left
    out) and the target's cutoff, so an input JSON, MSA, template or cutoff that differs gives a different identity."""
    inputs = Path(inputs)
    tt = inputs / "targets.tsv"
    out = {}
    for r in csv.DictReader(open(tt), delimiter="\t"):
        d, h = inputs / r["target"], hashlib.sha256(f"cutoff\0{r.get('cutoff', '')}\n".encode())
        files = sorted(f.relative_to(d).as_posix() for f in d.rglob("*") if f.is_file()) if d.is_dir() else []
        for f in files:
            if f not in ("README.md", "MANIFEST.tsv"):
                h.update(f"{f}\0{file_sha256(d / f)}\n".encode())
        out[r["target"]] = h.hexdigest() if d.is_dir() else None
    return out


def main(list_tsv, out_dir):
    sys.path.insert(0, str(BENCH))
    from scoring.score import score_pair  # noqa: E402

    rows = list(csv.DictReader(open(list_tsv), delimiter="\t"))
    shard, nshard = int(os.environ.get("SHARD", 0)), int(os.environ.get("NSHARD", 1))
    out = Path(out_dir) / f"scores_{shard:03d}.jsonl"
    scorer = scorer_identity()
    done = set()
    for f in sorted(Path(out_dir).glob("scores_*.jsonl")):
        for l in open(f):
            r = json.loads(l)
            if complete(r) and r.get("scorer_sha256"):
                done.add(cache_key(r))
    with open(out, "a") as fh:
        for i, r in enumerate(rows):
            if i % nshard != shard:
                continue
            h, hr = file_sha256(r["model"]), file_sha256(r["reference"])
            if (r["id"], h, hr, scorer) in done:
                continue
            try:
                row = score_pair(r["model"], r["reference"], stereo_channel="lazy").to_row()
            except Exception as e:  # recorded, never a zero
                row = {"error": f"{type(e).__name__}: {e}"}
            row.update(
                id=r["id"],
                model_path=r["model"],
                reference_path=r["reference"],
                model_sha256=h,
                reference_sha256=hr,
                scorer_sha256=scorer,
            )
            fh.write(json.dumps(row) + "\n")
            fh.flush()


if __name__ == "__main__":
    if sys.argv[1] == "--inputs-identity":
        for t, h in inputs_identity(sys.argv[2]).items():
            print(f"{t}\t{h}")
    else:
        main(sys.argv[1], sys.argv[2])
