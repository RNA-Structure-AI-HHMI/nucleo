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

"""Stage the reproduction-mode input set of the Agentic Folding benchmark from the evaluation inputs (nucleo-eval).

targets_public.tsv (beside this script) lists the 32 evaluation targets whose inputs ship: the 27 external targets
and the five public internal ones. Per target: its cutoff and one-line description as the paper's agentic cells ran
them, the input JSON (agentic/benchmark/inputs_public/<T>/input.json, in this repository), and per chain the files of
the evaluation inputs ($NUCLEO_DATA_ROOT, docs/data.md) that the cells' staged folder held: `msa` (L=path),
`protein_msa` (L.unpaired=path, L.paired=path), `templates_johntbm` (L=path) and `templates_mmseqs` (L=path of the
<TARGET>_<chain>.templates.csv.gz; its hit table is the .hits.tsv beside it). `inputs_sha256` is the identity of
the cells' staged folder (harness/score_files.py --inputs-identity: every file by path and content, and the cutoff).

    python agentic/benchmark/stage_public.py --data-root $NUCLEO_DATA_ROOT --out <set> [--targets 9CFN,MOL9]

writes <set>/targets.tsv and <set>/<T>/ in the layout of agentic/benchmark/README.md ("Staged input set"), copies
only, then checks each target's identity against inputs_sha256. Exit 0 when every staged target matches the paper's
inputs, 1 on a missing file or a mismatch (the folder is left for inspection), 2 on a usage error.
"""

import argparse
import csv
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE / "harness"))
from score_files import inputs_identity  # noqa: E402

TSV = HERE / "targets_public.tsv"
HARNESS_COLS = ("target", "part", "cutoff", "description")


def pairs(cell):
    """'A=path,B=path' -> [(A, path), (B, path)]."""
    return [tuple(x.split("=", 1)) for x in cell.split(",") if x]


def staged_files(row):
    """[(staged path relative to the target folder, source path)] of one targets_public.tsv row; the input JSON's
    source is relative to the repository, every other source to the data root."""
    out = [("input.json", ("repo", row["input_json"]))]
    for letter, p in pairs(row["msa"]):
        out.append((f"msa/{letter}.a3m", ("data", p)))
    for key, p in pairs(row["protein_msa"]):
        letter, kind = key.split(".")
        out.append((f"msa/{letter}.protein.{kind}.a3m", ("data", p)))
    for letter, p in pairs(row["templates_johntbm"]):
        out.append((f"templates_johntbm/{letter}.templates.csv", ("data", p)))
    for letter, p in pairs(row["templates_mmseqs"]):
        out.append((f"templates_mmseqs/{letter}.templates.csv.gz", ("data", p)))
        out.append((f"templates_mmseqs/{letter}.hits.tsv", ("data", p.replace(".templates.csv.gz", ".hits.tsv"))))
    return out


README = """# Inputs for {target}

Staged by agentic/benchmark/stage_public.py from the evaluation inputs (reproduction mode, agentic/benchmark/README.md):
the files the paper's agentic cells read for this target. Sources, relative to the data root (the input JSON to
the repository):

| file | source |
|---|---|
{rows}

- `msa/<chain>.a3m`: the RNA MSA of that chain (first record = query; a query-only file where the evaluation had no
  MSA). `msa/<chain>.protein.unpaired.a3m` / `.paired.a3m`: the protein MSAs; wire them into the input JSON's
  proteinChain (`unpairedMsaPath` / `pairedMsaPath`) or however your workflow feeds them.
- `templates_johntbm/<chain>.templates.csv`: JohnTBM per-chain template CSV; `templates_mmseqs/<chain>.templates.csv.gz`
  + `.hits.tsv`: MMseqs per-chain templates and the hit table behind them. Both are candidates: use either, both,
  neither, or your own search.
"""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-root", required=True, type=Path, help="the data root with the evaluation inputs ($NUCLEO_DATA_ROOT)")
    ap.add_argument("--out", required=True, type=Path, help="the staged input set to write (new or empty folder)")
    ap.add_argument("--targets", default="", help="comma list of targets (default: all 32)")
    a = ap.parse_args(argv)
    rows = list(csv.DictReader(open(TSV), delimiter="\t"))
    want = [t.strip().upper() for t in a.targets.split(",") if t.strip()]
    unknown = sorted(set(want) - {r["target"] for r in rows})
    if unknown:
        print(f"not in {TSV.name}: {', '.join(unknown)}", file=sys.stderr)
        return 2
    rows = [r for r in rows if not want or r["target"] in want]
    if a.out.exists() and any(a.out.iterdir()):
        print(f"{a.out} exists and is not empty", file=sys.stderr)
        return 2
    missing = []
    for r in rows:
        d = a.out / r["target"]
        d.mkdir(parents=True, exist_ok=True)
        table = []
        for rel, (base, src) in staged_files(r):
            p = (REPO if base == "repo" else a.data_root) / src
            table.append(f"| {rel} | {src} |")
            if not p.is_file():
                missing.append(f"{r['target']}: {p}")
                continue
            (d / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, d / rel)
        (d / "README.md").write_text(README.format(target=r["target"], rows="\n".join(table)))
    with open(a.out / "targets.tsv", "w") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(HARNESS_COLS)
        for r in rows:
            w.writerow([r[c] for c in HARNESS_COLS])
    for m in missing:
        print(f"missing {m}", file=sys.stderr)
    got = inputs_identity(a.out)
    bad = [r["target"] for r in rows if got.get(r["target"]) != r["inputs_sha256"]]
    for t in bad:
        print(f"{t}: staged inputs differ from the paper's (inputs_sha256)", file=sys.stderr)
    print(f"staged {len(rows)} targets in {a.out}: {len(rows) - len(bad)} match the paper's inputs, {len(bad)} differ, "
          f"{len(missing)} files missing")
    return 1 if bad or missing else 0


if __name__ == "__main__":
    sys.exit(main())
