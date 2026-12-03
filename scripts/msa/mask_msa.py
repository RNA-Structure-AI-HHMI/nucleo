#!/usr/bin/env python3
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

"""Gap chosen query columns of an RNA a3m in every homolog row; the query row is kept.

Local MSA suppression for conditioning (agentic/PLAYBOOK.md LOC-02): the conditioned positions lose their covariation and
conservation signal while the full-depth MSA still holds the rest of the fold. Positions are 1-based query
positions. a3m column walk: uppercase and '-' are match columns (query positions in order), lowercase and '.' are
insertions and are left as they are.

Usage:
  python scripts/msa/mask_msa.py --a3m A.a3m --positions 5-8,12 --out masked/A.a3m
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def read_a3m(path: Path) -> list:
    """The records of an a3m as [header line, sequence] lists, in file order."""
    recs, name, buf = [], None, []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith(">"):
            if name is not None:
                recs.append([name, "".join(buf)])
            name, buf = line, []
        elif line and not line.startswith("#") and name is not None:
            buf.append(line)
    if name is not None:
        recs.append([name, "".join(buf)])
    return recs


def parse_positions(text: str) -> set:
    """1-based query columns from text such as "3,10-14"; stops on an empty or malformed range."""
    out = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        lo, _, hi = part.partition("-")
        lo, hi = int(lo), int(hi or lo)
        if lo < 1 or hi < lo:
            raise SystemExit(f"bad position range {part!r}")
        out.update(range(lo, hi + 1))
    if not out:
        raise SystemExit("no positions given")
    return out


def mask_row(seq: str, targets: set) -> tuple:
    """(row with the target query columns gapped, query columns seen, residues gapped). Lower-case insert
    characters and '.' are not query columns.
    """
    out, col, n = [], 0, 0
    for ch in seq:
        if ch.islower() or ch == ".":
            out.append(ch)
            continue
        col += 1
        if col in targets and ch != "-":
            out.append("-")
            n += 1
        else:
            out.append(ch)
    return "".join(out), col, n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--a3m", required=True, help="input a3m, query first")
    ap.add_argument("--positions", required=True, help="1-based query positions, e.g. 5-8,12,40-45")
    ap.add_argument("--out", required=True, help="output a3m")
    a = ap.parse_args()

    recs = read_a3m(Path(a.a3m))
    if not recs:
        sys.exit(f"no records in {a.a3m}")
    qlen = sum(1 for c in recs[0][1] if not (c.islower() or c == "."))
    targets = parse_positions(a.positions)
    if max(targets) > qlen:
        sys.exit(f"position {max(targets)} beyond the query length {qlen}")
    edits = 0
    for rec in recs[1:]:
        rec[1], ncol, n = mask_row(rec[1], targets)
        if ncol != qlen:
            sys.exit(f"row {rec[0]} has {ncol} match columns, query has {qlen}")
        edits += n
    out = Path(a.out)
    if out.resolve() == Path(a.a3m).resolve():
        sys.exit("--out must differ from --a3m")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(f"{h}\n{s}\n" for h, s in recs))
    print(
        f"{len(recs)} rows; masked {len(targets)} query columns in {len(recs) - 1} homolog rows "
        f"({edits} residues set to '-'); query row kept -> {out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
