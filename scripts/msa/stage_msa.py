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

"""Stage an rMSA output (aligned FASTA, .afa / .MSA.fasta) as a fleet a3m for one RNA chain.

Canonicalisation: T -> U on every row; insertion characters (lowercase, '.') removed from every row, so each row has
the query length (works for ragged a3m and rectangular A2M); columns where the query has a gap are dropped; the
first row is renamed '>query' and must equal the chain sequence ungapped (an 'N' in the rMSA query matches a non-ACGU
input residue, and the query row is then written as the input sequence).

Source: --afa FILE, or --name NAME to read $NUCLEO_RMSA_CACHE/<NAME>.MSA.fasta (else <NAME>.afa), the files
scripts/msa/rmsa_one.sh leaves there.

Usage:
  python scripts/msa/stage_msa.py --afa run/MSA/T.afa --seq GGAC... --out run/fleet_inputs/T/A.a3m
  python scripts/msa/stage_msa.py --name T --fasta T.fasta --out run/fleet_inputs/T/A.a3m
Exit 1 on a query mismatch, an empty file or ragged rows (nothing is written).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def read_fasta(path: Path) -> list:
    """The records of an aligned FASTA as (name without '>', sequence), in file order."""
    recs, name, buf = [], None, []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith(">"):
            if name is not None:
                recs.append((name, "".join(buf)))
            name, buf = line[1:], []
        elif line and not line.startswith("#") and name is not None:
            buf.append(line)
    if name is not None:
        recs.append((name, "".join(buf)))
    return recs


def canon_seq(seq: str) -> str:
    return seq.strip().upper().replace("T", "U")


def find_cached(name: str) -> Path:
    """The finished rMSA output for `name` in $NUCLEO_RMSA_CACHE (.MSA.fasta, else .afa); stops when absent."""
    cache = os.environ.get("NUCLEO_RMSA_CACHE")
    if not cache:
        sys.exit(
            "NUCLEO_RMSA_CACHE is not set: load the site config (set -a; . ./site.<site>.env; set +a) or pass --afa"
        )
    for suffix in (".MSA.fasta", ".afa"):
        p = Path(cache) / f"{name}{suffix}"
        if p.is_file() and p.stat().st_size > 0:
            return p
    sys.exit(f"no {name}.MSA.fasta or {name}.afa in {cache} (rMSA not run or not finished?)")


def stage(recs: list, seq: str) -> tuple:
    """-> (rows as (name, aligned seq), problem or '')."""
    if not recs:
        return [], "empty file"
    rows = [(n, "".join(c for c in s if not (c.islower() or c == ".")).replace("T", "U")) for n, s in recs]
    widths = {len(s) for _, s in rows}
    if len(widths) != 1:
        return rows, f"ragged rows after removing insertions: widths {sorted(widths)[:5]}"
    keep = [i for i, c in enumerate(rows[0][1]) if c != "-"]
    if len(keep) != len(rows[0][1]):
        rows = [(n, "".join(s[i] for i in keep)) for n, s in rows]
    q = rows[0][1]
    if len(q) != len(seq) or any(a != b and not (a == "N" and b not in "ACGU") for a, b in zip(q, seq)):
        return rows, f"query row != input sequence\n  query {q}\n  input {seq}"
    rows[0] = ("query", seq)
    return rows, ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--afa", help="rMSA aligned FASTA (query first)")
    src.add_argument("--name", help="look up <NAME>.MSA.fasta / <NAME>.afa in $NUCLEO_RMSA_CACHE")
    sq = ap.add_mutually_exclusive_group(required=True)
    sq.add_argument("--seq", help="chain sequence")
    sq.add_argument("--fasta", help="FASTA holding the chain sequence (first record)")
    ap.add_argument("--out", required=True, help="output a3m (e.g. fleet_inputs/<target>/A.a3m)")
    a = ap.parse_args()

    if a.fasta:
        recs = read_fasta(Path(a.fasta))
        if not recs:
            sys.exit(f"no record in {a.fasta}")
        seq = canon_seq(recs[0][1])
    else:
        seq = canon_seq(a.seq)
    src_path = Path(a.afa) if a.afa else find_cached(a.name)
    if not src_path.is_file():
        sys.exit(f"missing {src_path}")
    rows, problem = stage(read_fasta(src_path), seq)
    if problem:
        print(f"FAIL {src_path}: {problem}", file=sys.stderr)
        return 1
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(f">{n}\n{s}\n" for n, s in rows))
    print(f"OK {src_path} -> {out}: depth {len(rows)} (incl. query), width {len(seq)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
