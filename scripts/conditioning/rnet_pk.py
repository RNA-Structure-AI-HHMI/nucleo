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

"""RibonanzaNet-SS pseudoknot pairs for the de novo contact arm, as contact_pairs JSON.

Sanitises the sequence first (whitespace removed, uppercase, T -> U; any other character is refused, since the
RibonanzaNet tokenizer only knows ACGU), runs tools/rnet-inference/src/rnet_2d.py, and prints
{seq, n, dbn, contact_pairs, n_pk_pairs, pk_conf, gate_pass}. contact_pairs are the crossing (pseudoknot) pairs of
the predicted structure, 1-based on chain A; gate_pass = at least one crossing pair and pk_conf >= --gate-conf
(pk_conf = RibonanzaNet's cross-pair-masked F1 confidence).

Code: $NUCLEO_RNET_DIR (default <checkout>/tools/rnet-inference). Weights: $NUCLEO_RNET_WEIGHTS (the directory
holding RibonanzaNet-SS.pt). Runs on CPU or GPU; a GPU is not needed for one sequence.

Usage: python rnet_pk.py <SEQ> [--gate-conf 0.5] [--out pairs.json]
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GATE_CONF = 0.5


def sanitize(seq):
    """The sequence in upper-case ACGU (T read as U); stops on any other character or under 4 nt."""
    s = "".join(seq.split()).upper().replace("T", "U")
    bad = sorted(set(c for c in s if c not in "ACGU"))
    if bad:
        sys.exit(
            f"ERROR: sequence has non-ACGU characters {bad} after uppercase and T->U; modified, degenerate "
            f"and gap characters are not supported by RibonanzaNet. Clean the input first."
        )
    if len(s) < 4:
        sys.exit(f"ERROR: sequence too short ({len(s)} nt) for RibonanzaNet.")
    return s


def crossings(dbn):
    """1-based pairs written with [] {} <> (the pseudoknot brackets of a Hungarian-decoded structure)."""
    opens, close = {"(": [], "[": [], "{": [], "<": []}, {")": "(", "]": "[", "}": "{", ">": "<"}
    pk = []
    for i, ch in enumerate(dbn, 1):
        if ch in opens:
            opens[ch].append(i)
        elif ch in close and opens[close[ch]]:
            j = opens[close[ch]].pop()
            if close[ch] != "(":
                pk.append([j, i])
    return sorted(pk)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("seq", help="RNA or DNA sequence, any case")
    ap.add_argument("--gate-conf", type=float, default=GATE_CONF)
    ap.add_argument("--out", help="also write the JSON here")
    a = ap.parse_args()

    seq = sanitize(a.seq)
    rnet = Path(os.environ.get("NUCLEO_RNET_DIR") or REPO / "tools" / "rnet-inference")
    weights = os.environ.get("NUCLEO_RNET_WEIGHTS")
    if not (rnet / "src" / "rnet_2d.py").is_file():
        sys.exit(f"ERROR: no RibonanzaNet inference code at {rnet}; set NUCLEO_RNET_DIR")
    if not weights or not (Path(weights) / "RibonanzaNet-SS.pt").is_file():
        sys.exit(
            "ERROR: set NUCLEO_RNET_WEIGHTS to the directory holding RibonanzaNet-SS.pt "
            "(or load your .env: set -a; . ./.env; set +a)"
        )
    r = subprocess.run(
        [sys.executable, "src/rnet_2d.py", seq],
        cwd=rnet,
        capture_output=True,
        text=True,
        timeout=1800,
        env={**os.environ, "NUCLEO_RNET_WEIGHTS": weights},
    )
    if r.returncode != 0:
        sys.exit(f"ERROR: rnet_2d.py failed:\n{r.stderr[-1500:]}")
    dbn = pk_conf = None
    for line in r.stdout.splitlines():
        if line.startswith("structure:"):
            dbn = line.split(":", 1)[1].strip()
        elif line.startswith("confidence_f1_cross_pair_masked:"):
            pk_conf = float(line.split(":", 1)[1])
    if dbn is None or len(dbn) != len(seq):
        sys.exit(f"ERROR: could not parse rnet_2d.py output:\n{r.stdout[-1500:]}")
    pk = crossings(dbn)
    out = {
        "seq": seq,
        "n": len(seq),
        "dbn": dbn,
        "contact_pairs": pk,
        "n_pk_pairs": len(pk),
        "pk_conf": pk_conf,
        "gate_pass": bool(pk) and pk_conf is not None and pk_conf >= a.gate_conf,
    }
    text = json.dumps(out, indent=1)
    if a.out:
        Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
