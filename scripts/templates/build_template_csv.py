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

"""Write one RNA chain's <L>.templates.csv from curated slots, in the order given (agentic/REFERENCE.md section 4).

A slot is either
  STRUCT[:CHAIN]  a chain of an mmCIF / PDB file, mapped to the query by global alignment (build_multi_template.py's
                  slot(): C1' of aligned polymer residues, empty elsewhere). CHAIN is required for a multi-chain file.
  CSV:K           slot K of an existing template CSV (.csv or .csv.gz) built for this exact chain. Refused unless its
                  rows, keyed by the integer after the last underscore of ID, are 1..len(chain) and its resnames spell
                  the chain; a multi-chain JohnTBM concat CSV must be split per chain first. -1e8 sentinels are
                  written empty.
No slot writes a header-only (blank) file, the form a SUSPECT chain gets. At most 4 slots: the loader reads 4 in
total over all chains, so cap a multi-chain set yourself. Slots are neither re-ranked nor deduplicated.

The chain letter and sequence come from the input JSON, lettered as the pipeline letters chains (proteins and
ligands count). Output <out_dir>/<L>.templates.csv: ID <L>_<i> and resid i for i = 1..len(sequence), resname = the
sequence, then per slot x_k, y_k, z_k, template_id_k (file stem[:chain]), similarity_k, noise_scale_k, source_k
(copied from a CSV slot, empty / 'structure' for a structure slot). No identity or n_aligned columns, so the
`template_gate: eval` of Nucleo post-CASP passes no slot from this file; use it with `template_gate: none`.

Usage:
    python scripts/templates/build_template_csv.py --input_json <input.json> --chain A --out_dir <dir> \\
        [STRUCT.cif:CHAIN ...] [TEMPLATES.csv:K ...]
"""

import argparse
import csv
import gzip
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "rna_predict_select"))
from build_multi_template import parse_spec, slot  # noqa: E402
from preflight_input import physical_chains  # noqa: E402

MAX_SLOTS = 4
META = ("template_id", "similarity", "noise_scale", "source")
SENTINEL = -1e7  # the loader masks values at or below the -1e8 missing sentinel


def chain_sequence(input_json, letter):
    """The RNA sequence of chain `letter` of a one-target input JSON, upper case with T read as U."""
    blocks = json.loads(Path(input_json).read_text())
    if len(blocks) != 1:
        raise SystemExit(f"{input_json}: need exactly one target, found {len(blocks)}")
    chains = {c: (kind, s) for c, kind, s, _ in physical_chains(blocks)}
    if letter not in chains:
        raise SystemExit(f"{input_json}: no chain {letter}; chains {sorted(chains)}")
    kind, seq = chains[letter]
    if kind != "rna":
        raise SystemExit(f"{input_json}: chain {letter} is {kind}, not RNA")
    return seq.upper().replace("T", "U")


def _coord(v):
    """A coordinate cell as written: '' for empty, NaN or the sentinel, else the value unchanged."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return ""
    return v.strip() if math.isfinite(f) and f > SENTINEL else ""


def csv_slot(path, k, seq):
    """[(x, y, z)] per query residue and the slot's metadata, from slot k of a per-chain template CSV."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit(f"{path}: no rows (a blank file has no slot to take)")
    missing = [f"{a}_{k}" for a in "xyz" if f"{a}_{k}" not in rows[0]]
    if missing:
        raise SystemExit(f"{path}: no slot {k} (missing {missing})")
    keyed = sorted((int(r["ID"].rsplit("_", 1)[-1]), r) for r in rows)
    keys = [i for i, _ in keyed]
    if keys != list(range(1, len(seq) + 1)):
        raise SystemExit(
            f"{path}: ID keys {keys[0]}..{keys[-1]} over {len(keys)} rows, chain has {len(seq)} nt; "
            f"the file was built for another sequence (split a concat CSV per chain first)"
        )
    tseq = "".join(r["resname"].strip().upper() for _, r in keyed)
    if tseq != seq:
        bad = next(i for i, (a, b) in enumerate(zip(tseq, seq)) if a != b) + 1
        raise SystemExit(f"{path}: resname {tseq[bad - 1]} != {seq[bad - 1]} at residue {bad}")
    xyz = [tuple(_coord(r[f"{a}_{k}"]) for a in "xyz") for _, r in keyed]
    meta = {m: rows[0].get(f"{m}_{k}", "") or "" for m in META}
    return xyz, meta


def structure_slot(path, chain, seq):
    q2t, n_ident = slot(seq, path, chain)
    xyz = [(f"{p.x:.3f}", f"{p.y:.3f}", f"{p.z:.3f}") if (p := q2t.get(i)) else ("", "", "") for i in range(len(seq))]
    tid = Path(path).name.split(".")[0] + (f":{chain}" if chain else "")
    return xyz, {"template_id": tid, "similarity": "", "noise_scale": "", "source": "structure"}, n_ident


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input_json", required=True)
    ap.add_argument("--chain", required=True, help="RNA chain letter, as the pipeline letters chains")
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("slots", nargs="*", help="STRUCT[:CHAIN] or CSV:K, in slot order")
    a = ap.parse_args()
    if len(a.slots) > MAX_SLOTS:
        raise SystemExit(f"{len(a.slots)} slots given; the loader reads at most {MAX_SLOTS} in total")
    seq = chain_sequence(a.input_json, a.chain)

    built = []
    for spec in a.slots:
        path, tail = parse_spec(spec)
        if not Path(path).exists():
            raise SystemExit(f"{spec}: file not found")
        if path.endswith((".csv", ".csv.gz")):
            if tail is None or not tail.isdigit() or int(tail) < 1:
                raise SystemExit(f"{spec}: a CSV slot is CSV:K with K >= 1")
            xyz, meta = csv_slot(path, int(tail), seq)
            note = f"slot {tail}"
        else:
            xyz, meta, n_ident = structure_slot(path, tail, seq)
            note = f"identical {n_ident}"
        n = sum(1 for p in xyz if p[0])
        if n == 0:
            raise SystemExit(f"{spec}: no residue of chain {a.chain} gets a coordinate")
        built.append((xyz, meta))
        print(f"[tpl] {a.chain} slot {len(built)}: {spec}  {n}/{len(seq)} residues  {note}")

    cols = ["ID", "resname", "resid"]
    for k in range(1, len(built) + 1):
        cols += [f"x_{k}", f"y_{k}", f"z_{k}"] + [f"{m}_{k}" for m in META]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    out = a.out_dir / f"{a.chain}.templates.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(cols)
        if built:
            for i, b in enumerate(seq):
                row = [f"{a.chain}_{i + 1}", b, i + 1]
                for xyz, meta in built:
                    row += list(xyz[i]) + [meta[m] for m in META]
                w.writerow(row)

    with open(out, newline="") as f:
        recs = list(csv.DictReader(f))
    if built:
        assert [int(r["ID"].rsplit("_", 1)[-1]) for r in recs] == list(range(1, len(seq) + 1)), out
        assert "".join(r["resname"] for r in recs) == seq, out
    print(f"[tpl] wrote {out}: {len(seq)} nt, {len(built)} slot(s)" + ("" if built else " (header only, blank)"))


if __name__ == "__main__":
    main()
