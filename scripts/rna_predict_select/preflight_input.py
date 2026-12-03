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

"""Per-physical-chain input consistency preflight. Run BEFORE the fleet.

Guards against an input chain whose MSA or template was built for a different sequence (e.g. an
input chain that concatenates two RNAs while its MSA covers only one), and against per-chain files
that are named for the wrong chain or missing.

Chain letters follow the inference pipeline: every physical chain in listing order, every `count`
copy and every ligand / ion entry included, asym 0 -> A, 1 -> B, ..., from asym 26 on `chain_<asym>`.
A protein-first input makes the first RNA chain B.

For every polymer chain it checks:
  MSA       the file named by the entry's `unpairedMsaPath`, else (RNA, with --msa-dir) the file
            fleet_predict.py would stage for that letter. The query row (first sequence, gaps
            removed) must equal the input sequence.
  template  (RNA) `conditioning.template_csv_files[letter]`, else (with --tpl-dir) the file
            fleet_predict.py would stage. The CSV's resname column must spell the input sequence;
            a header-only CSV is a blank template and passes.
A path that is named or required but does not exist fails, as does a template key that is not
an RNA chain letter. Relative paths in the JSON resolve against --base-dir (default: cwd).

Usage: python3 preflight_input.py <input.json> [--msa-dir DIR] [--tpl-dir DIR] [--base-dir DIR]
Exits non-zero with a per-chain report on any problem."""

import argparse
import csv
import gzip
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from fleet_predict import _letter_for_asym_id, _locate_file, extract_rna_chain_letters  # noqa: E402

POLYMER = {"rnaSequence": "rna", "dnaSequence": "dna", "proteinChain": "protein"}
NON_POLYMER = ("ligand", "ion")


def physical_chains(blocks):
    """[(letter, kind, sequence, entry_dict)] over every physical chain; kind 'ligand' / 'ion' has no sequence."""
    out, asym = [], 0
    for i, s in enumerate(blocks[0].get("sequences", [])):
        if "proteinSequence" in s:
            raise SystemExit(f"entry {i}: `proteinSequence` is not an entity key; use `proteinChain`")
        key = next((k for k in list(POLYMER) + list(NON_POLYMER) if k in s), None)
        if key is None:
            raise SystemExit(f"entry {i}: no known entity key in {sorted(s)}")
        v = s[key]
        for _ in range(int(v.get("count", 1) or 1)):
            out.append((_letter_for_asym_id(asym), POLYMER.get(key, key), v.get("sequence"), v))
            asym += 1
    return out


def _resolve(p, base):
    p = Path(p)
    return p if p.is_absolute() else base / p


def _query_seq(path):
    """First sequence of an a3m / fasta, gaps removed, upper case."""
    s, seen = [], False
    with open(path) as fh:
        for ln in fh:
            if ln.startswith(">"):
                if seen:
                    break
                seen = True
                continue
            s.append(ln.strip())
    return "".join(s).replace("-", "").replace(".", "").upper()


def _tpl_seq(path):
    """(resname string in resid order, n_rows) of a per-chain template CSV."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as fh:
        rows = list(csv.DictReader(fh))
    rows.sort(key=lambda r: int(r["resid"]))
    return "".join(r["resname"].strip().upper() for r in rows), len(rows)


def _norm(seq, kind):
    seq = seq.upper()
    return seq.replace("T", "U") if kind == "rna" else seq


def _diff(a, b):
    if len(a) != len(b):
        return f"length {len(a)} != input {len(b)}"
    i = next(k for k in range(len(a)) if a[k] != b[k])
    return f"first mismatch at position {i + 1}: {a[i]} vs input {b[i]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_json")
    ap.add_argument("--msa-dir", default=None, help="fleet_predict INPUT_MSA_DIR (RNA chains)")
    ap.add_argument("--tpl-dir", default=None, help="fleet_predict INPUT_TEMPLATES_DIR (RNA chains)")
    ap.add_argument("--base-dir", default=None, help="base for relative paths in the JSON (default: cwd)")
    a = ap.parse_args()
    base = Path(a.base_dir or os.getcwd())
    blocks = json.load(open(a.input_json))
    blocks = blocks if isinstance(blocks, list) else [blocks]
    target = str(blocks[0].get("name", ""))
    chains = physical_chains(blocks)
    rna_letters = [c[0] for c in chains if c[1] == "rna"]
    assert rna_letters == extract_rna_chain_letters(blocks), "chain lettering disagrees with fleet_predict"
    tpl_map = (blocks[0].get("conditioning") or {}).get("template_csv_files") or {}

    problems = []
    print(f"preflight {a.input_json}")
    for k in sorted(set(tpl_map) - set(rna_letters)):
        problems.append(f"template_csv_files key {k!r} is not an RNA chain letter (RNA chains: {rna_letters})")
    for letter, kind, seq, entry in chains:
        if seq is None:
            print(f"  chain {letter}: {kind} (skipped)")
            continue
        seq = _norm(seq, kind)
        bad, notes = [], [f"{kind} len={len(seq)}"]

        msa = None
        if entry.get("unpairedMsaPath"):
            msa = _resolve(entry["unpairedMsaPath"], base)
        elif kind == "rna" and a.msa_dir:
            msa, tried = _locate_file(Path(a.msa_dir), letter, target, "msa")
            if msa is None:
                bad.append(f"no MSA in --msa-dir (tried {', '.join(tried)})")
        if msa is not None:
            if not msa.exists():
                bad.append(f"MSA file missing: {msa}")
            else:
                q = _norm(_query_seq(msa), kind)
                notes.append(f"MSA={msa.name}")
                if q != seq:
                    bad.append(f"MSA query row != input ({_diff(q, seq)})")
        elif not bad:
            notes.append("MSA=none")

        if kind == "rna":
            tpl = None
            if letter in tpl_map:
                tpl = _resolve(tpl_map[letter], base)
            elif a.tpl_dir:
                tpl, tried = _locate_file(Path(a.tpl_dir), letter, target, "template")
                if tpl is None:
                    bad.append(f"no template CSV in --tpl-dir (tried {', '.join(tried)})")
            if tpl is not None:
                if not tpl.exists():
                    bad.append(f"template file missing: {tpl}")
                else:
                    t, n = _tpl_seq(tpl)
                    notes.append(f"tpl={tpl.name} rows={n}")
                    if n and _norm(t, kind) != seq:
                        bad.append(f"template resnames != input ({_diff(_norm(t, kind), seq)})")
            elif not any("template" in b for b in bad):
                notes.append("tpl=none")

        print(f"  chain {letter}: " + "  ".join(notes) + ("   <== " + "; ".join(bad) if bad else "   OK"))
        problems += [f"chain {letter}: {b}" for b in bad]
    if problems:
        raise SystemExit(
            "PREFLIGHT FAILED:\n  "
            + "\n  ".join(problems)
            + "\nFix the input / MSA / template before launching the fleet."
        )
    print("PREFLIGHT OK: every polymer chain's MSA query and template match its input sequence.")


if __name__ == "__main__":
    main()
