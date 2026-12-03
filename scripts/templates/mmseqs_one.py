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

"""One-target MMseqs template search: per-chain template CSVs for predict_rna.py and fleet_predict.py.

Runs the dataset driver's search and extraction (scripts/templates/mmseqs_templates.py) for every RNA chain of
one input, with the recipe of the MMseqs eval templates Nucleo post-CASP is evaluated with (--max-seqs 3000, short-chain
search for <= 50 nt, homopolymer filter, up to 200 extracted hits). Then, per chain:
  * keeps hits released strictly before --cutoff (a hit released on the cutoff day is dropped);
  * drops hits named in --exclude (curation: wrong molecule or state; a PDB_CHAIN id, its chain id case-sensitive,
    or a whole PDB entry);
  * keeps hits that pass the loader's eval gate (`template_gate: eval`: local identity >= 0.9 over
    >= min(25, ceil(0.8 L)) aligned residues), in E-value order;
  * drops a coordinate-identical copy of an entry already kept (same PDB, same covered rows, C1' RMSD <= 0.01 A, the
    eval dedup rule);
  * deals at most --max_templates slots over all chains in the loader's order (sorted chain letters, one slot per
    chain per round), so the files hold exactly the templates the model sees, with either template gate.

Input: a predict_rna input JSON with one target (chain letters as the pipeline assigns them: one letter per physical
copy of every entry, proteins and ligands included, so a protein-first complex starts its RNA at B), or a FASTA of RNA
chains (letters A, B, ... in record order).

Output (--out, must be new or empty):
  <L>.templates.csv.gz  one per physical RNA chain, the driver's writer: ID <L>_<i> for i = 1..len(input sequence),
                        resname = the input sequence, x/y/z_1..40, identity / qcov / local_identity / n_aligned_1..40;
                        slots past the chain's share are NaN. A chain with no slot (--blank_chains, no gate-passing
                        hit, or no budget left) gets a header-only file (never the -1e8 sentinel).
  <L>.hits.tsv          every extracted hit (driver manifest columns, slot = the CSV slot written or 0) + dup_of
  summary.tsv           one row per chain
  conditioning.json     the template block for the input JSON (template_csv_files, template_max_slots, template_gate)
  input_templates.json  JSON input only: the input with that block set
  run_info.json, search.<mode>.m8

--db is a WORK dir made by `scripts/templates/mmseqs_templates.py build-db` (config.json + db/). Needs mmseqs
on PATH (env nucleo).

Usage:
  python scripts/templates/mmseqs_one.py --input tutorial/examples/01_monomer_9OBM/input_msa_off_tpl_off.json \\
      --cutoff 2025-01-01 --db <build-db WORK> --out <dir> [--max_templates 4] [--blank_chains B] [--exclude 1ABC_A,2XYZ]
      [--threads 4]
"""

import argparse
import datetime
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "templates"))
sys.path.insert(0, str(REPO / "scripts" / "rna_predict_select"))
import mmseqs_templates as mt  # noqa: E402
import template_gt_agreement as agr  # noqa: E402
from preflight_input import physical_chains  # noqa: E402

# Driver settings of the MMseqs eval templates (rna_eval_templates_mmseqs, r3 recipe).
MAX_SEQS = 3000
SHORT_MAX_LEN = 50
LOWCOMPLEX_PERIOD = 1
EXTRACT_HITS = 200
# The loader's eval gate (configs_data EVAL_TEMPLATE_GATE; test_mmseqs_one.py checks they agree).
GATE = {k: mt.EXTRACT_DEFAULTS[k] for k in ("gate_local_identity", "gate_min_aligned", "gate_min_aligned_frac")}
CSV_COLS = (
    ["ID", "resname", "resid"]
    + [f"{a}_{k}" for k in range(1, mt.MAX_TEMPLATES + 1) for a in "xyz"]
    + [f"{c}_{k}" for c in mt.QUALITY_COLS for k in range(1, mt.MAX_TEMPLATES + 1)]
)
SUFFIX = ".templates.csv.gz"


def read_chains(path):
    """(name, [(letter, sequence)] for every physical RNA chain, input JSON blocks or None)."""
    text = Path(path).read_text()
    if text.lstrip().startswith("["):
        blocks = json.loads(text)
        if len(blocks) != 1:
            raise SystemExit(f"{path}: need exactly one target, found {len(blocks)}")
        chains = [(c, s) for c, kind, s, _ in physical_chains(blocks) if kind == "rna"]
        return str(blocks[0].get("name") or Path(path).stem), chains, blocks
    recs = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith(">"):
            recs.append([line[1:], ""])
        elif line:
            if not recs:
                raise SystemExit(f"{path}: not a JSON list and no FASTA header before the first sequence")
            recs[-1][1] += line
    if not recs:
        raise SystemExit(f"{path}: no sequences")
    name = recs[0][0].split("|")[0].split()[0] or Path(path).stem
    return name, [(chr(ord("A") + i), s) for i, (_, s) in enumerate(recs)], None


def run_search(seqs, db, out, threads):
    """mmseqs easy-search of {query id: sequence} with the driver's arguments; {query id: [m8 record]}."""
    runs = [
        ("default", {q: s for q, s in seqs.items() if len(s) > SHORT_MAX_LEN}, []),
        ("short", {q: s for q, s in seqs.items() if len(s) <= SHORT_MAX_LEN}, mt.SHORT_SEARCH_ARGS),
    ]
    records = {}
    for mode, qs, extra in runs:
        if not qs:
            continue
        fasta, m8 = os.path.join(out, f"queries.{mode}.fasta"), os.path.join(out, f"search.{mode}.m8")
        with open(fasta, "w") as f:
            f.write("".join(f">{q}\n{s}\n" for q, s in qs.items()))
        with tempfile.TemporaryDirectory(dir=out, prefix="mmseqs_tmp_") as tmp:
            subprocess.run(
                [
                    "mmseqs",
                    "easy-search",
                    fasta,
                    db,
                    m8,
                    tmp,
                    "--search-type",
                    "3",
                    "--format-output",
                    mt.MMSEQS_FMT,
                    "--threads",
                    str(threads),
                    "--max-seqs",
                    str(MAX_SEQS),
                ]
                + extra,
                check=True,
                stdout=subprocess.DEVNULL,
            )
        for r in mt.read_m8(m8):
            records.setdefault(r[0], []).append(r)
    return records


def extract(seq, recs, cutoff, cache, dates, db_seqs, cif_ok):
    """Hits of one query in E-value order, as the driver's extract step but with the cutoff in place of the query's
    release date: [(X, identity, qcov, local_identity, n_aligned, manifest row)], Counter of drops."""
    L = len(seq)
    short = L <= SHORT_MAX_LEN
    n = Counter()
    if short and mt.low_complexity(seq, LOWCOMPLEX_PERIOD):
        n["lowcomplex_query"] += 1
        return [], n
    cands = []
    for _, tid, ev, qs, qe, ts, te, qaln, taln in recs:
        qs, qe, ts, te = int(qs), int(qe), int(ts), int(te)
        if qe < qs:
            continue
        pdb_id = tid.split("_", 1)[0]
        rd = dates.get(pdb_id.upper())
        if pdb_id not in cif_ok or rd is None:
            continue
        if not rd < cutoff:
            n["not_before_cutoff"] += 1
            continue
        qaln, taln, how = mt.alignment_against_sequences(qaln, taln, seq, db_seqs[tid], qs, qe, ts, te)
        if how == "bad":
            n["bad_alignment"] += 1
            continue
        if short and mt.low_complexity(seq[qs - 1 : qe], LOWCOMPLEX_PERIOD):
            n["lowcomplex_hit"] += 1
            continue
        res = mt.extract_hit(cache, tid, L, qs, qe, ts, qaln, taln, db_seqs)
        if res is None:
            continue
        X, st = res
        ident, qcov, local, n_aligned = mt.hit_quality(st, L)
        cands.append(
            (
                X,
                ident,
                qcov,
                local,
                n_aligned,
                {
                    "template_id": tid,
                    "release_date": rd,
                    "evalue": ev,
                    "qstart": qs,
                    "qend": qe,
                    "tstart": ts,
                    "tend": te,
                    "aln_len": st["aln_len"],
                    "n_paired": st["n_paired"],
                    "identity": round(ident, 4),
                    "local_identity": round(local, 4),
                    "qcov": round(qcov, 4),
                    "n_aligned": n_aligned,
                    "n_resolved": st["n_resolved"],
                    "n_resname_mismatch": st["n_resname_mismatch"],
                    "tlen": st["tlen"],
                    "tlen_scheme": st["tlen_scheme"],
                    "status": st["status"],
                },
            )
        )
        if len(cands) >= EXTRACT_HITS:
            break
    return cands, n


def exclude_set(text):
    """--exclude ids as a set: the PDB id upper-cased (case-insensitive), a chain id kept as given (case-sensitive:
    11BQ_A and 11BQ_a are different chains)."""
    out = set()
    for x in text.split(","):
        pdb, _, ch = x.strip().partition("_")
        if pdb:
            out.add(pdb.upper() + ("_" + ch if ch else ""))
    return frozenset(out)


def excluded(tid, exclude):
    """True when the hit's PDB_CHAIN id or its PDB entry is in `exclude` (exclude_set())."""
    pdb, _, ch = tid.partition("_")
    return pdb.upper() in exclude or f"{pdb.upper()}_{ch}" in exclude


def usable(cands, L, exclude=frozenset()):
    """(indices of the gate-passing, not excluded hits with no coordinate-identical earlier copy of the same entry,
    {index: root})."""
    ep = {**GATE, "lowcomplex_period": LOWCOMPLEX_PERIOD}
    keep, dup_of = [], {}
    for i, c in enumerate(cands):
        if not mt.gate_pass(c[3], c[4], L, ep) or excluded(c[5]["template_id"], exclude):
            continue
        X, entry = c[0], c[5]["template_id"].split("_", 1)[0].upper()
        m = ~np.isnan(X[:, 0])
        for j in keep:
            Y = cands[j][0]
            same_entry = cands[j][5]["template_id"].split("_", 1)[0].upper() == entry
            if not same_entry or not np.array_equal(m, ~np.isnan(Y[:, 0])):
                continue
            r = agr.kabsch_rmsd(Y[m], X[m]) if m.sum() >= 3 else (0.0 if np.allclose(Y[m], X[m]) else np.inf)
            if r <= agr.DUP_TOL:
                dup_of[i] = j
                break
        else:
            keep.append(i)
    return keep, dup_of


def deal(n_usable, max_templates):
    """{letter: slots}: the loader's interleave (sorted letters, one slot per chain per round) up to max_templates."""
    share = {c: 0 for c in n_usable}
    total, t = 0, 0
    while total < max_templates and any(n > t for n in n_usable.values()):
        for c in sorted(n_usable):
            if n_usable[c] > t and total < max_templates:
                share[c] += 1
                total += 1
        t += 1
    return share


def write_blank(out, letter):
    path = os.path.join(out, f"{letter}{SUFFIX}")
    pd.DataFrame(columns=CSV_COLS).to_csv(path, index=False, compression={"method": "gzip", "mtime": 0})
    return path


def check_csv(path, seq, n_aligned):
    """Register check: rows key the full input sequence (ID suffix and resid 1..L, resname = the sequence), slot k
    has n_aligned[k-1] coordinates, later slots are empty. A header-only file passes with n_aligned == []."""
    df = pd.read_csv(path, keep_default_na=False, na_values=[""], dtype={"ID": str, "resname": str})
    if list(df.columns) != CSV_COLS:
        raise SystemExit(f"{path}: columns differ from the driver's CSV format")
    if not n_aligned:
        if len(df) or df[[c for c in CSV_COLS if c[:2] in ("x_", "y_", "z_")]].notna().any().any():
            raise SystemExit(f"{path}: a blank template must be header-only")
        return
    L = len(seq)
    if (
        len(df) != L
        or [int(i.rsplit("_", 1)[-1]) for i in df.ID] != list(range(1, L + 1))
        or list(df.resid) != list(range(1, L + 1))
        or "".join(df.resname) != seq
    ):
        raise SystemExit(f"{path}: rows do not key the full input sequence ({L} nt)")
    for k in range(1, mt.MAX_TEMPLATES + 1):
        got = int(df[f"x_{k}"].notna().sum())
        want = n_aligned[k - 1] if k <= len(n_aligned) else 0
        if got != want:
            raise SystemExit(f"{path}: slot {k} has {got} coordinates, expected {want}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="predict_rna input JSON (one target) or FASTA of RNA chains")
    ap.add_argument("--cutoff", required=True, help="YYYY-MM-DD; only templates released strictly before this date")
    ap.add_argument("--db", required=True, help="WORK dir of `mmseqs_templates.py build-db` (holds config.json)")
    ap.add_argument("--out", required=True, help="output dir (new or empty)")
    ap.add_argument("--max_templates", type=int, default=4, help="template slots in total across chains (trained: 4)")
    ap.add_argument(
        "--blank_chains",
        default="",
        help="comma-separated chain letters to give a header-only CSV (e.g. chains judged SUSPECT)",
    )
    ap.add_argument(
        "--exclude",
        default="",
        help="comma-separated template ids to drop before slots are dealt: "
        "PDB_CHAIN (one chain; the chain id is case-sensitive) or PDB "
        "(every chain of the entry)",
    )
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cif_cache", default="", help="optional dir for parsed template CIFs, reused across runs")
    a = ap.parse_args()

    try:
        if len(a.cutoff) != 10:
            raise ValueError
        datetime.date.fromisoformat(a.cutoff)
    except ValueError:
        raise SystemExit(f"--cutoff must be YYYY-MM-DD, got {a.cutoff!r}")
    if not 1 <= a.max_templates <= mt.MAX_TEMPLATES:
        raise SystemExit(f"--max_templates must be 1..{mt.MAX_TEMPLATES}")
    if not os.path.isfile(os.path.join(a.db, "config.json")):
        raise SystemExit(f"--db {a.db}: no config.json (make one with mmseqs_templates.py build-db)")
    name, chains, blocks = read_chains(a.input)
    if not chains:
        raise SystemExit(f"{a.input}: no RNA chain")
    for c, s in chains:
        if not s or not s.isupper() or not s.isalpha():
            raise SystemExit(f"chain {c}: sequence must be upper-case letters, got {s[:20]!r}")
    letters = [c for c, _ in chains]
    blank = {c.strip() for c in a.blank_chains.split(",") if c.strip()}
    exclude = exclude_set(a.exclude)
    if blank - set(letters):
        raise SystemExit(f"--blank_chains {sorted(blank - set(letters))} are not RNA chains of the input {letters}")
    if blocks and (blocks[0].get("conditioning") or {}).get("template_cif"):
        raise SystemExit(f"{a.input} carries conditioning.template_cif, which overrides template CSVs; remove it first")
    os.makedirs(a.out, exist_ok=True)
    if os.listdir(a.out):
        raise SystemExit(f"--out {a.out} is not empty")
    out = os.path.abspath(a.out)

    cfg = mt.load_cfg(a.db)
    dates = mt.read_release_dates(cfg["release_dates"])
    db_seqs = mt.read_fasta(cfg["db_fasta"])
    with open(cfg["cif_pdbs"]) as f:
        cif_ok = {line.strip() for line in f if line.strip()}
    cache = mt.TemplateCIFCache(cfg["cif_dir"], a.cif_cache or None)

    # One search per distinct sequence; blank chains whose sequence no other chain shares are not searched.
    qid_of, seqs = {}, {}
    for c, s in chains:
        if c in blank and not any(s == s2 and c2 not in blank for c2, s2 in chains):
            continue
        if s not in qid_of:
            qid_of[s] = f"q{len(qid_of)}"
            seqs[qid_of[s]] = s
    records = run_search(seqs, cfg["db"], out, a.threads) if seqs else {}
    found = {}
    for s, q in qid_of.items():
        cands, drops = extract(s, records.get(q, []), a.cutoff, cache, dates, db_seqs, cif_ok)
        keep, dup_of = usable(cands, len(s), exclude)
        found[s] = (cands, drops, keep, dup_of, len(records.get(q, [])))

    share = deal({c: (0 if c in blank else len(found[s][2])) for c, s in chains}, a.max_templates)
    rows, csv_files = [], {}
    for c, s in chains:
        path = os.path.join(out, f"{c}{SUFFIX}")
        csv_files[c] = path
        if s not in found:
            write_blank(out, c)
            check_csv(path, s, [])
            rows.append({"chain": c, "length": len(s), "status": "blank_requested", "n_slots": 0})
            continue
        cands, drops, keep, dup_of, n_raw = found[s]
        written = keep[: share[c]]
        if written:
            mt.write_chain(out, c, s, [cands[i][:5] for i in written])
            check_csv(path, s, [cands[i][4] for i in written])
        else:
            write_blank(out, c)
            check_csv(path, s, [])
        slot_of = {i: k + 1 for k, i in enumerate(written)}
        ep = {**GATE, "lowcomplex_period": LOWCOMPLEX_PERIOD}
        hits = [
            {
                **cands[i][5],
                "slot": slot_of.get(i, 0),
                "rank": i + 1,
                "gate_pass": int(mt.gate_pass(cands[i][3], cands[i][4], len(s), ep)),
                "dup_of": cands[dup_of[i]][5]["template_id"] if i in dup_of else "",
                "excluded": int(excluded(cands[i][5]["template_id"], exclude)),
            }
            for i in range(len(cands))
        ]
        pd.DataFrame(hits, columns=mt.MANIFEST_COLS + ["dup_of", "excluded"]).to_csv(
            os.path.join(out, f"{c}.hits.tsv"), sep="\t", index=False, lineterminator="\n"
        )
        status = (
            "blank_requested"
            if c in blank
            else "templates"
            if written
            else "no_budget"
            if keep
            else "lowcomplex_query"
            if drops["lowcomplex_query"]
            else "all_excluded"
            if any(h["gate_pass"] and h["excluded"] for h in hits)
            else "no_gate_pass"
        )
        rows.append(
            {
                "chain": c,
                "length": len(s),
                "status": status,
                "n_slots": len(written),
                "n_raw_hits": n_raw,
                "n_not_before_cutoff": drops["not_before_cutoff"],
                "n_extracted": len(cands),
                "n_gate_pass": sum(h["gate_pass"] for h in hits),
                "n_dup": len(dup_of),
                "n_excluded": sum(h["excluded"] for h in hits),
                "templates": ",".join(
                    f"{cands[i][5]['template_id']}:{cands[i][5]['release_date']}:"
                    f"{cands[i][5]['local_identity']}:{cands[i][4]}"
                    for i in written
                ),
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(out, "summary.tsv"), sep="\t", index=False, lineterminator="\n")

    cond = {"template_csv_files": csv_files, "template_max_slots": a.max_templates, "template_gate": "eval"}
    with open(os.path.join(out, "conditioning.json"), "w") as f:
        json.dump(cond, f, indent=1)
    if blocks is not None:
        blk = blocks[0]
        old = {k: v for k, v in (blk.get("conditioning") or {}).items() if not k.startswith("template_")}
        blk["conditioning"] = {**old, **cond}
        with open(os.path.join(out, "input_templates.json"), "w") as f:
            json.dump(blocks, f, indent=2)
    version = subprocess.run(["mmseqs", "version"], capture_output=True, text=True).stdout.strip() if seqs else ""
    with open(os.path.join(out, "run_info.json"), "w") as f:
        json.dump(
            {
                "input": os.path.abspath(a.input),
                "name": name,
                "cutoff": a.cutoff,
                "db": os.path.abspath(a.db),
                "db_config": cfg,
                "max_templates": a.max_templates,
                "blank_chains": sorted(blank),
                "exclude": sorted(exclude),
                "chains": dict(chains),
                "mmseqs_version": version,
                "max_seqs": MAX_SEQS,
                "short_max_len": SHORT_MAX_LEN,
                "short_search_args": mt.SHORT_SEARCH_ARGS,
                "lowcomplex_period": LOWCOMPLEX_PERIOD,
                "extract_hits": EXTRACT_HITS,
                **GATE,
                "dup_tol": agr.DUP_TOL,
            },
            f,
            indent=1,
        )
    with pd.option_context("display.width", 200, "display.max_colwidth", 120):
        print(summary.to_string(index=False))
    print(f"wrote {len(chains)} template CSVs ({int(summary.n_slots.sum())} slots in total) -> {out}")


if __name__ == "__main__":
    main()
