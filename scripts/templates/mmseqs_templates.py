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

"""MMseqs RNA training-template driver (an adapted template recipe with a chain-ID fix).

Recipe (reproduces the source recipe's template-ID lists with the defaults --max-seqs 300, --short-max-len 0):
  * mmseqs easy-search --search-type 3 with default sensitivity / k-mer / E-value and --max-seqs (default 300 = mmseqs'
    own default), queries vs a DB of ALL chains of the unfiltered metadata (pdb_seqres_NA.fasta);
  * short-chain mode (--short-max-len N > 0): queries of <= N nt are searched ONLY with -k 9 --mask 0 -e 10 (same
    --max-seqs) and use those hits alone, in mmseqs output order (the default k-mer finds nothing for <= 20 nt and
    masking hides homopolymers). In that mode a low-complexity query (repeat_fraction >= LOWCOMPLEX_FRAC) gets no hits, and
    a hit whose aligned query segment is low-complexity is dropped. --lowcomplex-period 2 (default, the r2 recipe)
    flags homopolymers AND dinucleotide repeats; 1 flags homopolymers only (the period-2 part also removes near-native
    templates of (CG)n-type duplexes);
  * in mmseqs output order (E-value ascending) drop reverse-strand hits
    (qend < qstart), hits with no CIF or no release date, hits not released strictly before the query's release date
    (for an eval set: the per-target cutoff), and, with --exclude-templates, the query's listed template PDBs;
  * gate-then-cap: extract up to --extract-hits hits (default 40; the r3 and eval builds use 200). Every
    extracted hit gets gate_pass = the loader's gate (local_identity >= --gate-local-identity AND n_aligned >=
    min(--gate-min-aligned, ceil(--gate-min-aligned-frac * L)) AND n_aligned > 0, on the values as written). The 40
    slots take the first 40 extracted hits; with --gate-first the gate-passing hits come first (E-value order), then
    the failing ones (E-value order). The manifest lists every extracted hit;
  * an alignment must spell the real query and DB sequences (gap-stripped qaln == query[qstart-1:qend], taln ==
    target[tstart-1:tend]); mmseqs 18.8cc5c sometimes writes both strings one column too long, and the driver repairs
    that by cutting the last column when this makes both exact; any other mismatch drops the hit (counted per query);
  * each query position aligned to a template residue gets that residue's C1' (template frame),
    NaN where unaligned or unresolved.

Chain-ID fix: the source recipe reads the template sequence by AUTHOR strand (pdbx_poly_seq_scheme.pdb_strand_id)
but selects coordinates by LABEL chain (use_author_fields=False, chain_id == author id). Here each
poly_seq_scheme row of the author strand is resolved to its (asym_id, seq_id) and the C1' is looked up
under that label chain, so the coordinates always come from the named author chain.

Scheme guard: template index i maps to the i-th distinct (asym_id, seq_id) of the strand's poly_seq_scheme rows
(microheterogeneity duplicates collapse to one position). If that count differs from the DB FASTA length, or a
position's residue letter(s) disagree with the FASTA letter (X on either side always agrees), the hit keeps its slot
but gets no coordinates (status scheme_mismatch). A CIF that cannot be parsed after one retry gives status
cif_parse_error (never cached; `check` fails on it).

Output per query chain (OUTDIR):
  {PDB}_{auth}.templates.csv.gz  ID,resname,resid,x_1,y_1,z_1..x_40,y_40,z_40,identity_1..40,qcov_1..40,
                                  local_identity_1..40,n_aligned_1..40
      identity_k       = identical aligned columns / L. Letters are uppercased, T==U, and every non-ACGU letter becomes
                         X, so X==X counts as identical (an N/X or modified letter in the query matches any N/X or
                         modified letter in the template), which inflates identity where such letters are common.
      qcov_k           = query positions with a template C1' in slot k / L
      local_identity_k = identical aligned columns / n_paired (query positions aligned to a template residue), same
                         letter convention; does not penalise a fragment hit
      n_aligned_k      = query positions aligned to a template residue with a resolved C1' (= the slot's non-NaN rows)
      all four constant down a slot's rows, NaN for slots with no hit.
  {PDB}_{auth}.hits.tsv           one row per EXTRACTED hit (MANIFEST_COLS; n_paired = local_identity denominator,
                                  n_aligned == n_resolved). slot = 1..40 for the written slots (rows in slot order
                                  first), 0 for extracted hits not written (rows after, in rank order); rank = 1-based
                                  E-value order among extracted hits; gate_pass = 0/1. With the default extract options
                                  every row is a slot and slot == rank (older manifests lack rank/gate_pass). status: ok |
                                  ok_dedup (microheterogeneity rows collapsed, sequences agree) | scheme_mismatch |
                                  strand_missing | scheme_missing | cif_parse_error; every status other than
                                  ok/ok_dedup leaves the slot empty.

Subcommands:
  make-queries  metadata CSV (+ optional PDB list) -> query TSV (pdb_id, auth_chain_id, sequence, release_date)
  build-db      DB FASTA + release-date CSV (or one unfiltered metadata CSV) + CIF dir
                -> WORK/db (mmseqs createdb --dbtype 2) + WORK/config.json
  search        --queries Q.tsv --n-shards N [--max-seqs M] [--short-max-len S] [extract options]: write shards +
                per-shard LSF job scripts + WORK/submit.sh; every option is recorded in WORK/run_info.json and read by
                the shard runs and check (refuses a WORK with m8/done/tmp files unless --resume and the same
                queries/n-shards/out/options). Extract options: --extract-hits, --gate-first, --gate-local-identity,
                --gate-min-aligned, --gate-min-aligned-frac, --lowcomplex-period, --exclude-templates TSV (query_id,
                exclude_pdb; copied into WORK). Their defaults reproduce the r2 outputs.
                --shard K: run mmseqs easy-search for one shard (two searches in short-chain mode, one m8)
  extract       --shard K --out OUTDIR: write the per-chain CSVs for one shard (template CIF parses are
                cached in WORK/cif_cache, one pickle per PDB, shared across shards)
  check         validate every output file of WORK against its query + hits manifest; also lists chains with zero
                templates and slots left empty despite a hit; in short-chain mode a low-complexity query must have
                no slot and no kept hit may cover a low-complexity query segment; recomputes gate_pass and the slot
                order from the manifest; no hit may be an excluded template; exits 1 on any problem or
                cif_parse_error
"""

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import pickle
import subprocess
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd

MAX_TEMPLATES = 40
MMSEQS_FMT = "query,target,evalue,qstart,qend,tstart,tend,qaln,taln"
HIT_COLS = [
    "slot",
    "template_id",
    "release_date",
    "evalue",
    "qstart",
    "qend",
    "tstart",
    "tend",
    "aln_len",
    "n_paired",
    "identity",
    "local_identity",
    "qcov",
    "n_aligned",
    "n_resolved",
    "n_resname_mismatch",
    "tlen",
    "tlen_scheme",
    "status",
]
MANIFEST_COLS = HIT_COLS + ["rank", "gate_pass"]
# Per-slot quality columns of the templates CSV, in file order (each constant down a slot's rows, NaN with no hit).
QUALITY_COLS = ("identity", "qcov", "local_identity", "n_aligned")
OK_STATUS = ("ok", "ok_dedup")
# -P / -q of the generated submit.sh: the site's project and CPU queue, read when it runs
LSF_ARGS = (
    '-P "${NUCLEO_LSF_PROJECT:?set NUCLEO_LSF_PROJECT (.env)}" -q "${NUCLEO_CPU_QUEUE:?set NUCLEO_CPU_QUEUE (.env)}"'
)
DEFAULT_MAX_SEQS = 300  # mmseqs' own default and the source recipe's
SHORT_SEARCH_ARGS = ["-k", "9", "--mask", "0", "-e", "10"]  # short-chain mode
LOWCOMPLEX_FRAC = 0.8  # repeat_fraction at or above this = low-complexity (short-chain mode only)
# Extract options recorded in run_info.json; these defaults (also for WORKs planned before the options existed)
# reproduce the r2 outputs. The gate values are the training loader's gate and only order slots with gate_first.
EXTRACT_DEFAULTS = {
    "extract_hits": MAX_TEMPLATES,
    "gate_first": False,
    "gate_local_identity": 0.9,
    "gate_min_aligned": 25,
    "gate_min_aligned_frac": 0.8,
    "lowcomplex_period": 2,
    "exclude_templates_sha256": "",
}
CACHE_VERSION = 2  # 2: strands carry mon_id (scheme guard); older pickles are re-parsed
SCRIPT = os.path.abspath(__file__)
csv.field_size_limit(10**9)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def read_fasta(path):
    """{first word of each header: sequence} of a FASTA file."""
    seqs, name, buf = {}, None, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if name is not None:
                    seqs[name] = "".join(buf)
                name, buf = line[1:].split()[0], []
            elif line:
                buf.append(line)
    if name is not None:
        seqs[name] = "".join(buf)
    return seqs


def read_release_dates(path):
    with open(path, newline="") as f:
        return {r["Entry ID"].upper(): r["Release Date"] for r in csv.DictReader(f)}


def read_m8(path):
    """Records (9 fields, MMSEQS_FMT) of an easy-search output file.

    mmseqs 18.8cc5c sometimes writes both alignment strings one column too long, appending the next character of each
    sequence buffer. When the alignment reaches the query end that character is the buffer's newline, so the record is
    split: `...qaln\\n` + `\\ttaln` (+ `\\n` when taln also reached the target end, giving a blank line). It shows
    up on long alignments (e.g. the 18S rRNAs 7A01_K3, 9Y4H_B2). The parser rejoins a split record and trims taln to
    len(qaln) (the extra target character, if any, is the last one); the record must then hold exactly qend-qstart+1
    and tend-tstart+1 residues. The unsplit form of the defect (one extra residue column on
    both sides) is returned as written; extract repairs it against the real sequences (alignment_against_sequences).
    Any other malformed line raises."""
    with open(path) as f:
        lines = f.read().split("\n")
    out, i = [], 0
    while i < len(lines):
        parts = lines[i].split("\t")
        i += 1
        if parts == [""]:
            continue
        if len(parts) == 8 and i < len(lines) and lines[i].startswith("\t") and lines[i].count("\t") == 1:
            parts.append(lines[i][1:][: len(parts[7])])
            i += 1
            qs, qe, ts, te = (int(x) for x in parts[3:7])
            if (
                len(parts[8]) != len(parts[7])
                or sum(c != "-" for c in parts[7]) != abs(qe - qs) + 1
                or sum(c != "-" for c in parts[8]) != abs(te - ts) + 1
            ):
                raise ValueError(f"{path}:{i}: rejoined split m8 record has inconsistent alignment strings")
        if len(parts) != 9:
            raise ValueError(f"{path}:{i}: malformed m8 line with {len(parts)} fields")
        out.append(parts)
    return out


def read_queries(path):
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    df["pdb_id"] = df["pdb_id"].str.upper()
    df["query_id"] = df["pdb_id"] + "_" + df["auth_chain_id"]
    if df["query_id"].duplicated().any():
        raise SystemExit(f"duplicate query ids in {path}: {df.loc[df.query_id.duplicated(), 'query_id'].tolist()[:5]}")
    return df


def find_cif(cif_dir, pdb_id):
    """The path of the structure file of `pdb_id` in `cif_dir` (.cif or .cif.gz, either case), or None."""
    # Same candidate order as the source recipe.
    for name in (
        f"{pdb_id}.cif.gz",
        f"{pdb_id}.cif",
        f"{pdb_id.upper()}.cif.gz",
        f"{pdb_id.lower()}.cif",
        f"{pdb_id.upper()}.cif",
        f"{pdb_id.lower()}.cif.gz",
    ):
        p = os.path.join(cif_dir, name)
        if os.path.isfile(p):
            return p
    return None


def norm_letter(c):
    c = c.upper().replace("T", "U")
    return c if c in "ACGU" else "X"


def repeat_fraction(seq, period=2):
    """Share of positions explained by the best repeat of the given period, letters as norm_letter.
    period 2 (r2 recipe): (count of the most common letter at even positions + at odd positions) / L; 1.0 for a
    homopolymer or a pure dinucleotide repeat (UUUU..., GCGC..., UAUA...). period 1 (r3, homopolymer only): count of
    the most common letter / L. A period-1 value never exceeds the period-2 value."""
    s = [norm_letter(c) for c in seq]
    return sum(max(Counter(s[i::period]).values()) for i in range(min(period, len(s)))) / len(s) if s else 0.0


def low_complexity(seq, period=2):
    return repeat_fraction(seq, period) >= LOWCOMPLEX_FRAC


def gate_pass(local_identity, n_aligned, L, ep):
    """The loader's template gate (PerChainTemplateFeaturizer: gate feature local_identity, template_min_aligned,
    template_min_aligned_frac, all-NaN slots skipped) on the values as written to the CSV (local identity rounded to
    4 dp)."""
    floor = ep["gate_min_aligned"]
    if ep["gate_min_aligned_frac"]:
        floor = min(floor, math.ceil(round(ep["gate_min_aligned_frac"] * L, 6)))
    return n_aligned > 0 and n_aligned >= floor and round(local_identity, 4) >= ep["gate_local_identity"]


def alignment_against_sequences(qaln, taln, qseq, tseq, qstart, qend, tstart, tend):
    """(qaln, taln, 'exact' | 'repaired') when the gap-stripped strings spell query[qstart-1:qend] and
    target[tstart-1:tend] (uppercase, T == U, X == N == any non-ACGU letter); (None, None, 'bad') otherwise.

    'repaired': mmseqs 18.8cc5c sometimes writes each string with ONE extra trailing residue (the next character of its
    sequence buffer). Usually both sit in an extra last column, but when the alignment ends in a gap run the target's
    extra residue sits before it (e.g. 8UKB_L5 vs 7A01_e2). The last residue of each string is
    turned into a gap and all-gap columns are dropped; the result must then be exact."""

    def same(aln, seq, a, b):
        return [norm_letter(c) for c in aln if c != "-"] == [norm_letter(c) for c in seq[a - 1 : b]]

    def drop_last_residue(aln):
        i = max((j for j, c in enumerate(aln) if c != "-"), default=None)
        return aln if i is None else aln[:i] + "-" + aln[i + 1 :]

    if len(qaln) == len(taln) and same(qaln, qseq, qstart, qend) and same(taln, tseq, tstart, tend):
        return qaln, taln, "exact"
    cols = [(a, b) for a, b in zip(drop_last_residue(qaln), drop_last_residue(taln)) if (a, b) != ("-", "-")]
    qa, ta = "".join(a for a, _ in cols), "".join(b for _, b in cols)
    if len(qaln) == len(taln) and same(qa, qseq, qstart, qend) and same(ta, tseq, tstart, tend):
        return qa, ta, "repaired"
    return None, None, "bad"


_CCD_LETTER = {}


def residue_letter(res_name):
    """Parent nucleotide letter of a residue name (modified residues via the CCD one-letter code)."""
    if res_name in ("A", "C", "G", "U"):
        return res_name
    if res_name in ("DA", "DC", "DG", "DT", "DU"):
        return norm_letter(res_name[1])
    if res_name not in _CCD_LETTER:
        import biotite.structure.info as info

        letter = "X"
        try:
            col = info.get_from_ccd("chem_comp", res_name, "one_letter_code")
            letter = norm_letter(str(col.as_array()[0])) if col is not None else "X"
            if letter == "X":  # e.g. 1RN: one-letter code '?', parent U
                par = info.get_from_ccd("chem_comp", res_name, "mon_nstd_parent_comp_id")
                par = str(par.as_array()[0]) if par is not None else "?"
                if par not in ("?", res_name):
                    letter = residue_letter(par)
        except Exception:
            pass
        _CCD_LETTER[res_name] = letter
    return _CCD_LETTER[res_name]


def map_strand(asym, seq_id, mon_id, tseq):
    """DB FASTA index -> (asym_id, seq_id) key of the author strand, or None when the poly_seq_scheme rows disagree with
    the FASTA. Duplicate (asym_id, seq_id) rows (microheterogeneity) collapse to one position, which agrees if any of its
    residue letters equals the FASTA letter; X on either side always agrees. Returns (keys or None, status)."""
    index, keys, letters = {}, [], []
    for a, s, m in zip(asym, seq_id, mon_id):
        k = (str(a), int(s))
        if k not in index:
            index[k] = len(keys)
            keys.append(k)
            letters.append(set())
        letters[index[k]].add(residue_letter(str(m)))
    if len(keys) != len(tseq):
        return None, "scheme_mismatch"
    for c, alts in zip(tseq, letters):
        c = norm_letter(c)
        if c != "X" and "X" not in alts and c not in alts:
            return None, "scheme_mismatch"
    return keys, ("ok" if len(keys) == len(asym) else "ok_dedup")


class TemplateCIFCache:
    """Per-PDB parse cache: author strand -> poly_seq_scheme rows + C1' coordinates by (asym_id, seq_id).
    Kept in memory and, with disk_dir, as one pickle per PDB shared by every shard of a WORK dir.
    A parse error is retried once; only successful parses are written to disk."""

    def __init__(self, cif_dir, disk_dir=None):
        self.cif_dir = cif_dir
        self.disk_dir = disk_dir
        self.data = {}
        self.maps = {}
        if disk_dir:
            os.makedirs(disk_dir, exist_ok=True)

    def get(self, pdb_id):
        """The parsed record of `pdb_id`: from memory, else from the on-disk pickle of the current cache version,
        else parsed from its CIF (and pickled when the parse succeeds).
        """
        if pdb_id not in self.data:
            p = os.path.join(self.disk_dir, f"{pdb_id}.pkl") if self.disk_dir else None
            rec = None
            if p and os.path.exists(p):
                try:
                    with open(p, "rb") as f:
                        rec = pickle.load(f)
                except (OSError, EOFError, pickle.UnpicklingError) as exc:
                    # ESTALE when another shard os.replace()d the pickle mid-read; re-parse instead.
                    log(f"cache read failed {p}: {type(exc).__name__}: {exc}; re-parsing the CIF")
                if rec is not None and rec.get("version") != CACHE_VERSION:
                    rec = None
            if rec is None:
                rec = self._parse(pdb_id)
                if p and rec["status"] == "ok":
                    tmp = f"{p}.{os.getpid()}.tmp"
                    with open(tmp, "wb") as f:
                        pickle.dump(rec, f, protocol=4)
                    os.replace(tmp, p)
            self.data[pdb_id] = rec
        return self.data[pdb_id]

    def strand_map(self, template_id, auth, tseq):
        """map_strand for one DB chain, memoised (the PDB must already be loaded with status ok)."""
        if template_id not in self.maps:
            asym, seq_id, mon_id = self.data[template_id.split("_", 1)[0]]["strands"][auth]
            self.maps[template_id] = map_strand(asym, seq_id, mon_id, tseq)
        return self.maps[template_id]

    def _parse(self, pdb_id):
        for attempt in (1, 2):
            try:
                return self._parse_once(pdb_id)
            except Exception as exc:
                log(f"CIF parse error {pdb_id} (attempt {attempt}/2): {type(exc).__name__}: {exc}")
                if attempt == 1:
                    time.sleep(5)
        return {"status": "cif_parse_error", "version": CACHE_VERSION}

    def _parse_once(self, pdb_id):
        import biotite.structure.io.pdbx as pdbx

        path = find_cif(self.cif_dir, pdb_id)
        if path is None:
            raise FileNotFoundError(f"no CIF for {pdb_id} in {self.cif_dir}")
        if path.endswith(".gz"):
            with gzip.open(path, "rt") as f:
                cif = pdbx.CIFFile.read(f)
        else:
            cif = pdbx.CIFFile.read(path)
        block = cif.block
        if "pdbx_poly_seq_scheme" not in block:
            return {"status": "scheme_missing", "version": CACHE_VERSION}
        sch = block["pdbx_poly_seq_scheme"]
        strand = sch["pdb_strand_id"].as_array(str)
        asym = sch["asym_id"].as_array(str)
        mon = sch["mon_id"].as_array(str)
        seq_raw = sch["seq_id"].as_array(str)
        seq_id = np.array([int(s) if s.isdigit() else 0 for s in seq_raw], dtype=np.int64)
        # Same atom selection as the original recipe: model 1, label fields, biotite altloc="first",
        # first atom per (chain, residue) kept.
        st = pdbx.get_structure(cif, model=1, use_author_fields=False)
        c1 = st[st.atom_name == "C1'"]
        coords = {}
        for ch, rid, rn, xyz in zip(c1.chain_id, c1.res_id, c1.res_name, c1.coord):
            key = (str(ch), int(rid))
            if key not in coords:
                coords[key] = (str(rn), np.asarray(xyz, dtype=np.float64))
        strands = {}
        for s in np.unique(strand):
            m = strand == s
            strands[str(s)] = (asym[m], seq_id[m], mon[m])
        return {"status": "ok", "strands": strands, "coords": coords, "version": CACHE_VERSION}


def extract_hit(cache, template_id, L, qstart, qend, tstart, qaln, taln, db_seqs):
    """Map one alignment onto the query. Returns (coords (L,3) NaN-filled, stats dict) or None to skip."""
    # The original recipe skips a template when the rebuilt query alignment does not span exactly L residues.
    if (qstart - 1) + sum(c != "-" for c in qaln) + (L - qend) != L:
        return None
    pdb_id, auth = template_id.split("_", 1)
    rec = cache.get(pdb_id)
    X = np.full((L, 3), np.nan)
    stats = {
        "aln_len": len(qaln),
        "n_paired": 0,
        "n_ident": 0,
        "n_resolved": 0,
        "n_resname_mismatch": 0,
        "tlen": len(db_seqs[template_id]),
        "tlen_scheme": -1,
        "status": rec["status"],
    }
    rows = None
    if rec["status"] == "ok":
        if auth not in rec["strands"]:
            stats["status"] = "strand_missing"
        else:
            stats["tlen_scheme"] = len(rec["strands"][auth][0])
            rows, stats["status"] = cache.strand_map(template_id, auth, db_seqs[template_id])
    qi, ti = qstart - 1, tstart - 1
    for a, b in zip(qaln, taln):
        if a != "-" and b != "-":
            stats["n_paired"] += 1
            tl = norm_letter(b)
            stats["n_ident"] += int(norm_letter(a) == tl)
            if rows is not None:
                hit = rec["coords"].get(rows[ti])
                if hit is not None:
                    X[qi] = hit[1]
                    stats["n_resolved"] += 1
                    stats["n_resname_mismatch"] += int(residue_letter(hit[0]) != tl)
        if a != "-":
            qi += 1
        if b != "-":
            ti += 1
    return X, stats


def hit_quality(stats, L):
    """Per-slot quality values (QUALITY_COLS order) of one extract_hit result for a query of length L."""
    local = stats["n_ident"] / stats["n_paired"] if stats["n_paired"] else 0.0
    return stats["n_ident"] / L, stats["n_resolved"] / L, local, stats["n_resolved"]


def write_chain(out_dir, qid, seq, slots):
    """slots: list of (X (L,3), identity, qcov, local_identity, n_aligned). Writes the templates CSV.gz atomically."""
    L = len(seq)
    cols = {"ID": [f"{qid}_{i + 1}" for i in range(L)], "resname": list(seq), "resid": np.arange(1, L + 1)}
    for k in range(MAX_TEMPLATES):
        X = slots[k][0] if k < len(slots) else np.full((L, 3), np.nan)
        X = np.round(X, 3)
        cols[f"x_{k + 1}"], cols[f"y_{k + 1}"], cols[f"z_{k + 1}"] = X[:, 0], X[:, 1], X[:, 2]
    for idx, name in enumerate(QUALITY_COLS, start=1):
        for k in range(MAX_TEMPLATES):
            v = round(slots[k][idx], 4) if k < len(slots) else np.nan
            cols[f"{name}_{k + 1}"] = np.full(L, v)
    path = os.path.join(out_dir, f"{qid}.templates.csv.gz")
    tmp = path + ".tmp"
    pd.DataFrame(cols).to_csv(tmp, index=False, compression={"method": "gzip", "mtime": 0})
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- subcommands
def cmd_make_queries(args):
    usecols = ["pdb_id", "auth_chain_id", "sequence", "temporal_cutoff"]
    df = pd.read_csv(args.metadata, usecols=usecols, dtype=str, keep_default_na=False)
    if args.pdb_list:
        keep = {l.strip().upper() for l in open(args.pdb_list) if l.strip()}
        df = df[df["pdb_id"].str.upper().isin(keep)]
        missing = keep - set(df["pdb_id"].str.upper())
        log(f"pdb list {len(keep)} entries; {len(missing)} have no metadata rows", sorted(missing)[:10])
    df = df.rename(columns={"temporal_cutoff": "release_date"})[["pdb_id", "auth_chain_id", "sequence", "release_date"]]
    df.to_csv(args.out, sep="\t", index=False, lineterminator="\n")
    log(f"wrote {len(df)} queries ({df.pdb_id.nunique()} PDBs) -> {args.out}")


def cmd_build_db(args):
    os.makedirs(os.path.join(args.work, "db"), exist_ok=True)
    if args.metadata:
        # Unfiltered chain metadata -> the DB FASTA and the release-date CSV under WORK/db.
        m = pd.read_csv(
            args.metadata,
            usecols=["target_id", "pdb_id", "sequence", "temporal_cutoff"],
            dtype=str,
            keep_default_na=False,
        )
        args.fasta = os.path.join(args.work, "db", "db.fasta")
        args.release_dates = os.path.join(args.work, "db", "release_dates.csv")
        with open(args.fasta, "w") as f:
            for t, s in zip(m.target_id, m.sequence):
                f.write(f">{t}\n{s}\n")
        d = m.drop_duplicates("pdb_id")[["pdb_id", "temporal_cutoff"]]
        d.columns = ["Entry ID", "Release Date"]
        d.to_csv(args.release_dates, index=False, lineterminator="\n")
    elif not (args.fasta and args.release_dates):
        raise SystemExit("build-db needs --metadata or both --fasta and --release-dates")
    cfg = {
        "db_fasta": os.path.abspath(args.fasta),
        "release_dates": os.path.abspath(args.release_dates),
        "cif_dir": os.path.abspath(args.cif_dir),
        "db": os.path.join(os.path.abspath(args.work), "db", "seqdb"),
    }
    seqs = read_fasta(args.fasta)
    dates = read_release_dates(args.release_dates)
    pdbs = {t.split("_", 1)[0] for t in seqs}
    # The CIF presence test is made once here and recorded, so a transient NFS miss during extract cannot drop a hit.
    with_cif = sorted(p for p in pdbs if find_cif(args.cif_dir, p) is not None)
    cfg["cif_pdbs"] = os.path.join(os.path.abspath(args.work), "db", "cif_pdbs.txt")
    with open(cfg["cif_pdbs"], "w") as f:
        f.write("".join(f"{p}\n" for p in with_cif))
    log(
        f"DB {len(seqs)} chains / {len(pdbs)} PDBs; release dates for {len({p.upper() for p in pdbs} & set(dates))}; "
        f"CIFs for {len(with_cif)}"
    )
    subprocess.run(
        ["mmseqs", "createdb", cfg["db_fasta"], cfg["db"], "--dbtype", "2"], check=True, stdout=subprocess.DEVNULL
    )
    cfg["mmseqs_version"] = subprocess.run(["mmseqs", "version"], capture_output=True, text=True).stdout.strip()
    with open(os.path.join(args.work, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    log("wrote", os.path.join(args.work, "config.json"))


def load_cfg(work):
    with open(os.path.join(work, "config.json")) as f:
        return json.load(f)


def shard_paths(work, k):
    """The paths of shard `k` under `work`: query TSV, FASTA, hits (m8), scratch and done marker."""
    tag = f"shard_{k:04d}"
    return {
        "tsv": os.path.join(work, "shards", f"{tag}.tsv"),
        "fasta": os.path.join(work, "shards", f"{tag}.fasta"),
        "m8": os.path.join(work, "m8", f"{tag}.m8"),
        "tmp": os.path.join(work, "tmp", tag),
        "done": os.path.join(work, "done", f"{tag}.tsv"),
        "job": os.path.join(work, "jobs", f"{tag}.sh"),
        "log": os.path.join(work, "logs", f"{tag}.%J.log"),
    }


def search_params(work):
    """(max_seqs, short_max_len) recorded by the planning run; the defaults when the WORK did not record them."""
    info = json.load(open(os.path.join(work, "run_info.json")))
    return int(info.get("max_seqs", DEFAULT_MAX_SEQS)), int(info.get("short_max_len", 0))


def extract_params(work):
    """EXTRACT_DEFAULTS overridden by the values recorded in run_info.json."""
    info = json.load(open(os.path.join(work, "run_info.json")))
    return {k: info.get(k, v) for k, v in EXTRACT_DEFAULTS.items()}


def read_exclusions(work, ep):
    """query_id -> set of excluded template PDB ids (upper case) from WORK/exclude_templates.tsv; {} when none was
    given. The file must still match the sha256 recorded at planning."""
    if not ep["exclude_templates_sha256"]:
        return {}
    path = os.path.join(work, "exclude_templates.tsv")
    if hashlib.sha256(open(path, "rb").read()).hexdigest() != ep["exclude_templates_sha256"]:
        raise SystemExit(f"{path} changed since planning (sha256 differs from run_info.json)")
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    out = {}
    for qid, p in zip(df.query_id, df.exclude_pdb):
        out.setdefault(qid, set()).add(p.upper())
    return out


def run_shard_search(work, cfg, k, threads):
    """mmseqs easy-search for one shard into its m8. Short-chain mode: queries of <= short_max_len nt are searched with
    SHORT_SEARCH_ARGS, the rest with the defaults, and the two outputs (disjoint queries) are concatenated."""
    p = shard_paths(work, k)
    max_seqs, short_max_len = search_params(work)
    os.makedirs(os.path.dirname(p["m8"]), exist_ok=True)
    seqs = read_fasta(p["fasta"])
    runs = [("default", p["fasta"], [q for q, s in seqs.items() if len(s) > short_max_len], [])]
    if short_max_len:
        runs.append(("short", None, [q for q, s in seqs.items() if len(s) <= short_max_len], SHORT_SEARCH_ARGS))
    parts = []
    for mode, fasta, qids, extra in runs:
        if not qids:
            continue
        if short_max_len:
            fasta = f"{p['fasta'][: -len('.fasta')]}.{mode}.fasta"
            with open(fasta, "w") as f:
                f.write("".join(f">{q}\n{seqs[q]}\n" for q in qids))
        out = f"{p['m8']}.{mode}.tmp"
        t0 = time.time()
        subprocess.run(
            [
                "mmseqs",
                "easy-search",
                fasta,
                cfg["db"],
                out,
                f"{p['tmp']}_{mode}" if short_max_len else p["tmp"],
                "--search-type",
                "3",
                "--format-output",
                MMSEQS_FMT,
                "--threads",
                str(threads),
                "--max-seqs",
                str(max_seqs),
            ]
            + extra,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        log(
            f"shard {k}: mmseqs {mode} ({len(qids)} queries, --max-seqs {max_seqs} {' '.join(extra)}) "
            f"{time.time() - t0:.0f}s"
        )
        parts.append(out)
    with open(p["m8"] + ".tmp", "w") as f:
        for part in parts:
            text = open(part).read()
            f.write(text if not text or text.endswith("\n") else text + "\n")
    os.replace(p["m8"] + ".tmp", p["m8"])
    for part in parts:
        os.remove(part)
    log(f"shard {k} -> {p['m8']}")


def cmd_search(args):
    work = os.path.abspath(args.work)
    cfg = load_cfg(work)
    if args.shard is not None:
        run_shard_search(work, cfg, args.shard, args.threads)
        return
    q = read_queries(args.queries)
    n = min(args.n_shards, len(q))
    out_dir = os.path.abspath(args.out)
    qtext = q.to_csv(
        sep="\t", index=False, lineterminator="\n", columns=["pdb_id", "auth_chain_id", "sequence", "release_date"]
    )
    if args.extract_hits < MAX_TEMPLATES:
        raise SystemExit(f"--extract-hits must be >= {MAX_TEMPLATES}")
    ex_text = ""
    if args.exclude_templates:
        ex = pd.read_csv(args.exclude_templates, sep="\t", dtype=str, keep_default_na=False)
        if list(ex.columns) != ["query_id", "exclude_pdb"] or not set(ex.query_id) <= set(q.query_id):
            raise SystemExit(
                f"{args.exclude_templates}: need columns query_id, exclude_pdb with query ids of {args.queries}"
            )
        ex_text = ex.to_csv(sep="\t", index=False, lineterminator="\n")
    ep = {
        "extract_hits": args.extract_hits,
        "gate_first": args.gate_first,
        "gate_local_identity": args.gate_local_identity,
        "gate_min_aligned": args.gate_min_aligned,
        "gate_min_aligned_frac": args.gate_min_aligned_frac,
        "lowcomplex_period": args.lowcomplex_period,
        "exclude_templates_sha256": hashlib.sha256(ex_text.encode()).hexdigest() if ex_text else "",
    }
    # Shard content and done markers depend on the query rows (order included), the shard count, OUTDIR and (when not
    # the defaults, so older WORKs keep their fingerprint) the search and extract options.
    params = (
        ""
        if (args.max_seqs, args.short_max_len) == (DEFAULT_MAX_SEQS, 0)
        else f"\nmax_seqs={args.max_seqs}\nshort_max_len={args.short_max_len}"
    )
    params += "".join(f"\n{k}={v}" for k, v in ep.items() if v != EXTRACT_DEFAULTS[k])
    fingerprint = hashlib.sha256(f"{qtext}\n{n}\n{out_dir}{params}".encode()).hexdigest()
    started = [
        d for d in ("m8", "done", "tmp") if os.path.isdir(os.path.join(work, d)) and os.listdir(os.path.join(work, d))
    ]
    if started:
        info = os.path.join(work, "run_info.json")
        prev = json.load(open(info)).get("fingerprint") if os.path.exists(info) else None
        if not args.resume:
            raise SystemExit(
                f"{work} already has {'/'.join(started)} files from an earlier search. Use a fresh WORK, "
                "or --resume to continue that same run."
            )
        if prev != fingerprint:
            raise SystemExit(
                f"--resume refused: queries, --n-shards or --out differ from the run recorded in {info} "
                "(or it predates fingerprints). Use a fresh WORK."
            )
        log(f"--resume: fingerprint matches {info}; done shards are kept")
    with open(os.path.join(work, "queries.tsv"), "w") as f:
        f.write(qtext)
    if ex_text:
        with open(os.path.join(work, "exclude_templates.tsv"), "w") as f:
            f.write(ex_text)
    for d in ("shards", "m8", "tmp", "done", "jobs", "logs"):
        os.makedirs(os.path.join(work, d), exist_ok=True)
    for k in range(n):
        p = shard_paths(work, k)
        sub = q.iloc[k::n]  # strided so long chains spread over shards
        sub.to_csv(
            p["tsv"],
            sep="\t",
            index=False,
            lineterminator="\n",
            columns=["pdb_id", "auth_chain_id", "sequence", "release_date"],
        )
        with open(p["fasta"], "w") as f:
            for qid, s in zip(sub.query_id, sub.sequence):
                f.write(f">{qid}\n{s}\n")
        with open(p["job"], "w") as f:
            f.write(
                "#!/bin/bash\n"
                'eval "$(mamba shell hook --shell bash)"\nmamba activate nucleo\n'
                "set -euo pipefail\nexport OMP_NUM_THREADS=1\n"
                f"[ -s {p['done']} ] && {{ echo 'already done'; exit 0; }}\n"
                f"[ -s {p['m8']} ] || python {SCRIPT} search --work {work} --shard {k} --threads {args.threads}\n"
                f"python {SCRIPT} extract --work {work} --shard {k} --out {out_dir}\n"
            )
        os.chmod(p["job"], 0o755)
    with open(os.path.join(work, "submit.sh"), "w") as f:
        f.write("#!/bin/bash\n# Submit every shard without a done marker. Usage: bash submit.sh\nn=0\n")
        for k in range(n):
            p = shard_paths(work, k)
            f.write(
                f"[ -s {p['done']} ] || {{ bsub {LSF_ARGS} -n {args.threads} -W {args.walltime} "
                f"-J mmtpl_{args.tag}_{k} -o {p['log']} {p['job']} && n=$((n+1)); }}\n"
            )
        f.write('echo "submitted $n jobs"\n')
    with open(os.path.join(work, "run_info.json"), "w") as f:
        json.dump(
            {
                "queries": os.path.abspath(args.queries),
                "n_queries": len(q),
                "n_shards": n,
                "out": out_dir,
                "threads": args.threads,
                "walltime": args.walltime,
                "max_seqs": args.max_seqs,
                "short_max_len": args.short_max_len,
                "short_search_args": SHORT_SEARCH_ARGS if args.short_max_len else [],
                "lowcomplex_frac": LOWCOMPLEX_FRAC if args.short_max_len else None,
                **ep,
                "fingerprint": fingerprint,
            },
            f,
            indent=1,
        )
    log(
        f"{len(q)} queries -> {n} shards (--max-seqs {args.max_seqs}, short-chain mode for <= {args.short_max_len} nt: "
        f"{int((q.sequence.str.len() <= args.short_max_len).sum()) if args.short_max_len else 'off'}); extract {ep}; "
        f"job scripts in {work}/jobs; submit with: bash {work}/submit.sh"
    )


def cmd_extract(args):
    work = os.path.abspath(args.work)
    cfg = load_cfg(work)
    p = shard_paths(work, args.shard)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    q = read_queries(p["tsv"])
    dates = read_release_dates(cfg["release_dates"])
    db_seqs = read_fasta(cfg["db_fasta"])
    aln = {}
    for parts in read_m8(p["m8"]):
        aln.setdefault(parts[0], []).append(parts)
    cache = TemplateCIFCache(cfg["cif_dir"], os.path.join(work, "cif_cache"))
    with open(cfg["cif_pdbs"]) as f:
        cif_ok = {l.strip() for l in f if l.strip()}
    _, short_max_len = search_params(work)
    ep = extract_params(work)
    period = ep["lowcomplex_period"]
    excl = read_exclusions(work, ep)
    summary = []
    for qid, seq, qdate in zip(q.query_id, q.sequence, q.release_date):
        tq = time.time()
        L = len(seq)
        short = L <= short_max_len
        lc_query = short and low_complexity(seq, period)
        ex = excl.get(qid, set())
        n = Counter()
        cands = []  # extracted hits in E-value order: (X, identity, qcov, local_identity, n_aligned, manifest row)
        for _, tid, ev, qs, qe, ts, te, qaln, taln in [] if lc_query else aln.get(qid, []):
            qs, qe, ts, te = int(qs), int(qe), int(ts), int(te)
            if qe < qs:
                continue  # reverse-strand hit
            pdb_id = tid.split("_", 1)[0]
            rd = dates.get(pdb_id.upper())
            if pdb_id not in cif_ok or rd is None or not rd < qdate:
                continue
            if pdb_id.upper() in ex:
                n["excluded"] += 1
                continue
            qaln, taln, how = alignment_against_sequences(qaln, taln, seq, db_seqs[tid], qs, qe, ts, te)
            n[how] += 1
            if how == "bad":
                continue
            if short and low_complexity(seq[qs - 1 : qe], period):
                n["lowcomplex"] += 1
                continue
            res = extract_hit(cache, tid, L, qs, qe, ts, qaln, taln, db_seqs)
            if res is None:
                continue
            X, st = res
            ident, qcov, local, n_aligned = hit_quality(st, L)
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
            if len(cands) >= ep["extract_hits"]:
                break
        passed = [gate_pass(c[3], c[4], L, ep) for c in cands]
        order = list(range(len(cands)))
        if ep["gate_first"]:
            order = [i for i in order if passed[i]] + [i for i in order if not passed[i]]
        written = order[:MAX_TEMPLATES]
        slot_of = {i: k + 1 for k, i in enumerate(written)}
        rows = [
            {**cands[i][5], "slot": slot_of.get(i, 0), "rank": i + 1, "gate_pass": int(passed[i])}
            for i in written + [i for i in range(len(cands)) if i not in slot_of]
        ]
        write_chain(args.out, qid, seq, [cands[i][:5] for i in written])
        pd.DataFrame(rows, columns=MANIFEST_COLS).to_csv(
            os.path.join(args.out, f"{qid}.hits.tsv"), sep="\t", index=False, lineterminator="\n"
        )
        summary.append(
            (
                qid,
                L,
                len(aln.get(qid, [])),
                len(written),
                sum(r["n_resolved"] > 0 for r in rows[: len(written)]),
                round(time.time() - tq, 2),
                "short" if short else "default",
                int(lc_query),
                n["lowcomplex"],
                n["repaired"],
                n["bad"],
                len(cands),
                sum(passed),
                sum(passed[i] for i in written),
                n["excluded"],
            )
        )
    with open(p["done"] + ".tmp", "w") as f:
        f.write(
            "query_id\tL\tn_raw_hits\tn_slots\tn_nonempty_slots\tseconds\tsearch\tlowcomplex_query\t"
            "n_lowcomplex_hits\tn_repaired_aln\tn_bad_aln\tn_extracted\tn_gate_pass\tn_gate_pass_slots\t"
            "n_excluded\n"
        )
        for r in summary:
            f.write("\t".join(map(str, r)) + "\n")
    os.replace(p["done"] + ".tmp", p["done"])
    log(
        f"shard {args.shard}: {len(q)} chains, {len(cache.data)} template PDBs used, {time.time() - t0:.0f}s; "
        f"low-complexity queries {sum(r[7] for r in summary)}, hits {sum(r[8] for r in summary)}; alignments repaired "
        f"{sum(r[9] for r in summary)}, bad {sum(r[10] for r in summary)}; extracted {sum(r[11] for r in summary)}, "
        f"gate-passing {sum(r[12] for r in summary)} ({sum(r[13] for r in summary)} in slots); excluded "
        f"{sum(r[14] for r in summary)}"
    )


def cmd_check(args):
    work = os.path.abspath(args.work)
    out = os.path.abspath(args.out)
    q = read_queries(os.path.join(work, "queries.tsv"))
    qdate = dict(zip(q.query_id, q.release_date))
    _, short_max_len = search_params(work)
    ep = extract_params(work)
    period = ep["lowcomplex_period"]
    excl = read_exclusions(work, ep)
    xcols = [f"{a}_{k}" for k in range(1, MAX_TEMPLATES + 1) for a in "xyz"]
    want = ["ID", "resname", "resid"] + xcols + [f"{c}_{k}" for c in QUALITY_COLS for k in range(1, MAX_TEMPLATES + 1)]
    problems, rows, empty = [], [], []
    for qid, seq in zip(q.query_id, q.sequence):
        f = os.path.join(out, f"{qid}.templates.csv.gz")
        h = os.path.join(out, f"{qid}.hits.tsv")
        if not (os.path.exists(f) and os.path.exists(h)):
            problems.append((qid, "missing_output"))
            continue
        df = pd.read_csv(f, keep_default_na=True, na_values=[""], dtype={"resname": str})
        hits = pd.read_csv(h, sep="\t", dtype={"template_id": str, "release_date": str})
        L = len(seq)
        bad = []
        if list(df.columns) != want:
            bad.append("columns")
        if (
            len(df) != L
            or list(df.ID) != [f"{qid}_{i}" for i in range(1, L + 1)]
            or "".join(df.resname) != seq
            or list(df.resid) != list(range(1, L + 1))
        ):
            bad.append("rows")
        gp = [int(gate_pass(li, na, L, ep)) for li, na in zip(hits.local_identity, hits.n_aligned)]
        if "rank" not in hits.columns:  # manifest without rank / gate_pass: one row per slot, slot == rank
            hits["rank"], hits["gate_pass"] = hits.slot, gp
        n = min(len(hits), MAX_TEMPLATES)
        if list(hits.slot) != list(range(1, n + 1)) + [0] * (len(hits) - n) or len(hits) > ep["extract_hits"]:
            bad.append("hit_slots")
        if sorted(hits["rank"]) != list(range(1, len(hits) + 1)) or list(hits["rank"].iloc[n:]) != sorted(
            hits["rank"].iloc[n:]
        ):
            bad.append("hit_ranks")
        if list(hits.gate_pass) != gp:
            bad.append("gate_pass_mismatch")
        order = sorted(range(len(hits)), key=lambda i: (ep["gate_first"] and not gp[i], hits["rank"].iloc[i]))
        if list(hits["rank"].iloc[:n]) != [hits["rank"].iloc[i] for i in order[:n]]:
            bad.append("slot_order")
        w = hits.iloc[:n]
        for k in range(1, MAX_TEMPLATES + 1):
            qv = {c: df[f"{c}_{k}"].values.astype(np.float64) for c in QUALITY_COLS}
            filled = ~np.isnan(df[f"x_{k}"].values)
            if k > n:
                if filled.any() or not all(np.isnan(v).all() for v in qv.values()):
                    bad.append(f"empty_slot_{k}")
                continue
            hit = w.iloc[k - 1]
            if any(np.isnan(v).any() or np.ptp(v) > 0 for v in qv.values()):
                bad.append(f"quality_not_constant_{k}")
            else:
                if abs(qv["qcov"][0] - filled.sum() / L) > 1e-3 or filled.sum() != hit.n_resolved:
                    bad.append(f"qcov_mismatch_{k}")
                if not (qv["n_aligned"][0] == filled.sum() == hit.n_aligned):
                    bad.append(f"n_aligned_mismatch_{k}")
                if not (
                    0.0 <= qv["local_identity"][0] <= 1.0
                    and hit.n_paired >= hit.n_aligned
                    and abs(qv["local_identity"][0] - hit.local_identity) < 1e-4
                ):
                    bad.append(f"local_identity_mismatch_{k}")
            if not (
                np.array_equal(filled, ~np.isnan(df[f"y_{k}"].values))
                and np.array_equal(filled, ~np.isnan(df[f"z_{k}"].values))
            ):
                bad.append(f"nan_pattern_{k}")
        tpdb = hits.template_id.str.split("_", n=1).str[0].str.upper()
        if len(hits) and not (hits.release_date < qdate[qid]).all():
            bad.append("template_not_before_query")
        if len(hits) and (tpdb == qid.split("_", 1)[0]).any():
            bad.append("self_pdb_hit")
        if len(hits) and tpdb.isin(excl.get(qid, set())).any():
            bad.append("excluded_template")
        if len(hits) and ((~hits.status.isin(OK_STATUS)) & (hits.n_resolved > 0)).any():
            bad.append("not_ok_slot_has_coords")
        if (hits.status == "cif_parse_error").any():
            bad.append("cif_parse_error")
        if (
            L <= short_max_len
            and len(hits)
            and (
                low_complexity(seq, period)
                or any(low_complexity(seq[a - 1 : b], period) for a, b in zip(hits.qstart, hits.qend))
            )
        ):
            bad.append("lowcomplex_slot")
        if bad:
            problems.append((qid, ",".join(bad)))
        for r in w[w.n_resolved == 0].itertuples():
            empty.append((qid, r.slot, r.template_id, r.status))
        rows.append(
            {
                "query_id": qid,
                "L": L,
                "n_slots": n,
                "n_nonempty": int((w.n_resolved > 0).sum()),
                "n_slots_mismatch": int((w.n_resname_mismatch > 0).sum()),
                "n_resolved_total": int(w.n_resolved.sum()),
                "n_mismatch_total": int(w.n_resname_mismatch.sum()),
                "n_status_not_ok": int((~w.status.isin(OK_STATUS)).sum()),
                "n_hits": len(hits),
                "n_gate_pass_slots": int(sum(gp[i] for i in range(len(hits)) if hits.slot.iloc[i] > 0)),
            }
        )
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(work, "check_chains.tsv"), sep="\t", index=False, lineterminator="\n")
    with open(os.path.join(work, "check_problems.tsv"), "w") as f:
        f.write("query_id\tproblem\n")
        for r in problems:
            f.write("\t".join(r) + "\n")
    empty = pd.DataFrame(empty, columns=["query_id", "slot", "template_id", "status"])
    empty.to_csv(os.path.join(work, "check_empty_slots.tsv"), sep="\t", index=False, lineterminator="\n")
    zero = summ[summ.n_slots == 0][["query_id", "L"]]
    zero.to_csv(os.path.join(work, "check_zero_templates.tsv"), sep="\t", index=False, lineterminator="\n")
    tot_res = summ.n_resolved_total.sum() if len(summ) else 0
    log(
        f"checked {len(q)} chains: {len(problems)} with problems; chains with >=1 slot {int((summ.n_slots > 0).sum())}; "
        f"non-empty slots {int(summ.n_nonempty.sum())}/{int(summ.n_slots.sum())}; resname mismatches "
        f"{int(summ.n_mismatch_total.sum())}/{int(tot_res)} resolved positions in {int(summ.n_slots_mismatch.sum())} slots; "
        f"hits with status not ok/ok_dedup {int(summ.n_status_not_ok.sum())}"
    )
    log(
        f"manifest hits {int(summ.n_hits.sum())}; chains with >=1 gate-passing slot {int((summ.n_gate_pass_slots > 0).sum())}; "
        f"gate-passing slots {int(summ.n_gate_pass_slots.sum())} (extract {ep})"
    )
    log(
        f"chains with ZERO templates: {len(zero)} ({int((zero.L > 20).sum())} longer than 20 nt) -> check_zero_templates.tsv"
    )
    if short_max_len:
        sq = q[q.sequence.str.len() <= short_max_len]
        log(
            f"short-chain mode (<= {short_max_len} nt): {len(sq)} chains, "
            f"{int(sq.sequence.map(lambda s: low_complexity(s, period)).sum())} low-complexity (period {period}; no slots "
            "by design)"
        )
    log(
        f"slots kept but EMPTY despite a hit: {len(empty)} by status {empty.status.value_counts().to_dict()} "
        "-> check_empty_slots.tsv"
    )
    if problems:
        log("first problems:", problems[:10])
        if any("cif_parse_error" in p for _, p in problems):
            info = json.load(open(os.path.join(work, "run_info.json")))
            pos = {qid: i for i, qid in enumerate(q.query_id)}
            redo = sorted({pos[qid] % info["n_shards"] for qid, p in problems if "cif_parse_error" in p})
            log(f"cif_parse_error: delete {work}/done/shard_<K>.tsv for K in {redo}, then bash {work}/submit.sh")
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("make-queries")
    a.add_argument(
        "--metadata", required=True, help="RNA chain metadata CSV (pdb_id, auth_chain_id, sequence, temporal_cutoff)"
    )
    a.add_argument("--pdb-list", default="", help="optional file of PDB ids to keep")
    a.add_argument("--out", required=True)
    a = sp.add_parser("build-db")
    a.add_argument("--work", required=True)
    a.add_argument("--fasta", help="all chains of the unfiltered metadata, >{PDB}_{auth}")
    a.add_argument("--release-dates", help="CSV with 'Entry ID','Release Date'")
    a.add_argument("--metadata", help="unfiltered RNA chain metadata CSV; replaces --fasta/--release-dates")
    a.add_argument("--cif-dir", required=True)
    a = sp.add_parser("search")
    a.add_argument("--work", required=True)
    a.add_argument("--shard", type=int, default=None)
    a.add_argument("--queries", help="TSV: pdb_id, auth_chain_id, sequence, release_date")
    a.add_argument("--n-shards", type=int, default=1)
    a.add_argument("--out", help="output dir for the per-chain CSVs (written into the job scripts)")
    a.add_argument("--threads", type=int, default=4)
    a.add_argument("--walltime", default="4:00")
    a.add_argument("--tag", default="run")
    a.add_argument(
        "--max-seqs",
        type=int,
        default=DEFAULT_MAX_SEQS,
        help="mmseqs --max-seqs (candidates kept BEFORE the date filter); 300 = the original recipe's",
    )
    a.add_argument(
        "--short-max-len",
        type=int,
        default=0,
        help="short-chain mode for queries of <= this many nt (SHORT_SEARCH_ARGS + low-complexity filter); "
        "0 = off (the original recipe's)",
    )
    a.add_argument(
        "--resume",
        action="store_true",
        help="allow a WORK that already has m8/done/tmp files, only for the same queries/--n-shards/--out",
    )
    a.add_argument(
        "--extract-hits",
        type=int,
        default=EXTRACT_DEFAULTS["extract_hits"],
        help="hits extracted per query after the filters (manifest rows); 40 = the source recipe",
    )
    a.add_argument(
        "--gate-first",
        action="store_true",
        help="write gate-passing hits to the 40 slots first (E-value order), then the failing ones",
    )
    a.add_argument("--gate-local-identity", type=float, default=EXTRACT_DEFAULTS["gate_local_identity"])
    a.add_argument("--gate-min-aligned", type=int, default=EXTRACT_DEFAULTS["gate_min_aligned"])
    a.add_argument(
        "--gate-min-aligned-frac",
        type=float,
        default=EXTRACT_DEFAULTS["gate_min_aligned_frac"],
        help="floor = min(--gate-min-aligned, ceil(frac * L)); 0 = flat --gate-min-aligned",
    )
    a.add_argument(
        "--lowcomplex-period",
        type=int,
        choices=(1, 2),
        default=EXTRACT_DEFAULTS["lowcomplex_period"],
        help="short-chain low-complexity filter: 2 = homopolymer or dinucleotide repeat (r2 recipe), "
        "1 = homopolymer only",
    )
    a.add_argument(
        "--exclude-templates",
        default="",
        help="TSV (query_id, exclude_pdb): template PDBs never used for that query (e.g. an eval target's "
        "own ground-truth entries)",
    )
    a = sp.add_parser("extract")
    a.add_argument("--work", required=True)
    a.add_argument("--shard", type=int, required=True)
    a.add_argument("--out", required=True)
    a = sp.add_parser("check")
    a.add_argument("--work", required=True)
    a.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd == "search" and args.shard is None and not (args.queries and args.out):
        ap.error("search without --shard needs --queries and --out")
    {
        "make-queries": cmd_make_queries,
        "build-db": cmd_build_db,
        "search": cmd_search,
        "extract": cmd_extract,
        "check": cmd_check,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
