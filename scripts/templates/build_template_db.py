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

"""Build the MMseqs2 template database that scripts/templates/mmseqs_one.py searches (--db), from public PDB files.

    python scripts/templates/build_template_db.py --work DIR [--workers 4] [--entries 4TNA,1EHZ] [--until STEP]

Steps, each resumable (rerun the same command after an interruption):
  1. seqres   download the wwPDB sequence file (pdb_seqres.txt.gz) and list the entries with nucleic-acid chains
  2. entries  ask RCSB (data.rcsb.org GraphQL) for each such entry's release date and its polymer entities (type and
              author chain ids); one JSON line per entry. The RNA chains are those of entities typed
              "polyribonucleotide" or "polydeoxyribonucleotide/polyribonucleotide hybrid", the rule of the paper's build
  3. cifs     download the mmCIF of every entry with an RNA chain (files.rcsb.org, .cif.gz), checked as gzip
  4. build    write the database FASTA (>{PDB}_{auth chain}, the wwPDB sequence) and the release-date CSV, then run
              `mmseqs_templates.py build-db` (needs mmseqs on PATH)

WORK layout: sources/ (the wwPDB file and entries.jsonl), cif/ ({ID}.cif.gz), db.fasta, release_dates.csv, and what
build-db writes (config.json, db/). Point mmseqs_one.py --db (NUCLEO_MMSEQS_TEMPLATE_DB) at WORK. The database holds
every RNA chain in the PDB on the day it is built; mmseqs_one.py --cutoff keeps only templates released before a
date, so one build serves any past date. Entries remediated or obsoleted since an earlier build differ from it: the
paper's evaluation used a build of 2026-09-30 (29,381 chains in 10,717 entries).

Downloads go to a temporary name and are renamed when complete. Requests are spaced by --delay seconds per worker and
retried with backoff on network errors, 429 and 5xx. --entries limits the build to a few entries (a test).
"""

import argparse
import datetime
import gzip
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

SEQRES_URL = "https://files.wwpdb.org/pub/pdb/derived_data/pdb_seqres.txt.gz"
GRAPHQL_URL = "https://data.rcsb.org/graphql"
CIF_URL = "https://files.rcsb.org/download/{}.cif.gz"
RNA_TYPES = ("polyribonucleotide", "polydeoxyribonucleotide/polyribonucleotide hybrid")
BATCH = 200
STEPS = ("seqres", "entries", "cifs", "build")
QUERY = (
    "query($ids: [String!]!) { entries(entry_ids: $ids) { rcsb_id rcsb_accession_info { initial_release_date } "
    "polymer_entities { entity_poly { type } rcsb_polymer_entity_container_identifiers { auth_asym_ids } } } }"
)
USER_AGENT = "nucleo-build-template-db"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fetch(url, data=None, tries=6, delay=0.2):
    """The response body of `url` (POST when `data` is given), retried with backoff on transient errors."""
    headers = {"User-Agent": USER_AGENT}
    if data is not None:
        headers["Content-Type"] = "application/json"
    for attempt in range(tries):
        time.sleep(delay)
        try:
            req = urllib.request.Request(url, data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500 or attempt == tries - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == tries - 1:
                raise
        time.sleep(min(60, 2**attempt))


def download(url, path, delay=0.2):
    """Download `url` to `path` through a temporary name; a .gz file must decompress fully first. A failed download
    writes nothing."""
    data = fetch(url, delay=delay)
    if path.endswith(".gz"):
        gzip.decompress(data)
    tmp = f"{path}.part"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def read_seqres(path):
    """{PDB id (upper case): {auth chain: sequence}} for the mol:na chains of pdb_seqres.txt.gz."""
    out, head = {}, None
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith(">"):
                f0 = line[1:].split()
                head = f0[0] if len(f0) > 1 and f0[1] == "mol:na" else None
            elif head:
                pdb, chain = head.split("_", 1)
                out.setdefault(pdb.upper(), {})[chain] = line.strip()
    return out


def polymers(entry):
    """(release date YYYY-MM-DD or None, [(entity type, author chain ids)]) of one RCSB GraphQL entry."""
    date = ((entry.get("rcsb_accession_info") or {}).get("initial_release_date") or "")[:10] or None
    out = []
    for ent in entry.get("polymer_entities") or []:
        kind = (ent.get("entity_poly") or {}).get("type") or ""
        ids = (ent.get("rcsb_polymer_entity_container_identifiers") or {}).get("auth_asym_ids") or []
        out.append((kind, sorted(ids)))
    return date, out


def rna_chains(polys):
    """The sorted author chain ids of the RNA entities (RNA_TYPES) among `polys`."""
    return sorted({c for kind, ids in polys if kind in RNA_TYPES for c in ids})


def step_entries(work, pdbs, delay):
    """Append each missing entry of `pdbs` to sources/entries.jsonl; return {id: (date, polymers)} for all of them."""
    path = os.path.join(work, "sources", "entries.jsonl")
    done = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                done[r["id"]] = (r["release_date"], [tuple(x) for x in r["polymers"]])
    todo = [p for p in pdbs if p not in done]
    log(f"entries: {len(done)} known, {len(todo)} to ask RCSB")
    with open(path, "a") as out:
        for i in range(0, len(todo), BATCH):
            ids = todo[i : i + BATCH]
            body = json.dumps({"query": QUERY, "variables": {"ids": ids}}).encode()
            reply = json.loads(fetch(GRAPHQL_URL, data=body, delay=delay))
            if reply.get("errors") and not (reply.get("data") or {}).get("entries"):
                raise SystemExit(f"RCSB GraphQL error: {reply['errors'][:2]}")
            got = {e["rcsb_id"].upper(): e for e in (reply["data"]["entries"] or []) if e}
            for p in ids:
                # An id RCSB does not return (obsoleted after the seqres file was written) is kept with no chains.
                date, polys = polymers(got[p]) if p in got else (None, [])
                out.write(json.dumps({"id": p, "release_date": date, "polymers": polys}) + "\n")
                done[p] = (date, polys)
            out.flush()
            log(f"entries: {min(i + BATCH, len(todo))} / {len(todo)}")
    return {p: done[p] for p in pdbs}


def step_cifs(work, pdbs, workers, delay):
    cif_dir = os.path.join(work, "cif")
    os.makedirs(cif_dir, exist_ok=True)
    todo = [p for p in pdbs if not os.path.exists(os.path.join(cif_dir, f"{p}.cif.gz"))]
    log(f"cifs: {len(pdbs) - len(todo)} present, {len(todo)} to download")
    failed = []

    def one(p):
        try:
            download(CIF_URL.format(p), os.path.join(cif_dir, f"{p}.cif.gz"), delay=delay)
        except Exception as exc:
            failed.append((p, f"{type(exc).__name__}: {exc}"))

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for k, _ in enumerate(ex.map(one, todo), 1):
            if k % 500 == 0:
                log(f"cifs: {k} / {len(todo)}")
    for p, why in failed:
        log(f"cif download failed {p}: {why}")
    return failed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, help="database directory (created; reuse it to resume)")
    ap.add_argument("--workers", type=int, default=4, help="parallel CIF downloads (default 4)")
    ap.add_argument("--delay", type=float, default=0.2, help="seconds between requests per worker (default 0.2)")
    ap.add_argument("--entries", default="", help="comma-separated PDB ids: build from these entries only (a test)")
    ap.add_argument("--until", choices=STEPS, default="build", help="stop after this step")
    a = ap.parse_args()
    if not 1 <= a.workers <= 8:
        raise SystemExit("--workers must be 1..8")

    work = os.path.abspath(a.work)
    os.makedirs(os.path.join(work, "sources"), exist_ok=True)
    info_path = os.path.join(work, "build_info.json")
    info = json.load(open(info_path)) if os.path.exists(info_path) else {}

    seqres_path = os.path.join(work, "sources", "pdb_seqres.txt.gz")
    if not os.path.exists(seqres_path):
        log("seqres: downloading", SEQRES_URL)
        download(SEQRES_URL, seqres_path, delay=a.delay)
        info["seqres_downloaded"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        info["seqres_url"] = SEQRES_URL
    seqres = read_seqres(seqres_path)
    if a.entries:
        want = {p.strip().upper() for p in a.entries.split(",") if p.strip()}
        missing = sorted(want - set(seqres))
        if missing:
            raise SystemExit(f"--entries without nucleic-acid chains in pdb_seqres: {missing}")
        seqres = {p: seqres[p] for p in sorted(want)}
        info["entries"] = sorted(want)
    log(f"seqres: {len(seqres)} entries, {sum(map(len, seqres.values()))} nucleic-acid chains")
    with open(info_path, "w") as f:
        json.dump(info, f, indent=1)
    if a.until == "seqres":
        return

    meta = step_entries(work, sorted(seqres), a.delay)
    # A chain goes in when RCSB types its entity as RNA and pdb_seqres has its sequence under the same author id.
    chains = {}
    for p, (date, polys) in meta.items():
        if date is None:
            continue
        kept = {c: seqres[p][c] for c in rna_chains(polys) if c in seqres[p]}
        if kept:
            chains[p] = (date, kept)
    log(f"entries: {len(chains)} with RNA chains and a release date, {sum(len(c) for _, c in chains.values())} chains")
    if a.until == "entries":
        return

    failed = step_cifs(work, sorted(chains), a.workers, a.delay)
    if failed:
        raise SystemExit(f"{len(failed)} CIF downloads failed; rerun the same command to retry them")
    if a.until == "cifs":
        return

    fasta = os.path.join(work, "db.fasta")
    dates = os.path.join(work, "release_dates.csv")
    with open(fasta, "w") as f:
        for p in sorted(chains):
            for c, s in sorted(chains[p][1].items()):
                f.write(f">{p}_{c}\n{s}\n")
    with open(dates, "w") as f:
        f.write("Entry ID,Release Date\n")
        f.writelines(f"{p},{chains[p][0]}\n" for p in sorted(chains))
    driver = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mmseqs_templates.py")
    cmd = [sys.executable, driver, "build-db", "--work", work, "--fasta", fasta, "--release-dates", dates]
    subprocess.run(cmd + ["--cif-dir", os.path.join(work, "cif")], check=True)
    info["built"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    info["n_entries"], info["n_chains"] = len(chains), sum(len(c) for _, c in chains.values())
    with open(info_path, "w") as f:
        json.dump(info, f, indent=1)
    log(f"done: {info['n_chains']} chains in {info['n_entries']} entries; use --db {work}")


if __name__ == "__main__":
    main()
