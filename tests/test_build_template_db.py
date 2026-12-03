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

"""Tests of scripts/templates/build_template_db.py with the network replaced by local stand-ins.

Covers the wwPDB sequence-file parse (nucleic-acid chains only), the RNA-chain rule (RCSB polyribonucleotide entities,
author chain ids), the resumable entries and CIF steps (a rerun asks for nothing it has), a failed download leaving no
file, and the database inputs written before build-db. The end-to-end build against RCSB and the search on it are run
by hand: build_template_db.py --entries 9OBM,9G4Q,9RVP, then tests/test_mmseqs_one.py --db WORK.
"""

import gzip
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "templates"))
import build_template_db as btd  # noqa: E402

SEQRES = (
    ">101m_A mol:protein length:5  MYOGLOBIN\nMVLSE\n"
    ">1abc_A mol:na length:8  RNA\nGGCGAAGC\n"
    ">1abc_B mol:na length:6  DNA\nACGTAC\n"
    ">1abc_C mol:protein length:4  P\nMKLV\n"
    ">2xyz_r mol:na length:5  RNA\nGAAAC\n"
    ">3dna_A mol:na length:4  DNA\nACGT\n"
)
ENTRIES = {
    "1ABC": {
        "rcsb_id": "1ABC",
        "rcsb_accession_info": {"initial_release_date": "2001-02-03T00:00:00Z"},
        "polymer_entities": [
            {"entity_poly": {"type": "polyribonucleotide"},
             "rcsb_polymer_entity_container_identifiers": {"auth_asym_ids": ["A"]}},
            {"entity_poly": {"type": "polydeoxyribonucleotide"},
             "rcsb_polymer_entity_container_identifiers": {"auth_asym_ids": ["B"]}},
            {"entity_poly": {"type": "polypeptide(L)"},
             "rcsb_polymer_entity_container_identifiers": {"auth_asym_ids": ["C"]}},
        ],
    },
    "2XYZ": {
        "rcsb_id": "2XYZ",
        "rcsb_accession_info": {"initial_release_date": "2020-01-01T00:00:00Z"},
        "polymer_entities": [
            {"entity_poly": {"type": "polyribonucleotide"},
             "rcsb_polymer_entity_container_identifiers": {"auth_asym_ids": ["r"]}},
        ],
    },
    "3DNA": {
        "rcsb_id": "3DNA",
        "rcsb_accession_info": {"initial_release_date": "1999-09-09T00:00:00Z"},
        "polymer_entities": [
            {"entity_poly": {"type": "polydeoxyribonucleotide"},
             "rcsb_polymer_entity_container_identifiers": {"auth_asym_ids": ["A"]}},
        ],
    },
}


class FakeNet:
    """Stands in for btd.fetch: serves the sequence file, GraphQL batches and CIFs, and records every request."""

    def __init__(self, fail_cif=()):
        self.calls = []
        self.fail_cif = set(fail_cif)

    def __call__(self, url, data=None, tries=6, delay=0.2):
        self.calls.append(url)
        if url == btd.SEQRES_URL:
            return gzip.compress(SEQRES.encode())
        if url == btd.GRAPHQL_URL:
            ids = json.loads(data)["variables"]["ids"]
            return json.dumps({"data": {"entries": [ENTRIES[i] for i in ids if i in ENTRIES]}}).encode()
        pdb = url.rsplit("/", 1)[1].split(".")[0]
        if pdb in self.fail_cif:
            raise OSError("connection reset")
        return gzip.compress(f"data_{pdb}\n".encode())


def run(monkeypatch, work, net, *args):
    monkeypatch.setattr(btd, "fetch", net)
    monkeypatch.setattr(sys, "argv", ["build_template_db.py", "--work", str(work), "--delay", "0", *args])
    btd.main()


def test_read_seqres(tmp_path):
    p = tmp_path / "s.gz"
    p.write_bytes(gzip.compress(SEQRES.encode()))
    got = btd.read_seqres(p)
    assert got == {"1ABC": {"A": "GGCGAAGC", "B": "ACGTAC"}, "2XYZ": {"r": "GAAAC"}, "3DNA": {"A": "ACGT"}}


def test_rna_chains():
    date, polys = btd.polymers(ENTRIES["1ABC"])
    assert date == "2001-02-03" and btd.rna_chains(polys) == ["A"]
    date, polys = btd.polymers(ENTRIES["3DNA"])
    assert date == "1999-09-09" and btd.rna_chains(polys) == []
    assert btd.polymers({"rcsb_id": "X"}) == (None, [])
    hybrid = [("polydeoxyribonucleotide/polyribonucleotide hybrid", ["H"]), ("polyribonucleotide", ["A", "B"])]
    assert btd.rna_chains(hybrid) == ["A", "B", "H"]


def test_build_inputs_and_resume(tmp_path, monkeypatch):
    work = tmp_path / "db"
    net = FakeNet()
    run(monkeypatch, work, net, "--until", "cifs")
    assert sorted(p.name for p in (work / "cif").iterdir()) == ["1ABC.cif.gz", "2XYZ.cif.gz"]  # no CIF for DNA only
    lines = [json.loads(x) for x in (work / "sources" / "entries.jsonl").read_text().splitlines()]
    assert {r["id"]: btd.rna_chains(r["polymers"]) for r in lines} == {"1ABC": ["A"], "2XYZ": ["r"], "3DNA": []}
    # A rerun downloads nothing and asks RCSB nothing.
    net2 = FakeNet()
    run(monkeypatch, work, net2, "--until", "cifs")
    assert net2.calls == []


def test_failed_cif_leaves_no_file(tmp_path, monkeypatch):
    work = tmp_path / "db"
    with pytest.raises(SystemExit, match="1 CIF downloads failed"):
        run(monkeypatch, work, FakeNet(fail_cif={"2XYZ"}), "--until", "cifs")
    assert not list((work / "cif").glob("2XYZ*"))
    run(monkeypatch, work, FakeNet(), "--until", "cifs")
    assert (work / "cif" / "2XYZ.cif.gz").exists()


def test_corrupt_cif_is_not_kept(tmp_path, monkeypatch):
    net = FakeNet()
    real = net.__call__

    def truncated(url, data=None, tries=6, delay=0.2):
        out = real(url, data, tries, delay)
        return out[:-4] if url.endswith("2XYZ.cif.gz") else out

    with pytest.raises(SystemExit, match="1 CIF downloads failed"):
        run(monkeypatch, tmp_path / "db", truncated, "--until", "cifs")
    assert not list((tmp_path / "db" / "cif").glob("2XYZ*"))


def test_build_db_inputs(tmp_path, monkeypatch):
    work = tmp_path / "db"
    calls = []
    monkeypatch.setattr(btd.subprocess, "run", lambda cmd, check: calls.append(cmd))
    run(monkeypatch, work, FakeNet(), "--entries", "1abc,3dna")
    assert (work / "db.fasta").read_text() == ">1ABC_A\nGGCGAAGC\n"
    assert (work / "release_dates.csv").read_text() == "Entry ID,Release Date\n1ABC,2001-02-03\n"
    cmd = calls[0]
    assert cmd[2] == "build-db" and cmd[cmd.index("--cif-dir") + 1] == str(work / "cif")
    info = json.loads((work / "build_info.json").read_text())
    assert info["n_chains"] == 1 and info["entries"] == ["1ABC", "3DNA"]


def test_entries_must_have_na_chains(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="101M"):
        run(monkeypatch, tmp_path / "db", FakeNet(), "--entries", "101m")
