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

"""MMseqs template driver (scripts/templates/mmseqs_templates.py): scheme guard, per-slot quality columns
(local_identity_k / n_aligned_k), CIF parse retry, search WORK-reuse refusal and the check report. Synthetic inputs only.
Run: python tests/test_mmseqs_templates.py
"""

import argparse
import importlib.util
import json
import os
import tempfile

import numpy as np
import pandas as pd

_DRIVER = os.path.join(os.path.dirname(__file__), "..", "scripts", "templates", "mmseqs_templates.py")
_spec = importlib.util.spec_from_file_location("mmseqs_templates", _DRIVER)
mt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mt)


def _rows(spec):
    """spec: list of (asym, seq_id, mon_id) -> the three arrays the cache stores per strand."""
    a, s, m = zip(*spec)
    return np.array(a), np.array(s, dtype=np.int64), np.array(m)


def test_map_strand():
    plain = _rows([("A", 1, "G"), ("A", 2, "C"), ("A", 3, "A"), ("A", 4, "U")])
    assert mt.map_strand(*plain, "GCAU") == ([("A", 1), ("A", 2), ("A", 3), ("A", 4)], "ok")
    # microheterogeneity: seq_id 3 listed twice (A / G); the FASTA may carry either letter
    het = _rows([("B", 1, "G"), ("B", 2, "C"), ("B", 3, "A"), ("B", 3, "G"), ("B", 4, "U")])
    for tseq in ("GCAU", "GCGU"):
        assert mt.map_strand(*het, tseq) == ([("B", 1), ("B", 2), ("B", 3), ("B", 4)], "ok_dedup")
    assert mt.map_strand(*het, "GCCU") == (None, "scheme_mismatch")
    # 6I9R_A-like: scheme has one more residue than the FASTA
    assert mt.map_strand(*plain, "CAU") == (None, "scheme_mismatch")
    # same length, wrong letter
    assert mt.map_strand(*plain, "GCCU") == (None, "scheme_mismatch")
    # X / N in the FASTA agrees with anything; T == U; DNA residue names map to their parent letter
    assert mt.map_strand(*plain, "GCNT")[1] == "ok"
    dna = _rows([("C", 1, "DG"), ("C", 2, "DT")])
    assert mt.map_strand(*dna, "GT")[1] == "ok"


def _fake_cache():
    cache = mt.TemplateCIFCache(cif_dir=None)
    strands = {
        "A": _rows([("B", 1, "G"), ("B", 2, "C"), ("B", 3, "A"), ("B", 3, "G"), ("B", 4, "U")]),
        "Z": _rows([("C", 1, "G"), ("C", 2, "C"), ("C", 3, "A"), ("C", 4, "U"), ("C", 5, "U")]),
    }
    coords = {(ch, i): ("X", np.array([float(i), 0.0, 10.0 if ch == "C" else 0.0])) for ch in "BC" for i in range(1, 6)}
    cache.data["1XYZ"] = {"status": "ok", "strands": strands, "coords": coords, "version": mt.CACHE_VERSION}
    return cache


def test_extract_hit_guard():
    cache = _fake_cache()
    db = {"1XYZ_A": "GCAU", "1XYZ_Z": "GCAU"}
    X, st = mt.extract_hit(cache, "1XYZ_A", 4, 1, 4, 1, "GCAU", "GCAU", db)
    assert st["status"] == "ok_dedup" and st["tlen_scheme"] == 5 and st["n_resolved"] == 4
    assert X[:, 0].tolist() == [1.0, 2.0, 3.0, 4.0]  # position 4 -> seq_id 4, not the 4th scheme row
    X, st = mt.extract_hit(cache, "1XYZ_Z", 4, 1, 4, 1, "GCAU", "GCAU", db)
    assert st["status"] == "scheme_mismatch" and st["tlen"] == 4 and st["tlen_scheme"] == 5
    assert st["n_resolved"] == 0 and st["n_ident"] == 4 and np.isnan(X).all()


def test_fragment_quality_columns():
    """A 5-residue hit on a 10-nt query (AAGCAAGAAA, positions 3-7 vs template GCAUG): one mismatch, one aligned
    template residue without a C1'."""
    cache = mt.TemplateCIFCache(cif_dir=None)
    strand = _rows([("A", i, m) for i, m in enumerate("GCAUG", start=1)])
    coords = {("A", i): ("GCAUG"[i - 1], np.array([float(i), 0.0, 0.0])) for i in (1, 2, 4, 5)}  # residue 3 unresolved
    cache.data["2FRG"] = {"status": "ok", "strands": {"A": strand}, "coords": coords, "version": mt.CACHE_VERSION}
    X, st = mt.extract_hit(cache, "2FRG_A", 10, 3, 7, 1, "GCAAG", "GCAUG", {"2FRG_A": "GCAUG"})
    assert st["status"] == "ok" and st["n_paired"] == 5 and st["n_ident"] == 4 and st["n_resolved"] == 4
    assert st["n_resname_mismatch"] == 0
    assert np.flatnonzero(~np.isnan(X[:, 0])).tolist() == [2, 3, 5, 6]
    ident, qcov, local, n_aligned = mt.hit_quality(st, 10)
    assert (ident, qcov, local, n_aligned) == (0.4, 0.4, 0.8, 4)
    with tempfile.TemporaryDirectory() as d:
        mt.write_chain(d, "1QRY_A", "AAGCAAGAAA", [(X, ident, qcov, local, n_aligned)])
        df = pd.read_csv(os.path.join(d, "1QRY_A.templates.csv.gz"))
        assert list(df.columns[-80:]) == [f"{c}_{k}" for c in ("local_identity", "n_aligned") for k in range(1, 41)]
        assert (df.local_identity_1 == 0.8).all() and (df.n_aligned_1 == 4).all() and (df.identity_1 == 0.4).all()
        assert df.n_aligned_1.dtype.kind == "i" and df.local_identity_2.isna().all() and df.n_aligned_2.isna().all()
        assert int(df.x_1.notna().sum()) == 4


def test_parse_error_retried_and_not_cached():
    sleep = mt.time.sleep
    mt.time.sleep = lambda s: None
    try:
        with tempfile.TemporaryDirectory() as d:
            cache = mt.TemplateCIFCache(cif_dir=d, disk_dir=os.path.join(d, "cache"))
            assert cache.get("9ZZZ")["status"] == "cif_parse_error"  # no CIF at all
            assert not os.listdir(os.path.join(d, "cache"))
            calls = []

            def flaky(pdb_id):
                calls.append(pdb_id)
                if len(calls) == 1:
                    raise OSError("Stale file handle")
                return {"status": "ok", "strands": {}, "coords": {}, "version": mt.CACHE_VERSION}

            cache2 = mt.TemplateCIFCache(cif_dir=d, disk_dir=os.path.join(d, "cache"))
            cache2._parse_once = flaky
            assert cache2.get("1ABC")["status"] == "ok" and len(calls) == 2
            assert os.listdir(os.path.join(d, "cache")) == ["1ABC.pkl"]
            # an unreadable cached pickle (e.g. ESTALE / truncated) is a cache miss, not a crash
            open(os.path.join(d, "cache", "2DEF.pkl"), "wb").write(b"\x80\x04trunc")
            cache3 = mt.TemplateCIFCache(cif_dir=d, disk_dir=os.path.join(d, "cache"))
            cache3._parse_once = lambda pdb_id: {
                "status": "ok",
                "strands": {},
                "coords": {},
                "version": mt.CACHE_VERSION,
            }
            assert cache3.get("2DEF")["status"] == "ok"
    finally:
        mt.time.sleep = sleep


def _search_args(work, queries, out, n_shards=1, resume=False):
    d = mt.EXTRACT_DEFAULTS
    return argparse.Namespace(
        work=work,
        shard=None,
        queries=queries,
        n_shards=n_shards,
        out=out,
        threads=1,
        walltime="0:10",
        tag="t",
        resume=resume,
        max_seqs=300,
        short_max_len=0,
        extract_hits=d["extract_hits"],
        gate_first=d["gate_first"],
        gate_local_identity=d["gate_local_identity"],
        gate_min_aligned=d["gate_min_aligned"],
        gate_min_aligned_frac=d["gate_min_aligned_frac"],
        lowcomplex_period=d["lowcomplex_period"],
        exclude_templates="",
    )


def _expect_exit(fn, *a):
    try:
        fn(*a)
    except SystemExit as e:
        return e
    raise AssertionError("expected SystemExit")


def test_search_refuses_reused_work():
    with tempfile.TemporaryDirectory() as d:
        work, out = os.path.join(d, "W"), os.path.join(d, "out")
        os.makedirs(work)
        json.dump({"db": "unused"}, open(os.path.join(work, "config.json"), "w"))
        q1, q2 = os.path.join(d, "q1.tsv"), os.path.join(d, "q2.tsv")
        rows = [
            "pdb_id\tauth_chain_id\tsequence\trelease_date",
            "1ABC\tA\tGGGAAACCC\t2020-01-01",
            "2DEF\tB\tGCGCAAGCGC\t2021-01-01",
        ]
        open(q1, "w").write("\n".join(rows) + "\n")
        open(q2, "w").write("\n".join(rows + ["3GHI\tC\tACGUACGU\t2022-01-01"]) + "\n")
        mt.cmd_search(_search_args(work, q1, out))
        mt.cmd_search(_search_args(work, q1, out))  # nothing started yet: re-planning is fine
        open(os.path.join(work, "m8", "shard_0000.m8"), "w").write("stale\n")
        _expect_exit(mt.cmd_search, _search_args(work, q1, out))
        _expect_exit(mt.cmd_search, _search_args(work, q2, out, resume=True))
        _expect_exit(mt.cmd_search, _search_args(work, q1, out, n_shards=2, resume=True))
        _expect_exit(mt.cmd_search, _search_args(work, q1, out + "2", resume=True))
        mt.cmd_search(_search_args(work, q1, out, resume=True))
        assert open(os.path.join(work, "m8", "shard_0000.m8")).read() == "stale\n"


def _write_hits(out, qid, hits):
    pd.DataFrame(hits, columns=mt.HIT_COLS).to_csv(
        os.path.join(out, f"{qid}.hits.tsv"), sep="\t", index=False, lineterminator="\n"
    )


def _hit(slot, tid, n_resolved, status, qcov):
    return {
        "slot": slot,
        "template_id": tid,
        "release_date": "2000-01-01",
        "evalue": 1e-10,
        "qstart": 1,
        "qend": 4,
        "tstart": 1,
        "tend": 4,
        "aln_len": 4,
        "n_paired": 4,
        "identity": 1.0,
        "local_identity": 1.0,
        "qcov": qcov,
        "n_aligned": n_resolved,
        "n_resolved": n_resolved,
        "n_resname_mismatch": 0,
        "tlen": 4,
        "tlen_scheme": 4,
        "status": status,
    }


def test_check_reports_empty_zero_and_parse_errors():
    with tempfile.TemporaryDirectory() as d:
        work, out = os.path.join(d, "W"), os.path.join(d, "out")
        os.makedirs(work)
        os.makedirs(out)
        q = pd.DataFrame(
            {
                "pdb_id": ["1AAA", "2BBB", "3CCC"],
                "auth_chain_id": ["A", "A", "A"],
                "sequence": ["GCAU"] * 3,
                "release_date": ["2020-01-01"] * 3,
            }
        )
        q.to_csv(os.path.join(work, "queries.tsv"), sep="\t", index=False, lineterminator="\n")
        json.dump({"n_shards": 2}, open(os.path.join(work, "run_info.json"), "w"))
        full, nan = np.ones((4, 3)), np.full((4, 3), np.nan)
        mt.write_chain(out, "1AAA_A", "GCAU", [(full, 1.0, 1.0, 1.0, 4), (nan, 1.0, 0.0, 1.0, 0)])
        _write_hits(out, "1AAA_A", [_hit(1, "9AAA_A", 4, "ok", 1.0), _hit(2, "9BBB_A", 0, "ok", 0.0)])
        mt.write_chain(out, "2BBB_A", "GCAU", [])
        _write_hits(out, "2BBB_A", [])
        mt.write_chain(out, "3CCC_A", "GCAU", [(nan, 1.0, 0.0, 1.0, 0)])
        _write_hits(out, "3CCC_A", [_hit(1, "9CCC_A", 0, "scheme_mismatch", 0.0)])
        mt.cmd_check(argparse.Namespace(work=work, out=out))  # passes: empty slots and zero templates are reported
        empty = pd.read_csv(os.path.join(work, "check_empty_slots.tsv"), sep="\t")
        assert sorted(zip(empty.query_id, empty.status)) == [("1AAA_A", "ok"), ("3CCC_A", "scheme_mismatch")]
        zero = pd.read_csv(os.path.join(work, "check_zero_templates.tsv"), sep="\t")
        assert zero.query_id.tolist() == ["2BBB_A"]
        _write_hits(out, "3CCC_A", [_hit(1, "9CCC_A", 0, "cif_parse_error", 0.0)])
        e = _expect_exit(mt.cmd_check, argparse.Namespace(work=work, out=out))
        assert e.code == 1
        prob = pd.read_csv(os.path.join(work, "check_problems.tsv"), sep="\t")
        assert prob.values.tolist() == [["3CCC_A", "cif_parse_error"]]
        _write_hits(out, "3CCC_A", [_hit(1, "9CCC_A", 0, "scheme_mismatch", 0.0)])
        mt.write_chain(out, "1AAA_A", "GCAU", [(full, 1.0, 1.0, 0.5, 3), (nan, 1.0, 0.0, 1.0, 0)])
        assert _expect_exit(mt.cmd_check, argparse.Namespace(work=work, out=out)).code == 1
        prob = pd.read_csv(os.path.join(work, "check_problems.tsv"), sep="\t")
        assert prob.values.tolist() == [["1AAA_A", "n_aligned_mismatch_1,local_identity_mismatch_1"]]


def test_low_complexity():
    """repeat_fraction = best period-1/2 repeat share; low-complexity at >= 0.8 (short-chain mode only)."""
    rf = mt.repeat_fraction
    for s in ("U" * 20, "A" * 7, "GCGCGCGCGC", "UAUAUAUAUAUAUAUAUA", "GUGUGUGUGUGUGUGUGUGUGUG", "uuuuTTTT"):
        assert rf(s) == 1.0 and mt.low_complexity(s), s
    assert rf("AAAAAAAAAAAG") == 11 / 12 and mt.low_complexity("AAAAAAAAAAAG")
    # exactly at the threshold: 8 of 10 (4V4Y_A1-like poly-U flanks around a short core)
    assert rf("AUAUAUAUGC") == 0.8 and mt.low_complexity("AUAUAUAUGC")
    assert rf("AAAAAUGUAAAAAA") == 11 / 14 and not mt.low_complexity("AAAAAUGUAAAAAA")
    # natural hairpins / duplexes are not low-complexity
    for s in ("GGACUCGAUCGGAUCCGAUAGCUAGCAUCG", "GGCGCUUCGGCGCC", "GCAUCGGAUUUUUUUUUUUUUUUUUUCGAC", "CGCGAAUUCGCG"):
        assert not mt.low_complexity(s), (s, rf(s))
    # X is its own letter class; empty sequence is not low-complexity
    assert rf("XXXXXXXXXX") == 1.0 and rf("") == 0.0 and not mt.low_complexity("")


def test_search_params_fingerprint_and_short_mode_shards():
    """--max-seqs / --short-max-len land in run_info.json; the default fingerprint is unchanged (a WORK planned without
    these options resumes); a shard run makes one mmseqs call per mode with the right queries and options and concatenates the outputs."""
    calls = []

    def fake_run(cmd, check, stdout=None, **kw):
        calls.append(cmd)
        fasta, out = cmd[2], cmd[4]
        qids = [l[1:].strip() for l in open(fasta) if l.startswith(">")]
        open(out, "w").write("".join(f"{qid}\tT_A\t1.0E-05\t1\t2\t1\t2\tAC\tAC\n" for qid in qids))

    with tempfile.TemporaryDirectory() as d:
        work, out = os.path.join(d, "W"), os.path.join(d, "out")
        os.makedirs(work)
        json.dump({"db": "/x/seqdb"}, open(os.path.join(work, "config.json"), "w"))
        q = os.path.join(d, "q.tsv")
        open(q, "w").write(
            "pdb_id\tauth_chain_id\tsequence\trelease_date\n1ABC\tA\t" + "GCAU" * 20 + "\t2020-01-01\n"
            "2DEF\tB\tGGGAAACCC\t2021-01-01\n3GHI\tC\t" + "A" * 50 + "\t2022-01-01\n"
        )
        mt.cmd_search(_search_args(work, q, out))
        info = json.load(open(os.path.join(work, "run_info.json")))
        qtext = mt.read_queries(q).to_csv(
            sep="\t", index=False, lineterminator="\n", columns=["pdb_id", "auth_chain_id", "sequence", "release_date"]
        )
        assert info["fingerprint"] == mt.hashlib.sha256(f"{qtext}\n1\n{os.path.abspath(out)}".encode()).hexdigest()
        assert (info["max_seqs"], info["short_max_len"], info["short_search_args"]) == (300, 0, [])
        assert mt.search_params(work) == (300, 0)
        run = mt.subprocess.run
        mt.subprocess.run = fake_run
        try:
            mt.run_shard_search(work, mt.load_cfg(work), 0, 2)
            assert len(calls) == 1 and calls[0][2].endswith("shard_0000.fasta") and "-k" not in calls[0]
            assert calls[0][calls[0].index("--max-seqs") + 1] == "300"
            # short-chain mode in a fresh WORK
            work2 = os.path.join(d, "W2")
            os.makedirs(work2)
            json.dump({"db": "/x/seqdb"}, open(os.path.join(work2, "config.json"), "w"))
            a = _search_args(work2, q, out)
            a.max_seqs, a.short_max_len = 3000, 50
            mt.cmd_search(a)
            info2 = json.load(open(os.path.join(work2, "run_info.json")))
            assert info2["fingerprint"] != info["fingerprint"] and mt.search_params(work2) == (3000, 50)
            assert info2["short_search_args"] == ["-k", "9", "--mask", "0", "-e", "10"]
            calls.clear()
            mt.run_shard_search(work2, mt.load_cfg(work2), 0, 2)
            modes = {c[2].rsplit(".", 2)[-2]: c for c in calls}
            assert sorted(modes) == ["default", "short"]
            assert [l[1:].strip() for l in open(modes["default"][2]) if l.startswith(">")] == ["1ABC_A"]
            assert [l[1:].strip() for l in open(modes["short"][2]) if l.startswith(">")] == ["2DEF_B", "3GHI_C"]
            assert modes["short"][-6:] == ["-k", "9", "--mask", "0", "-e", "10"] and "-k" not in modes["default"]
            assert all(c[c.index("--max-seqs") + 1] == "3000" for c in calls)
            m8 = mt.read_m8(mt.shard_paths(work2, 0)["m8"])
            assert sorted(r[0] for r in m8) == ["1ABC_A", "2DEF_B", "3GHI_C"]
            assert not [f for f in os.listdir(os.path.join(work2, "m8")) if f.endswith(".tmp")]
            # --resume refuses a change of the search options
            b = _search_args(work2, q, out, resume=True)
            b.max_seqs, b.short_max_len = 300, 50
            _expect_exit(mt.cmd_search, b)
        finally:
            mt.subprocess.run = run


def _short_mode_work(d):
    """A synthetic WORK in short-chain mode (<= 50 nt) with one extracted-ready shard."""
    work = os.path.join(d, "W")
    for sub in ("db", "shards", "m8", "done"):
        os.makedirs(os.path.join(work, sub))
    q1 = "GGACUCGAUCGGAUCCGAUAGCUAGCAUCG"  # 30 nt, ordinary
    q2 = "GCAUCGGA" + "U" * 18 + "CGAC"  # 30 nt, not low-complexity itself, poly-U core
    q3 = "U" * 20  # low-complexity query
    q4 = "A" * 60  # low-complexity but > 50 nt: default mode, not filtered
    t1 = q1 + "A"
    db = {"2TPL_A": t1, "3TPL_A": t1, "4TPL_A": t1, "5TPL_A": t1, "6TPL_A": "U" * 25, "7TPL_A": "A" * 70}
    with open(os.path.join(work, "db", "db.fasta"), "w") as f:
        f.write("".join(f">{k}\n{v}\n" for k, v in db.items()))
    pdbs = sorted({k.split("_")[0] for k in db})
    open(os.path.join(work, "db", "release_dates.csv"), "w").write(
        "Entry ID,Release Date\n" + "".join(f"{p},2000-01-01\n" for p in pdbs)
    )
    open(os.path.join(work, "db", "cif_pdbs.txt"), "w").write("".join(f"{p}\n" for p in pdbs))
    json.dump(
        {
            "db_fasta": os.path.join(work, "db", "db.fasta"),
            "release_dates": os.path.join(work, "db", "release_dates.csv"),
            "cif_dir": d,
            "cif_pdbs": os.path.join(work, "db", "cif_pdbs.txt"),
            "db": "unused",
        },
        open(os.path.join(work, "config.json"), "w"),
    )
    json.dump({"n_shards": 1, "max_seqs": 3000, "short_max_len": 50}, open(os.path.join(work, "run_info.json"), "w"))
    q = pd.DataFrame(
        {
            "pdb_id": ["1QRY", "2QRY", "3QRY", "4QRY"],
            "auth_chain_id": ["A", "B", "C", "D"],
            "sequence": [q1, q2, q3, q4],
            "release_date": ["2020-01-01"] * 4,
        }
    )
    q.to_csv(os.path.join(work, "queries.tsv"), sep="\t", index=False, lineterminator="\n")
    q.to_csv(mt.shard_paths(work, 0)["tsv"], sep="\t", index=False, lineterminator="\n")
    m8 = [
        ("1QRY_A", "2TPL_A", 1, 30, 1, 30, q1, t1[:30]),  # exact
        ("1QRY_A", "3TPL_A", 1, 29, 1, 29, q1, t1[:30]),  # one extra column: repaired
        ("1QRY_A", "4TPL_A", 1, 27, 1, 24, q1[:28], t1[:25] + "---"),  # extra residues around a gap run
        ("1QRY_A", "5TPL_A", 1, 30, 1, 30, q1, t1[:29] + "C"),  # wrong letter: bad
        ("2QRY_B", "6TPL_A", 9, 26, 1, 18, "U" * 18, "U" * 18),  # low-complexity segment
        ("3QRY_C", "6TPL_A", 1, 20, 1, 20, "U" * 20, "U" * 20),  # low-complexity query
        ("4QRY_D", "7TPL_A", 1, 60, 1, 60, q4, "A" * 60),
    ]  # default mode: kept
    with open(mt.shard_paths(work, 0)["m8"], "w") as f:
        f.write("".join("\t".join(map(str, (r[0], r[1], "1.0E-05") + r[2:])) + "\n" for r in m8))
    cache = mt.TemplateCIFCache(cif_dir=None)
    for tid, s in db.items():
        p = tid.split("_")[0]
        cache.data[p] = {
            "status": "ok",
            "strands": {"A": _rows([("A", i, c) for i, c in enumerate(s, start=1)])},
            "coords": {("A", i): (c, np.array([float(i), 0.0, 0.0])) for i, c in enumerate(s, start=1)},
            "version": mt.CACHE_VERSION,
        }
    return work, cache


def test_extract_short_mode_repair_and_check():
    with tempfile.TemporaryDirectory() as d:
        work, cache = _short_mode_work(d)
        out = os.path.join(d, "out")
        orig = mt.TemplateCIFCache
        mt.TemplateCIFCache = lambda *a, **k: cache
        try:
            mt.cmd_extract(argparse.Namespace(work=work, shard=0, out=out))
        finally:
            mt.TemplateCIFCache = orig
        done = pd.read_csv(mt.shard_paths(work, 0)["done"], sep="\t").set_index("query_id")
        assert done.loc["1QRY_A", ["n_slots", "n_repaired_aln", "n_bad_aln", "search"]].tolist() == [3, 2, 1, "short"]
        assert done.loc["2QRY_B", ["n_slots", "n_lowcomplex_hits", "lowcomplex_query"]].tolist() == [0, 1, 0]
        assert done.loc["3QRY_C", ["n_raw_hits", "n_slots", "lowcomplex_query"]].tolist() == [1, 0, 1]
        assert done.loc["4QRY_D", ["n_slots", "search", "lowcomplex_query"]].tolist() == [1, "default", 0]
        h = pd.read_csv(os.path.join(out, "1QRY_A.hits.tsv"), sep="\t")
        assert h.template_id.tolist() == ["2TPL_A", "3TPL_A", "4TPL_A"]
        assert h.n_paired.tolist() == [30, 29, 24]
        assert h.local_identity.tolist() == [1.0, 1.0, 1.0] and h.n_aligned.tolist() == [30, 29, 24]
        df = pd.read_csv(os.path.join(out, "1QRY_A.templates.csv.gz"))
        # repaired slot 3: query 1-24 -> template 1-24, query 25-27 unaligned (gap run), 28-30 outside the hit
        assert df.x_3.notna().tolist() == [True] * 24 + [False] * 6 and df.x_3[:24].tolist() == list(range(1, 25))
        mt.cmd_check(argparse.Namespace(work=work, out=out))  # passes
        # a kept slot on a low-complexity short query is a check failure
        X = np.full((20, 3), 1.0)
        mt.write_chain(out, "3QRY_C", "U" * 20, [(X, 1.0, 1.0, 1.0, 20)])
        _write_hits(out, "3QRY_C", [{**_hit(1, "6TPL_A", 20, "ok", 1.0), "qend": 20, "n_paired": 20}])
        assert _expect_exit(mt.cmd_check, argparse.Namespace(work=work, out=out)).code == 1
        prob = pd.read_csv(os.path.join(work, "check_problems.tsv"), sep="\t")
        assert prob.values.tolist() == [["3QRY_C", "lowcomplex_slot"]]


def test_low_complexity_homopolymer_only():
    """--lowcomplex-period 1: homopolymers only; never flags a sequence that period 2 does not flag."""
    for s in ("U" * 20, "A" * 7, "uuuuTTTT", "AAAAAAAAAAAG", "XXXXXXXXXX"):
        assert mt.low_complexity(s, 1), s
    for s in (
        "GCGCGCGCGC",
        "UAUAUAUAUAUAUAUAUA",
        "GUGUGUGUGUGUGUGUGUGUGUG",
        "AUAUAUAUGC",
        "AAAAAUGUAAAAAA",
        "GGCGCUUCGGCGCC",
        "",
    ):
        assert not mt.low_complexity(s, 1), s
    assert mt.repeat_fraction("AAAAAAAAGC", 1) == 0.8 and mt.low_complexity("AAAAAAAAGC", 1)
    rng = np.random.default_rng(0)
    for _ in range(2000):
        s = "".join(rng.choice(list("ACGU"), size=int(rng.integers(1, 40)), p=rng.dirichlet(np.ones(4) * 0.3)))
        assert mt.repeat_fraction(s, 1) <= mt.repeat_fraction(s, 2), s


def test_gate_pass_matches_loader():
    """gate_pass == the loader's decided gate (local_identity >= 0.9, n_aligned >= min(25, ceil(0.8 L)), all-NaN
    slots skipped) on files written by write_chain, including the 4-dp rounding boundary."""
    from nucleo.data.per_chain_template_featurizer import PerChainTemplateFeaturizer

    ep = dict(mt.EXTRACT_DEFAULTS)
    assert mt.gate_pass(1.0, 16, 20, ep) and not mt.gate_pass(1.0, 15, 20, ep)  # floor ceil(16.0) = 16
    assert mt.gate_pass(1.0, 25, 31, ep) and not mt.gate_pass(1.0, 24, 200, ep)  # floor min(25, ceil(24.8))
    assert mt.gate_pass(0.89996, 30, 40, ep) and not mt.gate_pass(0.89994, 30, 40, ep)
    assert not mt.gate_pass(1.0, 0, 30, {**ep, "gate_min_aligned": 0})
    assert not mt.gate_pass(1.0, 20, 20, {**ep, "gate_min_aligned_frac": 0})
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as d:
        for t in range(60):
            L = int(rng.integers(5, 80))
            slots, expect = [], []
            for k in range(int(rng.integers(1, 41))):
                n = int(rng.integers(0, L + 1))
                local = float(rng.choice([1.0, 0.95, 0.9, 0.89996, 0.89994, 0.8, rng.random()]))
                X = np.full((L, 3), np.nan)
                X[:n] = k + 1
                slots.append((X, 0.5, n / L, local, n))
                if mt.gate_pass(local, n, L, ep):
                    expect.append(k + 1)
            qid = f"{t + 1:04d}_A"
            mt.write_chain(d, qid, ("ACGU" * L)[:L], slots)
            f = PerChainTemplateFeaturizer(
                templates_dir=d,
                max_templates=40,
                inference_mode=True,
                min_similarity=0.9,
                template_gate_feature="local_identity",
                template_min_aligned=25,
                template_min_aligned_frac=0.8,
            )
            got = [int(x["coords"][x["coords_mask"] == 1][0, 0]) for x in f._load_chain_templates(qid[:4], "A")]
            assert got == expect, (L, got, expect)


_GQ = "GGACUCGAUCGGAUCCGAUAGCUAGCAUCGGCAUGCAAGUCCGAUUGCAGGCUAACGGUC"  # 60 nt, default search mode


def _gate_work(d, name, extract_hits, gate_first, exclude):
    """One 60-nt query; m8 order: X001 (full-length, passes), F001-F045 (20 identical residues: n_aligned 20 < 25,
    fails), P001-P005 (full-length, pass). exclude: X001 listed in exclude_templates.tsv."""
    work = os.path.join(d, name)
    for sub in ("db", "shards", "m8", "done"):
        os.makedirs(os.path.join(work, sub))
    tids = ["X001_A"] + [f"F{i:03d}_A" for i in range(1, 46)] + [f"P{i:03d}_A" for i in range(1, 6)]
    with open(os.path.join(work, "db", "db.fasta"), "w") as f:
        f.write("".join(f">{t}\n{_GQ}\n" for t in tids))
    pdbs = [t.split("_")[0] for t in tids]
    open(os.path.join(work, "db", "release_dates.csv"), "w").write(
        "Entry ID,Release Date\n" + "".join(f"{p},2000-01-01\n" for p in pdbs)
    )
    open(os.path.join(work, "db", "cif_pdbs.txt"), "w").write("".join(f"{p}\n" for p in pdbs))
    json.dump(
        {
            "db_fasta": os.path.join(work, "db", "db.fasta"),
            "release_dates": os.path.join(work, "db", "release_dates.csv"),
            "cif_dir": d,
            "cif_pdbs": os.path.join(work, "db", "cif_pdbs.txt"),
            "db": "unused",
        },
        open(os.path.join(work, "config.json"), "w"),
    )
    ex_text = "query_id\texclude_pdb\n1QRY_A\tX001\n" if exclude else ""
    if exclude:
        open(os.path.join(work, "exclude_templates.tsv"), "w").write(ex_text)
    json.dump(
        {
            "n_shards": 1,
            "max_seqs": 3000,
            "short_max_len": 0,
            "extract_hits": extract_hits,
            "gate_first": gate_first,
            "lowcomplex_period": 1,
            "exclude_templates_sha256": mt.hashlib.sha256(ex_text.encode()).hexdigest() if exclude else "",
        },
        open(os.path.join(work, "run_info.json"), "w"),
    )
    q = pd.DataFrame({"pdb_id": ["1QRY"], "auth_chain_id": ["A"], "sequence": [_GQ], "release_date": ["2020-01-01"]})
    q.to_csv(os.path.join(work, "queries.tsv"), sep="\t", index=False, lineterminator="\n")
    q.to_csv(mt.shard_paths(work, 0)["tsv"], sep="\t", index=False, lineterminator="\n")
    with open(mt.shard_paths(work, 0)["m8"], "w") as f:
        for i, t in enumerate(tids):
            n = 20 if t[0] == "F" else 60
            f.write(f"1QRY_A\t{t}\t1.0E-{60 - i}\t1\t{n}\t1\t{n}\t{_GQ[:n]}\t{_GQ[:n]}\n")
    cache = mt.TemplateCIFCache(cif_dir=None)
    for p in pdbs:
        cache.data[p] = {
            "status": "ok",
            "strands": {"A": _rows([("A", i, c) for i, c in enumerate(_GQ, start=1)])},
            "coords": {("A", i): (c, np.array([float(i), 0.0, 0.0])) for i, c in enumerate(_GQ, start=1)},
            "version": mt.CACHE_VERSION,
        }
    out = os.path.join(work, "out")
    orig = mt.TemplateCIFCache
    mt.TemplateCIFCache = lambda *a, **k: cache
    try:
        mt.cmd_extract(argparse.Namespace(work=work, shard=0, out=out))
    finally:
        mt.TemplateCIFCache = orig
    done = pd.read_csv(mt.shard_paths(work, 0)["done"], sep="\t").iloc[0]
    hits = pd.read_csv(os.path.join(out, "1QRY_A.hits.tsv"), sep="\t")
    df = pd.read_csv(os.path.join(out, "1QRY_A.templates.csv.gz"))
    return work, out, done, hits, df


def test_extract_gate_then_cap_and_exclusion():
    with tempfile.TemporaryDirectory() as d:
        # gate-first off: the first 40 extracted hits are the slots, slot == rank, every manifest row is a slot
        work, out, done, hits, df = _gate_work(d, "old", 40, False, False)
        assert hits.template_id.tolist() == ["X001_A"] + [f"F{i:03d}_A" for i in range(1, 40)]
        assert hits.slot.tolist() == hits["rank"].tolist() == list(range(1, 41))
        assert hits.gate_pass.tolist() == [1] + [0] * 39 and list(hits.columns) == mt.MANIFEST_COLS
        assert (done.n_extracted, done.n_gate_pass, done.n_gate_pass_slots, done.n_excluded) == (40, 1, 1, 0)
        mt.cmd_check(argparse.Namespace(work=work, out=out))
        # gate-first with the cap still at 40 extracted hits: X001 excluded, no passing hit within reach
        work, out, done, hits, df = _gate_work(d, "cap40", 40, True, True)
        assert (done.n_extracted, done.n_gate_pass, done.n_excluded, done.n_slots) == (40, 0, 1, 40)
        mt.cmd_check(argparse.Namespace(work=work, out=out))
        # gate-then-cap: 200 extracted -> 50; the 5 passing hits take slots 1-5, then F001-F035; F036-F045 listed
        work, out, done, hits, df = _gate_work(d, "gate", 200, True, True)
        assert (done.n_extracted, done.n_gate_pass, done.n_gate_pass_slots, done.n_excluded, done.n_slots) == (
            50,
            5,
            5,
            1,
            40,
        )
        assert hits.template_id.tolist() == (
            [f"P{i:03d}_A" for i in range(1, 6)]
            + [f"F{i:03d}_A" for i in range(1, 36)]
            + [f"F{i:03d}_A" for i in range(36, 46)]
        )
        assert hits.slot.tolist() == list(range(1, 41)) + [0] * 10
        assert hits["rank"].tolist() == list(range(46, 51)) + list(range(1, 46))
        assert hits.gate_pass.tolist() == [1] * 5 + [0] * 45
        assert df.n_aligned_1.iloc[0] == 60 and df.n_aligned_6.iloc[0] == 20 and df.x_6.notna().sum() == 20
        mt.cmd_check(argparse.Namespace(work=work, out=out))
        h = os.path.join(out, "1QRY_A.hits.tsv")
        good = open(h).read()

        def problems_after(edit):
            t = hits.copy()
            edit(t)
            t.to_csv(h, sep="\t", index=False, lineterminator="\n")
            assert _expect_exit(mt.cmd_check, argparse.Namespace(work=work, out=out)).code == 1
            open(h, "w").write(good)
            return pd.read_csv(os.path.join(work, "check_problems.tsv"), sep="\t").problem.iloc[0]

        assert "gate_pass_mismatch" in problems_after(lambda t: t.__setitem__("gate_pass", 1))
        assert "excluded_template" in problems_after(
            lambda t: t.__setitem__("template_id", t.template_id.where(t.slot > 0, "X001_A"))
        )

        def swap_first_two_slots(t):
            r = t["rank"].tolist()
            r[0], r[5] = r[5], r[0]
            t["rank"] = r

        assert "slot_order" in problems_after(swap_first_two_slots)
        assert "hit_slots" in problems_after(lambda t: t.__setitem__("slot", list(range(1, 51))))
        mt.cmd_check(argparse.Namespace(work=work, out=out))
        # the exclusion file is pinned by sha256 at planning
        open(os.path.join(work, "exclude_templates.tsv"), "a").write("1QRY_A\tP001\n")
        _expect_exit(mt.read_exclusions, work, mt.extract_params(work))


def test_search_records_extract_options():
    """Missing extract options read as defaults, and the default options keep the fingerprint of a WORK planned
    without them; non-default extract options and the exclusion file enter run_info and the fingerprint; bad inputs
    fail."""
    with tempfile.TemporaryDirectory() as d:
        q = os.path.join(d, "q.tsv")
        open(q, "w").write("pdb_id\tauth_chain_id\tsequence\trelease_date\n1ABC\tA\tGGGAAACCC\t2020-01-01\n")
        works = {}
        for name in ("W0", "W1", "W2", "W3"):
            works[name] = os.path.join(d, name)
            os.makedirs(works[name])
            json.dump({"db": "/x/seqdb"}, open(os.path.join(works[name], "config.json"), "w"))
        out = os.path.join(d, "out")
        mt.cmd_search(_search_args(works["W0"], q, out))
        info0 = json.load(open(os.path.join(works["W0"], "run_info.json")))
        legacy = {k: v for k, v in info0.items() if k not in mt.EXTRACT_DEFAULTS}
        json.dump(legacy, open(os.path.join(works["W0"], "run_info.json"), "w"))
        assert (
            mt.extract_params(works["W0"]) == mt.EXTRACT_DEFAULTS
            and mt.read_exclusions(works["W0"], mt.EXTRACT_DEFAULTS) == {}
        )
        a = _search_args(works["W1"], q, out)
        a.extract_hits, a.gate_first, a.lowcomplex_period = 200, True, 1
        mt.cmd_search(a)
        info1 = json.load(open(os.path.join(works["W1"], "run_info.json")))
        assert info1["fingerprint"] != info0["fingerprint"]
        assert {k: info1[k] for k in ("extract_hits", "gate_first", "lowcomplex_period")} == {
            "extract_hits": 200,
            "gate_first": True,
            "lowcomplex_period": 1,
        }
        ex = os.path.join(d, "ex.tsv")
        open(ex, "w").write("query_id\texclude_pdb\n1ABC_A\t9swn\n")
        a = _search_args(works["W2"], q, out)
        a.exclude_templates = ex
        mt.cmd_search(a)
        info2 = json.load(open(os.path.join(works["W2"], "run_info.json")))
        assert info2["fingerprint"] != info0["fingerprint"] and info2["exclude_templates_sha256"]
        assert mt.read_exclusions(works["W2"], mt.extract_params(works["W2"])) == {"1ABC_A": {"9SWN"}}
        open(ex, "w").write("query_id\texclude_pdb\n2XYZ_A\t9SWN\n")
        _expect_exit(mt.cmd_search, a.__class__(**{**vars(a), "work": works["W3"]}))
        b = _search_args(works["W3"], q, out)
        b.extract_hits = 39
        _expect_exit(mt.cmd_search, b)


if __name__ == "__main__":
    test_map_strand()
    test_extract_hit_guard()
    test_fragment_quality_columns()
    test_parse_error_retried_and_not_cached()
    test_search_refuses_reused_work()
    test_check_reports_empty_zero_and_parse_errors()
    test_low_complexity()
    test_search_params_fingerprint_and_short_mode_shards()
    test_extract_short_mode_repair_and_check()
    test_low_complexity_homopolymer_only()
    test_gate_pass_matches_loader()
    test_extract_gate_then_cap_and_exclusion()
    test_search_records_extract_options()
    print("OK")
