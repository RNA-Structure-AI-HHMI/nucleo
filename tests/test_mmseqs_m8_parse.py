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

"""mmseqs_templates.read_m8: rejoins the split records mmseqs 18 writes for some long alignments, fails closed otherwise.

Such records (7A01_K3, 9Y4H_B2) read `...\tqaln\n\ttaln\n\n` (or without the blank line) instead of
`...\tqaln\ttaln\n`; a reader that keeps only 9-field lines would drop every such hit.
Run: PYTHONPATH=. python tests/test_mmseqs_m8_parse.py
"""

import importlib.util
import os
import tempfile

_DRIVER = os.path.join(os.path.dirname(__file__), "..", "scripts", "templates", "mmseqs_templates.py")
_spec = importlib.util.spec_from_file_location("mmseqs_templates", _DRIVER)
mt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mt)

OK1 = "Q_A\tT1_A\t1.0E-10\t1\t6\t2\t7\tACGUAC\tACGUAC"
OK2 = "Q_A\tT2_B\t2.0E-05\t2\t5\t1\t5\tCG-UA\tCGAUA"
REV = "Q_A\tT3_C\t3.0E-04\t6\t1\t1\t6\tGUACGU\tGUACGU"


def _read(text):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.m8")
        with open(p, "w") as f:
            f.write(text)
        return mt.read_m8(p)


def test_plain_file():
    assert _read(f"{OK1}\n{OK2}\n{REV}\n") == [r.split("\t") for r in (OK1, OK2, REV)]
    assert _read("") == []


def test_split_records_are_rejoined():
    split_blank = OK1.replace("\tACGUAC\tACGUAC", "\tACGUAC\n\tACGUAC\n")  # qaln\n \t taln\n \n
    split_noblank = OK2.replace("\tCG-UA\tCGAUA", "\tCG-UA\n\tCGAUA")  # qaln\n \t taln\n
    got = _read(f"{split_blank}\n{split_noblank}\n{REV}\n")
    assert got == [r.split("\t") for r in (OK1, OK2, REV)], got
    # taln did not reach the target end: mmseqs appended the next target residue (G); it is cut to len(qaln)
    split_extra = OK2.replace("\tCG-UA\tCGAUA", "\tCG-UA\n\tCGAUAG")
    assert _read(f"{split_extra}\n") == [OK2.split("\t")]


def test_unsplit_one_column_too_long_is_left_to_the_span_check():
    # the unsplit form of the defect parses as a plain record; extract_hit's span check rejects it
    long_rec = "Q_A\tT1_A\t1.0E-10\t1\t5\t2\t6\tACGUAC\tACGUAC"
    assert _read(long_rec + "\n") == [long_rec.split("\t")]
    p = long_rec.split("\t")
    assert mt.extract_hit(None, "T1_A", 6, int(p[3]), int(p[4]), int(p[5]), p[7], p[8], {"T1_A": "AACGUAC"}) is None


def test_alignment_against_sequences():
    """The unsplit one-extra-residue records are repaired against the real sequences."""
    f = mt.alignment_against_sequences
    q, t = "AACGUACGG", "GACGUACGUU"
    # exact: query 2-7 ACGUAC vs target 2-7 ACGUAC
    assert f("ACGUAC", "ACGUAC", q, t, 2, 7, 2, 7) == ("ACGUAC", "ACGUAC", "exact")
    # extra last column = (q[qend], t[tend])
    assert f("ACGUACG", "ACGUACG", q, t, 2, 7, 2, 7) == ("ACGUAC", "ACGUAC", "repaired")
    # alignment ending in a target-gap run: q's extra residue is the last column, t's sits before the run
    # (8UKB_L5 vs 7A01_e2): true alignment ACGUAC/ACG---, written ACGUACG/ACGU---
    assert f("ACGUACG", "ACGU---", q, t, 2, 7, 2, 4) == ("ACGUAC", "ACG---", "repaired")
    # gaps inside, extra last column
    assert f("ACG-UACG", "ACGGUACG", "AACGUACGG", "GACGGUACGUU", 2, 7, 2, 8) == ("ACG-UAC", "ACGGUAC", "repaired")
    # X, N and any other non-ACGU letter are one class; T == U
    assert f("ACNTAC", "ACXUAC", "AACXUACGG", "GACPUACGUU", 2, 7, 2, 7)[2] == "exact"
    assert f("ACGTAC", "ACXUAC", "AACXUACGG", "GACPUACGUU", 2, 7, 2, 7)[2] == "bad"
    # anything else is bad: wrong letter, extra residue on one side only, two extra residues, unequal lengths
    assert f("ACGAAC", "ACGUAC", q, t, 2, 7, 2, 7) == (None, None, "bad")
    assert f("ACGUACG", "ACGUAC-", q, t, 2, 7, 2, 7)[2] == "bad"
    assert f("ACGUACGG", "ACGUACGU", q, t, 2, 7, 2, 7)[2] == "bad"
    assert f("ACGUAC", "ACGUA", q, t, 2, 7, 2, 6)[2] == "bad"


def test_malformed_fails_closed():
    for bad in (
        f"{OK1}\nQ_A\tT9\t1e-3\t1\t2\n",
        OK1.replace("\tACGUAC\tACGUAC", "\tACGUAC\n") + "\n",
        OK1.replace("\tACGUAC\tACGUAC", "\tACGUAC\n\tACGU\n"),
    ):  # truncated taln after rejoin
        try:
            _read(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted malformed m8: {bad!r}")


if __name__ == "__main__":
    test_plain_file()
    test_split_records_are_rejoined()
    test_unsplit_one_column_too_long_is_left_to_the_span_check()
    test_alignment_against_sequences()
    test_malformed_fails_closed()
    print("OK")
