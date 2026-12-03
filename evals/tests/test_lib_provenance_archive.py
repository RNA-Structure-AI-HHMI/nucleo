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

"""provenance.archive: a run's task records in one gzip'd tar (members provenance/<id>.json, sorted), byte-reproducible.
Run: PYTHONPATH=. python -m unittest evals.tests.test_lib_provenance_archive"""

import json
import tarfile
import tempfile
import time
import unittest
from pathlib import Path

from evals.lib import provenance


class TestArchive(unittest.TestCase):
    def test_contents_and_reproducible(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            recs = {}
            for k in ("t3", "t1", "t2"):
                p = d / f"{k}.json"
                p.write_text(json.dumps({"task": k, "exit_code": 0}))
                recs[k] = p
            a, b = d / "a.tar.gz", d / "b.tar.gz"
            self.assertEqual(provenance.archive(recs, a), 3)
            time.sleep(1.1)
            provenance.archive(dict(reversed(list(recs.items()))), b)
            self.assertEqual(a.read_bytes(), b.read_bytes())
            with tarfile.open(a) as tar:
                self.assertEqual(tar.getnames(), ["provenance/t1.json", "provenance/t2.json", "provenance/t3.json"])
                self.assertEqual(json.load(tar.extractfile("provenance/t2.json"))["task"], "t2")


if __name__ == "__main__":
    unittest.main()
