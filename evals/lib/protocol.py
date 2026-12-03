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

"""The evaluation protocol (evals/protocol.yaml).

`sha256` is the hash of the file. `eval_sha(name)` hashes the shared blocks and that eval's block (UNHASHED blocks
left out): a run records it in run.json, and compare refuses a run whose eval sha is not the protocol's. Paths name
their roots as ${VAR}; `protocol[key]` and eval() return them expanded, `raw` keeps them as written.
"""

from pathlib import Path

import yaml

from evals.lib.util import EVALS, UNSET, Unset, expand_vars, sha256_file, sha256_json

DEFAULT = EVALS / "protocol.yaml"
UNHASHED = ("paths", "executors")
KINDS = ("structure", "calibration")
STRUCTURE_KEYS = ("targets_sha256", "metrics", "score_shards", "checkpoint", "fleet", "template_source", "parts")


class Protocol:
    """The eval protocol (protocol.yaml): every eval's settings, with the file's sha256 and per-eval hashes."""
    def __init__(self, path=DEFAULT):
        self.path = Path(path)
        self.raw = yaml.safe_load(self.path.read_text())
        self.sha256 = sha256_file(self.path)
        self.version = self.raw["version"]

    def __getitem__(self, key):
        return expand_vars(self.raw[key])

    def get(self, key, default=None):
        return expand_vars(self.raw.get(key, default))

    @property
    def evals(self):
        return list(self.raw["evals"])

    def eval(self, name):
        """The eval's block, its paths expanded."""
        evals = self.raw["evals"]
        if name not in evals:
            raise KeyError(f"no eval {name!r} in {self.path.name}; have {sorted(evals)}")
        e = evals[name]
        if e.get("kind") not in KINDS:
            raise ValueError(f"eval {name!r}: kind {e.get('kind')!r} is not one of {KINDS}")
        if e["kind"] == "structure":
            missing = [k for k in STRUCTURE_KEYS if k not in e]
            if missing:
                raise ValueError(f"eval {name!r} lacks {missing}")
            if len(e["parts"]) != 1:
                raise ValueError(f"eval {name!r}: a structure eval has one part, not {sorted(e['parts'])}")
        return expand_vars(e)

    def kind(self, name):
        return self.raw["evals"][name]["kind"]

    def part(self, name):
        """(part name, part block) of a structure eval."""
        ((p, pc),) = self.eval(name)["parts"].items()
        return p, pc

    def route(self, name, card):
        """The route block (seeds, n_sample, ship) of a structure eval for a card: `fleet` for a fleet card."""
        return self.eval(name)["fleet" if card.kind == "fleet" else "checkpoint"]

    def hashed(self, name):
        shared = {k: v for k, v in self.raw.items() if k not in UNHASHED and k != "evals"}
        return {**shared, "eval": self.raw["evals"][name]}

    def eval_sha(self, name):
        return sha256_json(self.hashed(name))

    def executor(self, name):
        ex = self.get("executors") or {}
        if name not in ex:
            raise ValueError(f"executor {name!r} is not in the protocol's executors {sorted(ex)}")
        return ex[name] or {}

    def check_queue(self, queue, what="queue"):
        """A GPU queue an LSF run may use: any non-empty queue name (your site's)."""
        if not queue or UNSET.search(str(queue)):
            raise Unset(f"{what}: no GPU queue (set NUCLEO_GPU_QUEUE or pass --queue)")
        return queue

    def gpu_name(self):
        """The GPU the census expects on the LSF GPU queue, or None (then one GPU type per part)."""
        v = self.executor("lsf").get("gpu_name")
        return None if not v or UNSET.search(str(v)) else v
