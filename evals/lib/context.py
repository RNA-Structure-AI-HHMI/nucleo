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

"""The run context handed to an eval module (evals/<eval>/run.py), and loading that module.

One run (card x eval) lives in <runs root>/<eval>/<card id>/: run.json, preflight.json, tasks/, jobs/, logs/, the
predictions, scores/, relaxed/, structures.tsv, per_target.tsv, integrity.json, provenance.tar.gz and compare.tsv. The
runs root is $NUCLEO_EVALS_ROOT, else evals/runs/ in this checkout (gitignored).
"""

import importlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from evals.lib.provenance import git_state
from evals.lib.util import EVALS, REPO, UNSET

EXECUTORS = ("lsf", "local")


def runs_root(protocol):
    p = protocol["paths"]["runs_root"]
    return EVALS / "runs" if not p or UNSET.search(p) else Path(p)


@dataclass
class Ctx:
    """One run of one eval with one card: its protocol, executor and GPU queues, and its run directory."""
    eval_name: str
    card: object  # evals.lib.card.Card
    protocol: object  # evals.lib.protocol.Protocol
    executor: str = "lsf"
    queues: dict = field(default_factory=dict)  # {part: GPU queue} overriding the protocol's (run.json records it)

    @property
    def cfg(self):
        return self.protocol.eval(self.eval_name)

    @property
    def run_dir(self):
        return runs_root(self.protocol) / self.eval_name / self.card.id

    @property
    def log_dir(self):
        return self.run_dir / "logs"

    def route(self):
        return self.protocol.route(self.eval_name, self.card)

    def queue(self, part):
        """The LSF GPU queue of a part: the run's choice, else the protocol's default (None under the local executor)."""
        if self.executor != "lsf":
            return None
        q = self.queues.get(part) or self.protocol.executor("lsf").get("gpu_queue")
        return self.protocol.check_queue(q, f"{self.eval_name} part {part}")

    def run_json(self):
        p = self.run_dir / "run.json"
        return json.loads(p.read_text()) if p.exists() else None

    def start(self):
        """Create the run dir and run.json; refuse a run dir made under another eval sha, executor or queue choice.
        run.json records the code (git HEAD and whether the tree had changes), the eval sha and the card."""
        cfg = self.cfg
        parts = list(cfg.get("parts") or {})
        meta = {
            "eval": self.eval_name,
            "card": self.card.id,
            "card_path": str(self.card.path),
            "card_kind": self.card.kind,
            "eval_sha": self.protocol.eval_sha(self.eval_name),
            "protocol_sha256": self.protocol.sha256,
            "protocol_version": self.protocol.version,
            "code": git_state(REPO),
            "executor": self.executor,
            "queues": {p: self.queue(p) for p in parts} if self.executor == "lsf" else {},
            "templates": self.card.template_source(cfg),
            "inputs": self.card.raw.get("inputs"),
        }
        old = self.run_json()
        if old is not None:
            diff = [k for k in ("eval_sha", "executor", "queues") if old.get(k, meta[k]) != meta[k]]
            if diff:
                raise SystemExit(
                    f"{self.run_dir}/run.json was made with another {diff}: use a new card id or remove "
                    f"the run dir, never mix two in one run"
                )
            return old
        self.log_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "run.json").write_text(json.dumps(meta, indent=1) + "\n")
        return meta


def eval_module(name):
    """evals.<name>.run, which must define tasks, collect, score and aggregate (README.md, "Contract")."""
    mod = importlib.import_module(f"evals.{name}.run")
    missing = [f for f in ("tasks", "collect", "score", "aggregate") if not callable(getattr(mod, f, None))]
    if missing:
        raise AttributeError(f"evals.{name}.run lacks {missing}")
    return mod
