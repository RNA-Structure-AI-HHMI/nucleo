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

"""A checkpoint or a fleet as a card (evals/cards/<id>.yaml). Relative paths resolve against the repository.

Two kinds (`kind`):
  checkpoint  id, kind, title, weights {path, sha256} (a release file: model + nucleo_config + nucleo_meta), step,
              ema (the decay, or null for raw weights; both equal the file's nucleo_meta), fleet_spec {path, sha256}
              | null, fleet_member (the member block of a fleet spec, 11 keys), inputs (rna_only | complex), and
              optionally templates (mmseqs | john_tbm; default the eval's template_source) and
              load_strict_exceptions. The structure evals run it through runner/inference_rna.py.
  fleet       id, kind, title, fleet_spec {path, sha256}, members {<release stem>: {weights {path, sha256}}} (keyed by
              each spec member's model_name), fleet_run (seeds, n_sample and ship rule of fleet_predict.py), templates,
              inputs (per_member). The structure evals run it through fleet_predict.py, one task per target.

A checkpoint card gives both runner paths, each with --load_strict true (false only for a card that lists
load_strict_exceptions, whose dropped keys preflight checks):
  inference_rna_args  runner/inference_rna.py eval flags: the release file loaded directly (--load_checkpoint_path with
                      --load_params_only true for raw weights, --load_ema_checkpoint_path with --ema_decay for EMA
                      weights; the runner applies the file's embedded config), the protocol's base flags, the input
                      type and the template source's base_info overrides.
  fleet_spec / fleet_predict_args  a one-member spec for fleet_predict.py and its command.
"""

import re
import shlex
from dataclasses import dataclass
from pathlib import Path

import yaml

from evals.lib.util import repo_path, resolve, sha256_file

KINDS = ("checkpoint", "fleet")
CARD_KEYS = {"id", "kind", "title", "weights", "step", "ema", "fleet_spec", "fleet_member", "inputs"}
FLEET_KEYS = {"id", "kind", "title", "fleet_spec", "members", "fleet_run", "templates", "inputs"}
OPTIONAL = {"templates", "load_strict_exceptions"}
MEMBER_KEYS = {
    "id",
    "ckpt_dir",
    "model_name",
    "runner",
    "use_msa",
    "use_template",
    "template_gate",
    "use_contact",
    "rnaonly",
    "extra_args",
}
MEMBER_DEFAULTS = {
    "runner": "runner/predict_rna.py",
    "template_gate": "none",
    "use_contact": False,
    "extra_args": "",
}
MEMBER_BOOLS = ("use_msa", "use_template", "use_contact", "rnaonly")
RUNNERS = ("runner/predict_rna.py", "scripts/predict_with_chemmap.py")
FLEET_RUN_KEYS = {"seeds", "n_sample", "top_n", "max_per_ckpt", "rank_by"}
ID = re.compile(r"^[a-z0-9_]+$")
INPUTS = ("rna_only", "complex")
TEMPLATES = ("mmseqs", "john_tbm")


def _bool(v):
    return "true" if v else "false"


def _drop_flag(args, flag):
    """args without `flag <value>` (every occurrence)."""
    out, skip = [], False
    for a in args:
        if skip:
            skip = False
        elif a == flag:
            skip = True
        else:
            out.append(a)
    return out


def normalize_member(m):
    """A fleet-spec member with fleet_predict's defaults filled in (rank_by left out when unset)."""
    out = {**MEMBER_DEFAULTS, **m}
    if out.get("rank_by") is None:
        out.pop("rank_by", None)
    return out


def _value(v):
    return _bool(v) if isinstance(v, bool) else resolve(v)


@dataclass
class Card:
    """An eval card: which checkpoint (or fleet spec) a run uses, with its inputs and settings. `raw` is the
    parsed YAML."""
    path: Path
    raw: dict

    @property
    def id(self):
        return self.raw["id"]

    @property
    def kind(self):
        return self.raw["kind"]

    @property
    def inputs(self):
        return self.raw["inputs"]

    def template_source(self, cfg):
        """The template source of the checkpoint route: the card's `templates`, else the eval's template_source. A
        fleet reads its members' own per-target template CSVs (fleet_predict.py)."""
        if self.kind == "fleet":
            return self.raw["templates"]
        return self.raw.get("templates") or cfg.get("template_source")

    # ---- checkpoint cards
    @property
    def member(self):
        return normalize_member(self.raw["fleet_member"])

    @property
    def weights(self):
        return repo_path(self.raw["weights"]["path"])

    @property
    def sha256(self):
        return self.raw["weights"]["sha256"]

    @property
    def step(self):
        return int(self.raw["step"])

    @property
    def ema(self):
        """The EMA decay as a string (e.g. "0.999"), or None for raw weights."""
        return None if self.raw["ema"] is None else str(self.raw["ema"])

    def fleet_weights(self):
        """The file the fleet path loads: predict_rna.py reads <ckpt_dir>/<model_name>.pt."""
        return repo_path(self.member["ckpt_dir"]) / f"{self.member['model_name']}.pt"

    @property
    def strict_exceptions(self):
        return sorted(self.raw.get("load_strict_exceptions") or [])

    @property
    def load_strict(self):
        return "false" if self.strict_exceptions else "true"

    def arch_args(self):
        """The member's extra_args minus --load_strict and --inference_dropout (each path sets its own, last)."""
        return _drop_flag(_drop_flag(shlex.split(self.member["extra_args"]), "--load_strict"), "--inference_dropout")

    def conditioning_args(self):
        """The inference_rna.py flags that switch MSA, 3D templates and contacts as the card's member says."""
        m = self.member
        return [
            "--data.msa.enable",
            _bool(m["use_msa"]),
            "--data.msa.enable_rna_msa",
            _bool(m["use_msa"]),
            "--data.template.enable_3D",
            _bool(m["use_template"]),
            "--data.template.enable_contact",
            _bool(m["use_contact"]),
        ]

    def input_args(self):
        """The card's input type on the inference_rna path: rna_only strips every non-RNA chain."""
        return ["--data.global_allowed_mol_types", "rna"] if self.inputs == "rna_only" else []

    @staticmethod
    def template_args(part, source):
        """base_info overrides of the part's test set for a template source; refused where the part has none."""
        if source is None or "templates" not in part:
            return []
        if source not in part["templates"]:
            raise ValueError(f"template source {source!r} is not defined for test set {part['test_set']}")
        over = part["templates"][source]
        if over is None:
            raise ValueError(
                f"no loader-format {source} templates for test set {part['test_set']} (protocol "
                f"parts.<p>.templates.{source}: null)"
            )
        return [x for k, v in over.items() for x in (f"--data.{part['test_set']}.base_info.{k}", _value(v))]

    def inference_rna_args(self, protocol, part, seed, run_name, base_dir, source=None):
        """runner/inference_rna.py options for one seed of one eval part. Order: weights, protocol base, card
        conditioning, input type, card architecture, part, template source, seed, forced flags (last wins)."""
        if self.kind != "checkpoint":
            raise ValueError(f"card {self.id} is a {self.kind} card: it runs through fleet_predict.py")
        ir = protocol["inference_rna"]
        weights = (
            ["--load_ema_checkpoint_path", str(self.weights), "--ema_decay", self.ema, "--eval_ema_only", "true"]
            if self.ema
            else [
                "--load_checkpoint_path",
                str(self.weights),
                "--load_params_only",
                "true",
                "--eval_ema_only",
                "false",
                "--ema_decay",
                "-1",
            ]
        )
        return (
            ["--model_name", ir["model_name"], "--run_name", run_name, "--base_dir", str(base_dir), *weights]
            + shlex.split(ir["base_args"])
            + self.conditioning_args()
            + self.input_args()
            + self.arch_args()
            + ["--data.test_sets", part["test_set"]]
            + shlex.split(part.get("args") or "")
            + self.template_args(part, source)
            + ["--seed", str(seed), "--load_strict", self.load_strict]
        )

    def fleet_spec(self):
        """A one-member fleet_predict.py spec: the member verbatim, ckpt_dir made absolute, and extra_args (appended after
        fleet_predict's own flags, so they win) ending --inference_dropout false --load_strict true."""
        m = dict(self.member)
        m["ckpt_dir"] = str(repo_path(m["ckpt_dir"]))
        m["extra_args"] = shlex.join(
            self.arch_args() + ["--inference_dropout", "false", "--load_strict", self.load_strict]
        )
        return {
            "name": f"evals_{self.id}",
            "description": f"evals card {self.id} ({self.path.name})",
            "checkpoints": [m],
        }

    # ---- fleet cards
    def spec_path(self):
        return repo_path(self.raw["fleet_spec"]["path"])

    def fleet_members(self):
        """A fleet card's members in spec order: {spec id: normalized spec member + the card's declared weights}."""
        spec = yaml.safe_load(self.spec_path().read_text())
        return {
            m["id"]: {**normalize_member(m), "weights": self.raw["members"][m["model_name"]]["weights"]}
            for m in spec["checkpoints"]
        }

    def fleet_predict_args(self, spec_path, input_json, seeds, n_sample, extra=()):
        """fleet_predict.py argv (from the repository root); output goes to $OUTPUT_DIR (the task's env)."""
        return [
            "fleet_predict.py",
            "--input_json",
            str(input_json),
            "--fleet_spec",
            str(spec_path),
            "--seeds",
            ",".join(str(s) for s in seeds),
            "--n_sample",
            str(n_sample),
            *extra,
        ]


def _spec_members(fs, err):
    src = repo_path(fs["path"])
    if sha256_file(src) != fs["sha256"]:
        err.append(f"{fs['path']} changed since the card was written (sha256)")
        return None
    return [normalize_member(m) for m in yaml.safe_load(src.read_text())["checkpoints"]]


def _check_sha(w, where, err):
    if not re.fullmatch(r"[0-9a-f]{64}", str(w.get("sha256"))):
        err.append(f"{where}.sha256 is not a sha256")


def _load_fleet(raw, err):
    if set(raw) != FLEET_KEYS:
        err.append(f"fleet card keys: missing {sorted(FLEET_KEYS - set(raw))}, unknown {sorted(set(raw) - FLEET_KEYS)}")
        return
    members = _spec_members(raw["fleet_spec"], err)
    if members is None:
        return
    names = [m["model_name"] for m in members]
    if sorted(names) != sorted(raw["members"]):
        err.append(f"members {sorted(raw['members'])} != the spec's model names {sorted(names)}")
        return
    for m in members:
        w = raw["members"][m["model_name"]]["weights"]
        _check_sha(w, f"members.{m['model_name']}.weights", err)
        loaded = repo_path(m["ckpt_dir"]) / f"{m['model_name']}.pt"
        if loaded.exists() and repo_path(w["path"]).exists() and loaded.resolve() != repo_path(w["path"]).resolve():
            err.append(f"member {m['model_name']}: fleet_predict loads {loaded.resolve()}, card says {w['path']}")
    if set(raw["fleet_run"]) != FLEET_RUN_KEYS:
        err.append(f"fleet_run keys must be {sorted(FLEET_RUN_KEYS)}")
    if raw["templates"] not in TEMPLATES:
        err.append(f"templates must be one of {TEMPLATES}")
    if raw["inputs"] != "per_member":
        err.append("a fleet card's inputs is per_member (each member's rnaonly, as the fleet ships)")


def _load_checkpoint(raw, err):
    if set(raw) - OPTIONAL != CARD_KEYS:
        err.append(f"keys: missing {sorted(CARD_KEYS - set(raw))}, unknown {sorted(set(raw) - CARD_KEYS - OPTIONAL)}")
        return
    _check_sha(raw["weights"], "weights", err)
    if not isinstance(raw["step"], int) or raw["step"] < 0:
        err.append("step must be a non-negative int (the file's nucleo_meta.step)")
    if raw["ema"] is not None and not isinstance(raw["ema"], float):
        err.append("ema must be the EMA decay (a float) or null (the file's nucleo_meta.ema)")
    if raw["inputs"] not in INPUTS:
        err.append(f"inputs must be one of {INPUTS}")
    if raw.get("templates") is not None and raw["templates"] not in TEMPLATES:
        err.append(f"templates must be one of {TEMPLATES}")
    if not all(isinstance(k, str) and k for k in raw.get("load_strict_exceptions") or []):
        err.append("load_strict_exceptions is a list of checkpoint keys")
    m = raw["fleet_member"]
    if set(m) != MEMBER_KEYS:
        err.append(f"fleet_member keys: missing {sorted(MEMBER_KEYS - set(m))}, unknown {sorted(set(m) - MEMBER_KEYS)}")
        return
    nm = normalize_member(m)
    err += [f"fleet_member.{k} must be a bool" for k in MEMBER_BOOLS if not isinstance(nm[k], bool)]
    if nm["template_gate"] not in ("eval", "none"):
        err.append("fleet_member.template_gate must be eval or none")
    if nm["runner"] not in RUNNERS:
        err.append(f"fleet_member.runner must be one of {RUNNERS}")
    if not isinstance(nm["extra_args"], str):
        err.append("fleet_member.extra_args must be a string")
    if nm["rnaonly"] and raw["inputs"] != "rna_only":
        err.append("an rnaonly fleet_member needs inputs: rna_only")
    if raw["fleet_spec"] is not None:
        members = _spec_members(raw["fleet_spec"], err)
        if members is not None and nm not in members:
            err.append(f"fleet_member is not verbatim a member of {raw['fleet_spec']['path']}")


def load(path):
    """Load and validate a card. File contents are not read here (preflight checks the sha256)."""
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text())
    err = []
    if raw.get("kind") not in KINDS:
        raise ValueError(f"{path}: kind {raw.get('kind')!r} must be one of {KINDS}")
    if "TODO" in yaml.safe_dump(raw):
        raise ValueError(f"{path}: unfilled TODO fields")
    if not ID.match(str(raw.get("id"))):
        err.append(f"id {raw.get('id')!r} must match {ID.pattern}")
    (_load_fleet if raw["kind"] == "fleet" else _load_checkpoint)(raw, err)
    if err:
        raise ValueError(f"{path}: " + "; ".join(err))
    card = Card(path, raw)
    if (
        card.kind == "checkpoint"
        and card.fleet_weights().exists()
        and card.weights.exists()
        and card.fleet_weights().resolve() != card.weights.resolve()
    ):
        raise ValueError(
            f"{path}: fleet path loads {card.fleet_weights().resolve()}, eval path {card.weights.resolve()}"
        )
    return card
