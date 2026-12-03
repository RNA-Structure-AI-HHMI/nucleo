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

"""The checkpoint config: the settings a checkpoint must run with, carried by the checkpoint itself (embedded as
checkpoint["nucleo_config"], or a sidecar <ckpt>.nucleo_config.yaml next to a .pt that is not re-saved), so no runner falls
back to repo defaults that have moved since the checkpoint was trained. Schema:
    {"version": 2, "flags": {"<dotted.config.key>": value}}   (an optional "source" names where the flags came from)
flags are applied like CLI overrides, before the explicit CLI. A key in ARCH_KEYS that conflicts with an explicit CLI value
is refused unless --override_ckpt_config true (the runners implement that; this module only defines the keys).

flags = select(resolved): the forward-pass and featurization settings of a resolved inference config
(scripts/resolve_ckpt_config.py), without training-only knobs, GPU kernel switches, memory chunking, paths and per-run
choices (seeds, N_sample).
    python scripts/ckpt_config_flags.py sidecars <records dir> [--write]   # one sidecar per fleet-spec .pt file
    python scripts/ckpt_config_flags.py profile <out.yaml> <source> <sidecar> [<sidecar> ...]   # a family's common flags
"""

import os
import sys
from pathlib import Path

import yaml

SCHEMA_VERSION = 2
SIDECAR_SUFFIX = ".nucleo_config.yaml"
ARCH_KEYS = (
    "model.N_cycle",
    "model.contact_map_module.enable",
    "model.template_embedder.empty_returns_zero",
)
PREFIXES = (
    "model.",
    "data.template.",
    "data.chemical_mapping.",
    "data.msa.",
    "sample_diffusion.",
    "inference_noise_scheduler.",
)
# data.split_identical_entities: the inference entity form, per checkpoint (nucleo/data/inference/entity_split.py);
# data.merge_single_protein_paired_msa: the inference single-protein paired MSA merge, per checkpoint
# (nucleo/data/msa/msa_featurizer.py).
TOP_LEVEL = (
    "model_name",
    "use_msa",
    "max_atoms_per_token",
    "max_atom_templates",
    "sigma_data",
    "no_bins",
    "n_blocks",
    "c_atom",
    "c_atompair",
    "c_s",
    "c_s_inputs",
    "c_token",
    "c_z",
    "hidden_scale_up",
    "data.global_allowed_mol_types",
    "data.split_identical_entities",
    "data.merge_single_protein_paired_msa",
)
# TOP_LEVEL keys that only the prediction runner's defaults have (configs/configs_inference.py). The eval and training
# runners read data.msa.enable instead, so a checkpoint config that carries one is not applied there.
PREDICT_ONLY = ("use_msa",)
EXCLUDE = (
    "dropout",
    "drop_rate",
    "blocks_per_ckpt",
    "fine_grained_checkpoint",
    "chunk",
    "log_every",
    "checkpoint_min_len",
    "stop_gradient",
    "train",
    "leak_",
    "contact_regimes",
    "_probability",
    "noise_std",
    "N_sample",
)
PATH_KEYS = ("_dir", "dir", "_path", "manifest", "_file", "_fpath")


def select(resolved):
    """{key: value} of the settings a checkpoint must run with, from a flat resolved config."""
    out = {}
    for k, v in resolved.items():
        if not (k in TOP_LEVEL or k.startswith(PREFIXES)):
            continue
        if any(s in k for s in EXCLUDE) or k.endswith(PATH_KEYS):
            continue
        if isinstance(v, str) and (v.startswith("/") or v.startswith("<")):
            continue
        out[k] = v
    return out


def read_sidecar(pt):
    """The checkpoint config next to a .pt file, or None."""
    f = sidecar_path(pt)
    return yaml.safe_load(f.read_text()) if f.exists() else None


def unknown_keys(cfg, flags):
    """The flag keys that are not settings of cfg (model_name aside, which apply_flags does not apply, and the
    PREDICT_ONLY keys, which a runner without them skips)."""
    out = []
    for k in flags:
        if k == "model_name" or k in PREDICT_ONLY:
            continue
        node = cfg
        for q in k.split("."):
            if not hasattr(node, "keys") or q not in node:
                out.append(k)
                break
            node = node[q]
    return sorted(out)


def refuse_unknown_keys(cfg, flags, where=None):
    """Raise when a checkpoint config holds a key that is not a setting of cfg (where: the checkpoint or file)."""
    unknown = unknown_keys(cfg, flags)
    if unknown:
        raise ValueError(
            f"checkpoint config of {where or 'the checkpoint'}: {len(unknown)} "
            f"key{'s' if len(unknown) > 1 else ''} this code does not have: {', '.join(unknown)}. The config was "
            "written by another version of the code; run the checkpoint with that version, or with a config that "
            "holds only current keys (docs/checkpoints.md)."
        )


def apply_flags(cfg, doc, cli_keys, override=False, where=None):
    """Apply a checkpoint config to a parsed ConfigDict (after parse_configs and the model_configs update): every flag the
    command line did not set explicitly takes the checkpoint's value; an explicit CLI value wins, except on an ARCH_KEYS
    key with a different value, which raises unless override (--override_ckpt_config true). cli_keys: the dotted keys
    given on the command line. A flag that is not a setting of this code is refused, naming the key and the config
    (where: the checkpoint or file it came from). Returns the keys that took the checkpoint's value."""
    if doc.get("version") != SCHEMA_VERSION:
        raise ValueError(f"checkpoint config version {doc.get('version')!r}, this code reads {SCHEMA_VERSION}")
    refuse_unknown_keys(cfg, doc["flags"], where or doc.get("source"))
    applied = []
    for k, v in doc["flags"].items():
        if k == "model_name":  # selects a model_configs block only; the flags already pin its resolved values, and on
            continue  # the predict path it also names the .pt file, so the command line keeps it
        if k in PREDICT_ONLY and k not in cfg:
            continue
        parts = k.split(".")
        node = cfg
        for q in parts[:-1]:
            node = node[q]
        if k in cli_keys:
            if k in ARCH_KEYS and repr(_plain(node[parts[-1]])) != repr(v) and not override:
                raise ValueError(
                    f"--{k} {_plain(node[parts[-1]])!r} conflicts with the checkpoint's {v!r} "
                    f"({doc.get('source')}); pass --override_ckpt_config true to run it anyway"
                )
            continue
        node[parts[-1]] = v
        applied.append(k)
    return applied


def _plain(v):
    return list(v) if isinstance(v, tuple) else v


def sidecar_path(pt):
    return Path(str(pt)[:-3] + SIDECAR_SUFFIX if str(pt).endswith(".pt") else str(pt) + SIDECAR_SUFFIX)


def record_spec(rec):
    """(spec path relative to the repo, member id) of a record, from its first line (scripts/resolve_ckpt_config.py write)."""
    import re

    m = re.match(r"# Resolved inference config of (\S+) (\S+) \(sha256", Path(rec).read_text().split("\n", 1)[0])
    if not m:
        raise ValueError(f"{rec}: no spec / member in the header")
    return m.group(1), m.group(2)


def load_record(path):
    return yaml.safe_load(Path(path).read_text())


def sidecars(records_dir, write=False):
    """One sidecar per .pt path the fleet specs name: the selected flags of every spec member that runs that path,
    keeping a key only where all those members agree (a key that differs is a per-run arm choice, e.g. MSA on / off).
    Per path, not per real file, so each path keeps the model_name its specs pass."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import fleet_predict as fp

    repo = Path(__file__).resolve().parents[1]
    files = {}
    for rec in sorted(Path(records_dir).glob("*/*.yaml")):
        spec, member = record_spec(rec)
        ckpt = next(c for c in fp.load_fleet_spec(repo / spec) if c.id == member)
        pt = (
            (repo / ckpt.ckpt_dir / f"{ckpt.model_name}.pt")
            if not Path(ckpt.ckpt_dir).is_absolute()
            else Path(ckpt.ckpt_dir) / f"{ckpt.model_name}.pt"
        )
        if not pt.exists():
            print(f"skip {spec}/{member}: {pt} missing")
            continue
        files.setdefault(os.path.abspath(pt), []).append((spec, member, select(load_record(rec))))
    for pt, users in sorted(files.items()):
        keys = set.intersection(*(set(u[2]) for u in users))
        flags = {k: users[0][2][k] for k in sorted(keys) if all(repr(u[2][k]) == repr(users[0][2][k]) for u in users)}
        per_run = sorted(k for k in keys if k not in flags)
        members = ", ".join(f"{s}:{m}" for s, m, _ in users)
        doc = {"version": SCHEMA_VERSION, "source": f"fleet_specs: {members}", "flags": flags}
        out = sidecar_path(pt)
        print(f"{out}: {len(flags)} flags; per-run (left free): {', '.join(per_run) or '-'}; members {members}")
        if write:
            if out.exists():
                print(f"  exists, not overwritten: {out}")
                continue
            out.write_text(
                f"# Checkpoint config (scripts/ckpt_config_flags.py): the settings this file ran with in the "
                f"fleet specs below, resolved at commit {os.environ.get('RECORDS_COMMIT', '?')}.\n"
                + yaml.safe_dump(doc, sort_keys=False, width=1000)
            )


def profile(out, source, paths):
    """A family profile: the flags every given sidecar shares with the same value, for checkpoints of that family that
    carry no config of their own (e.g. a training run's own checkpoints)."""
    docs = [yaml.safe_load(Path(q).read_text()) for q in paths]
    keys = set.intersection(*(set(d["flags"]) for d in docs))
    flags = {
        k: docs[0]["flags"][k]
        for k in sorted(keys)
        if all(repr(d["flags"][k]) == repr(docs[0]["flags"][k]) for d in docs)
    }
    doc = {"version": SCHEMA_VERSION, "source": source, "flags": flags}
    Path(out).write_text(
        "# Family profile (scripts/ckpt_config_flags.py profile): the flags shared by\n"
        + "".join(f"#   {q}\n" for q in paths)
        + yaml.safe_dump(doc, sort_keys=False, width=1000)
    )
    print(
        f"{len(flags)} flags -> {out}; left out (differ within the family): "
        f"{', '.join(sorted(k for k in keys if k not in flags)) or '-'}"
    )


if __name__ == "__main__":
    if sys.argv[1] == "sidecars":
        sidecars(sys.argv[2], write="--write" in sys.argv)
    elif sys.argv[1] == "profile":
        profile(sys.argv[2], sys.argv[3], sys.argv[4:])
