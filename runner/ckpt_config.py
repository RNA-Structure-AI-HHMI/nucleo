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

"""Checkpoint configs at run time: each checkpoint carries its own config, so moving repo defaults do not change it.

A checkpoint's config comes from checkpoint["nucleo_config"] or the sidecar <ckpt>.nucleo_config.yaml next to it, and an
explicit --ckpt_config <yaml> (e.g. a family profile in configs/ckpt_profiles/) is laid over it. Flags the command line
does not set take the config's value; an architecture key that conflicts with the command line is refused unless
--override_ckpt_config true. Key list, schema and apply rule: scripts/ckpt_config_flags.py.

The load guard refuses a load that drops a conditioning module: weights for one the run does not build, or a built one
with no weights (it would run zero-initialised). A release file (it carries nucleo_meta) must load exactly on the
prediction runners: any missing, unexpected or shape-mismatched key is refused whatever --load_strict says
(guard_release_load).
"""

import os
import sys

import torch
import yaml

from scripts.ckpt_config_flags import (
    ARCH_KEYS,
    SCHEMA_VERSION,
    apply_flags,
    read_sidecar,
    refuse_unknown_keys,
    sidecar_path,
)

GUARDED_MODULES = ("contact_map_module", "atom_template_module")
# Set by pop_runner_args() at start-up, read by the runners' checkpoint loading.
RUN_ARGS = {"ckpt_config": None, "override_ckpt_config": False}


def pop_runner_args(argv=None):
    """Remove --ckpt_config and --override_ckpt_config from argv (they are not config keys); return their values."""
    argv = sys.argv if argv is None else argv
    out = RUN_ARGS
    i = 1
    while i < len(argv):
        k = argv[i][2:] if argv[i].startswith("--") else None
        if k in out and i + 1 < len(argv):
            out[k] = argv[i + 1] if k == "ckpt_config" else argv[i + 1].lower() == "true"
            del argv[i : i + 2]
        else:
            i += 1
    return out["ckpt_config"], out["override_ckpt_config"]


def cli_keys(argv=None):
    """The dotted config keys given on the command line (parse_sys_args reads `--key value` pairs)."""
    args = (sys.argv if argv is None else argv)[1:]
    return {k[2:] for k in args[::2] if k.startswith("--")}


def embedded_config(pt):
    """checkpoint["nucleo_config"] without reading the weights (mmap), or None."""
    try:
        ckpt = torch.load(pt, map_location="cpu", mmap=True, weights_only=False)
    except Exception:
        return None
    return ckpt.get("nucleo_config") if isinstance(ckpt, dict) else None


def apply_checkpoint_config(configs, pt, explicit=None, override=False, keys=None, log=print, arch_only=False):
    """Apply the config of checkpoint `pt` (embedded, else sidecar) and then `explicit` (a YAML path) to `configs`, after
    parse_configs and the model_configs update. Returns the merged config document, or None when there is none.
    arch_only (training): take only ARCH_KEYS from the checkpoint's own config, so the run's training and featurization
    flags stay the run's; an explicit --ckpt_config still applies in full. The checkpoint's whole config is checked for
    keys this code does not have before that filter, so every runner refuses a config of another version of the code."""
    keys = cli_keys() if keys is None else keys
    base, label = None, None
    if pt and os.path.exists(pt):
        base = embedded_config(pt)
        label = "embedded" if base else None
        if base is None:
            base = read_sidecar(pt)
            label = f"sidecar {sidecar_path(pt)}" if base else None
    extra = yaml.safe_load(open(explicit)) if explicit else None
    if base is None and extra is None:
        log(
            f"WARNING: checkpoint {pt or '(sweep or unset)'} carries no config (no embedded nucleo_config, no sidecar, no --ckpt_config): it "
            "runs on the repo defaults. The load guard catches a missing or extra conditioning module, but not a "
            "template-embedder mismatch (model.template_embedder.empty_returns_zero); pass a profile from "
            "configs/ckpt_profiles/ with --ckpt_config if the checkpoint predates the current defaults."
        )
        return None
    for d in (base, extra):
        if d is not None and d.get("version") != SCHEMA_VERSION:
            raise ValueError(f"checkpoint config version {d.get('version')!r}, this code reads {SCHEMA_VERSION}")
    if base is not None and arch_only:
        refuse_unknown_keys(configs, base["flags"], f"{pt} ({label})")
        base = {**base, "flags": {k: v for k, v in base["flags"].items() if k in ARCH_KEYS}}
        label += " (architecture keys only)"
    if base is not None and extra is not None and not override:
        clash = [
            k
            for k in ARCH_KEYS
            if k != "model_name"
            and k in base["flags"]
            and k in extra["flags"]
            and repr(base["flags"][k]) != repr(extra["flags"][k])
        ]
        if clash:
            raise ValueError(
                f"--ckpt_config {explicit} conflicts with the checkpoint's own config ({label}) on {clash}; "
                "pass --override_ckpt_config true to run it anyway"
            )
    doc = dict(base or extra)
    doc["flags"] = {**(base or {}).get("flags", {}), **(extra or {}).get("flags", {})}
    # model_name only picks a model_configs block, whose resolved values (N_cycle, N_step, ...) the flags carry; it also
    # names the .pt file on the predict path. It is not applied or compared: inference_rna passes an architecture name
    # (protenix_base_default_v1.0.0) for a file whose config records its fleet-spec stem (e.g. nucleo_post_casp).
    doc["flags"].pop("model_name", None)
    doc["source"] = " + ".join(s for s in ((base or {}).get("source"), (extra or {}).get("source")) if s)
    where = " + ".join(x for x in (pt and label and f"{pt} ({label})", explicit and f"--ckpt_config {explicit}") if x)
    applied = apply_flags(configs, doc, keys, override=override, where=where)
    log(
        f"Checkpoint config: {' + '.join(x for x in (label, explicit and f'--ckpt_config {explicit}') if x)}: "
        f"{len(applied)} of {len(doc['flags'])} flags applied, the rest set on the command line"
    )
    return doc


def match_module_prefix(state_dict, ddp, source="checkpoint"):
    """The weights with the names the model expects: multi-GPU training wraps the model, so its weight names start
    with `module.`; a release weights file and a single-GPU checkpoint have none. Adds or strips the prefix as the
    run needs; a file with no weights, or with the prefix on only some names, is refused."""
    keys = list(state_dict)
    if not keys:
        raise RuntimeError(f"{source}: no weights in the file")
    n_prefixed = sum(k.startswith("module.") for k in keys)
    if n_prefixed not in (0, len(keys)):
        raise RuntimeError(f"{source}: {n_prefixed} of {len(keys)} weight names start with 'module.'; expected all or none")
    if n_prefixed and not ddp:
        return {k[len("module.") :]: v for k, v in state_dict.items()}
    if not n_prefixed and ddp:
        return {"module." + k: v for k, v in state_dict.items()}
    return state_dict


def guard_load(model_keys, missing, unexpected, override=False, log=print, fresh_ok=False):
    """Refuse a load that drops a conditioning module (see the module docstring); --override_ckpt_config true warns.
    model_keys: the model's state_dict keys; missing / unexpected: load_state_dict's report. fresh_ok (training): a
    built module with no weights is a fresh initialisation, logged, not refused (e.g. a contact module trained from
    the Protenix base)."""
    top = lambda k: k.removeprefix("module.").split(".")[0]
    extra = sorted({top(k) for k in unexpected} & set(GUARDED_MODULES))
    built = {m: sum(top(k) == m for k in model_keys) for m in GUARDED_MODULES}
    absent = sorted(m for m in GUARDED_MODULES if built[m] and sum(top(k) == m for k in missing) == built[m])
    msg = []
    if extra:
        msg.append(
            f"the checkpoint has weights for {extra}, which this run does not build (pass the module's "
            "--model.<module>.enable true, or the checkpoint's config)"
        )
    if absent and fresh_ok:
        log(
            f"Checkpoint load: {absent} start from fresh initialisation (no weights in the checkpoint). Expected from "
            "the Protenix base; if this is a trained Nucleo checkpoint of the older architecture, stop and pass "
            "--ckpt_config configs/ckpt_profiles/protenix_v1.yaml (docs/checkpoints.md)"
        )
        absent = []
    if absent:
        msg.append(
            f"this run builds {absent}, which the checkpoint has no weights for (they would run "
            "zero-initialised; pass --model.<module>.enable false, or the checkpoint's config)"
        )
    if not msg:
        return
    text = "Checkpoint load: " + "; ".join(msg)
    if override:
        log("WARNING: " + text + " (--override_ckpt_config true)")
        return
    raise RuntimeError(text + ". --override_ckpt_config true runs it anyway.")


def guard_release_load(checkpoint, missing, unexpected, dropped, override=False, log=print):
    """A release file (checkpoint["nucleo_meta"]) loads into the model its own config builds, so every key must match:
    a missing, unexpected or shape-mismatched (dropped by --load_strict false) key means a command-line flag changed
    the architecture (e.g. --model.template_embedder.n_blocks) and part of the model would run untrained. Refused
    unless --override_ckpt_config true (then a WARNING). The prediction runners call it; training does not (a
    fine-tune may re-initialise modules on purpose)."""
    if not isinstance(checkpoint.get("nucleo_meta"), dict):
        return
    counts = {"missing": len(missing), "unexpected": len(unexpected), "shape-mismatched": len(dropped)}
    if not any(counts.values()):
        return
    first = sorted([*missing, *unexpected, *(d[0] for d in dropped)])[:5]
    text = (
        f"Checkpoint load: a release file must load exactly, got "
        f"{', '.join(f'{n} {k}' for k, n in counts.items() if n)} keys (first: {first}); a command-line flag "
        "changed the architecture its config pins"
    )
    if override:
        log("WARNING: " + text + " (--override_ckpt_config true)")
        return
    raise RuntimeError(text + ". --override_ckpt_config true runs it anyway.")
