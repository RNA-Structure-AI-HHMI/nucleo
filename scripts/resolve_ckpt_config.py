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

"""Resolve the full inference config of a fleet-spec checkpoint exactly as fleet_predict.py runs it, and keep it as a
frozen record (fleet_specs/resolved/<spec>/<member>.yaml): the exact settings the checkpoint runs with.

The command is fleet_predict.predict_rna_cmd (the same list fleet_predict passes to predict_rna.py /
predict_with_chemmap.py), joined as predict_rna's parse_sys_args joins sys.argv, then resolved as predict_rna.py does:
configs_base + data + inference_rna_configs, parse_configs, the model_configs override only when the model name is one,
then the checkpoint's own config (embedded, else sidecar) and an extra_args --ckpt_config, under the explicit
command line (runner/ckpt_config.apply_checkpoint_config).
Every setting is written, defaults included, so a later change of a default shows up. Left out: the per-dataset data
entries (training / test sets, not read by a JSON prediction), data.test_sets (it depends on which eval cells the
data root holds), the training run's overlap check, run-specific paths, and the GPU-dependent kernel switches
(predict_rna's update_gpu_compatible_configs and fleet_predict's CPU-only switch).
Paths are written as placeholders: <repo>/... under this checkout, <data_root>/... under the data root
(configs/configs_data.py DATA_ROOT_DIR), <local path> for any other absolute path.

    python scripts/resolve_ckpt_config.py write fleet_specs/nucleo_post_casp.yaml <out.yaml>    # freeze the record
    python scripts/resolve_ckpt_config.py check fleet_specs/nucleo_post_casp.yaml <out.yaml>    # exit 1 if current code differs
    python scripts/resolve_ckpt_config.py write fleet_specs/nucleo_casp_fleet.yaml <out.yaml> Distilled-2  # one member
    python scripts/resolve_ckpt_config.py training <out.yaml> <training config.yaml>         # model / template / chemmap
                                                                                             # settings that differ
Recipe values in the command: the evaluated recipe (15 seeds 101-115, 5 samples, no inference dropout, no postprocess).
"""

import hashlib
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
SEEDS = ",".join(str(s) for s in range(101, 116))
N_SAMPLE = 5
RUN_SPECIFIC = ("input_json_path", "dump_dir")
# training-only knobs
TRAIN_ONLY = (
    "dropout",
    "leak_",
    "contact_regimes",
    "explicit_dropout",
    "blocks_per_ckpt",
    "train_",
    "_probability",
    "contact_dropout",
    "max_slot_atoms",
    "min_slot_atoms",
    "threshold",
    "K_pad",
    "noise",
)


def flat(d, p=""):
    """A nested dict as one level with dotted keys ("model.N_cycle")."""
    o = {}
    for k, v in d.items():
        q = f"{p}.{k}" if p else k
        if isinstance(v, dict):
            o.update(flat(v, q))
        else:
            o[q] = v
    return o


def placeholder(v, data_root):
    """A path value with this checkout and the data root replaced by placeholders (other values unchanged)."""
    if not isinstance(v, str) or not v.startswith("/"):
        return v
    for root, name in ((str(REPO), "<repo>"), (data_root, "<data_root>")):
        if root and (v == root or v.startswith(root.rstrip("/") + "/")):
            return name + v[len(root.rstrip("/")) :]
    return "<local path>"


def resolve(spec, member=None):
    """(the command's argument list, {setting: value}) of one spec member."""
    sys.argv = ["x"]
    from ml_collections.config_dict import ConfigDict
    from configs.configs_base import configs as configs_base
    from configs.configs_data import data_configs
    from configs.configs_inference_rna import inference_rna_configs
    from configs.configs_model_type import model_configs
    from nucleo.config import parse_configs
    import fleet_predict as fp

    ckpts = fp.load_fleet_spec(Path(spec))
    ckpt = next(c for c in ckpts if member in (None, c.id))
    cmd = fp.predict_rna_cmd(Path("<input.json>"), ckpt, Path("<dump_dir>"), SEEDS, N_SAMPLE, False)[2:]
    prof = None  # predict_rna pops --ckpt_config before parsing (runner/ckpt_config.pop_runner_args)
    if "--ckpt_config" in cmd:
        i = cmd.index("--ckpt_config")
        prof = str(REPO / cmd[i + 1]) if not Path(cmd[i + 1]).is_absolute() else cmd[i + 1]
        del cmd[i : i + 2]
    arg_str = "".join(f"{k} {v} " for k, v in zip(cmd[::2], cmd[1::2]))
    cfg = parse_configs(
        {**configs_base, "data": data_configs, **inference_rna_configs}, arg_str=arg_str, fill_required_with_null=True
    )
    if cfg.model_name in model_configs:
        cfg.update(ConfigDict(model_configs[cfg.model_name]))
    # the checkpoint's own config and an extra_args --ckpt_config, as predict_rna applies them: under the command line
    from runner.ckpt_config import apply_checkpoint_config

    apply_checkpoint_config(
        cfg,
        str(Path(ckpt.ckpt_dir) / f"{ckpt.model_name}.pt"),
        explicit=prof,
        keys={k[2:] for k in cmd[::2]},
        log=lambda *a: None,
    )
    sets = {k for k, v in data_configs.items() if isinstance(v, dict) and "base_info" in v}
    out = {}
    for k, v in flat(cfg.to_dict()).items():
        parts = k.split(".")
        if parts[0] == "data" and len(parts) > 1 and parts[1] in sets:
            continue
        out[k] = "<run-specific>" if parts[-1] in RUN_SPECIFIC else (list(v) if isinstance(v, tuple) else v)
    return cmd, out


def record(out):
    """The settings as a record stores them: the training run's overlap check and data.test_sets (read from the data
    root at import) left out, paths as placeholders."""
    import configs.configs_data as cd

    data_root = getattr(cd, "DATA_ROOT_DIR", "")
    return {
        k: placeholder(v, data_root)
        for k, v in out.items()
        if not k.startswith("data.overlap_check") and k != "data.test_sets"
    }


def write(spec, dst, member=None):
    """Resolve `spec` (one `member`, or the first) and write every setting to `dst` as a sorted YAML record with
    a header naming the spec's sha256 and the command.
    """
    cmd, out = resolve(spec, member)
    out = record(out)
    sha = hashlib.sha256(Path(spec).read_bytes()).hexdigest()
    m = f" {member}" if member else ""
    head = (
        f"# Resolved inference config of {spec}{m} (sha256 {sha}), written by scripts/resolve_ckpt_config.py.\n"
        f"# Every setting, defaults included; check: python scripts/resolve_ckpt_config.py check {spec} {dst}{m}\n"
        f"# command arguments (fleet_predict.predict_rna_cmd): {' '.join(cmd)}\n"
    )
    Path(dst).write_text(head + yaml.safe_dump(dict(sorted(out.items())), sort_keys=False, width=1000))
    print(f"{len(out)} settings -> {dst}")


def check(spec, ref, member=None):
    """Exit 1 when a forward-pass / featurization setting (scripts/ckpt_config_flags.select) differs from the record;
    other differences (training-only knobs, test sets, paths) are listed but do not fail."""
    from scripts.ckpt_config_flags import select

    _, out = resolve(spec, member)
    out = record(out)
    old = yaml.safe_load(Path(ref).read_text())
    diff = sorted(k for k in set(out) | set(old) if repr(out.get(k)) != repr(old.get(k)))
    keys = set(select(out)) | set(select(old))
    for k in diff:
        print(
            f"  {'FAIL' if k in keys else 'info'} {k}: recorded {old.get(k, '<absent>')!r} -> now {out.get(k, '<absent>')!r}"
        )
    bad = [k for k in diff if k in keys]
    print(f"{len(bad)} forward-pass settings differ from {ref} ({len(diff) - len(bad)} other differences)")
    return 1 if bad else 0


def training(ref, train_yaml):
    """Print the model, template and chemical-mapping settings of a training config that differ from the
    resolved inference record `ref`, the training-only knobs apart.
    """
    inf, tr = yaml.safe_load(Path(ref).read_text()), flat(yaml.safe_load(Path(train_yaml).read_text()))
    keys = [k for k in tr if k.startswith(("model.", "data.template.", "data.chemical_mapping.")) and k in inf]
    diff = [k for k in keys if repr(tr[k]) != repr(inf[k])]
    real = [k for k in diff if not any(s in k for s in TRAIN_ONLY)]
    print(
        f"{len(keys)} shared model / template / chemmap settings; {len(real)} differ outside the training-only knobs:"
    )
    for k in real:
        print(f"  {k}: trained {tr[k]!r} -> inference {inf[k]!r}")
    print(f"training-only knobs that differ ({len(diff) - len(real)}): " + ", ".join(k for k in diff if k not in real))
    return 1 if real else 0


if __name__ == "__main__":
    if len(sys.argv) < 4 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        sys.exit(0 if sys.argv[1:2] in (["-h"], ["--help"]) else 2)
    mode, a, b = sys.argv[1:4]
    m = sys.argv[4] if len(sys.argv) > 4 else None
    sys.exit(
        {"write": lambda: write(a, b, m) or 0, "check": lambda: check(a, b, m), "training": lambda: training(a, b)}[
            mode
        ]()
    )
