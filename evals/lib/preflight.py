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

"""Pre-run checks of a card, on a CPU node, against this checkout's configs/ and nucleo/:
  weights  the card's file has the card's sha256, its nucleo_meta step / ema equal the card's, and the fleet path
           (<ckpt_dir>/<model_name>.pt) is the same file (a fleet card: every member's release file has the card's
           sha256);
  strict   each runner path's model, built from the card's flags and the file's embedded config, loads the weights with
           0 missing / unexpected / shape-mismatched keys;
  inference_settings  the per-checkpoint inference keys (INFERENCE_KEYS) each runner path resolves equal the release
           config of the same weights, where one exists (release_configs: a sidecar beside the card's file or one
           whose release file has the card's sha256).
The fleet path's flags are fleet_predict.py's predict_rna_cmd(), then the spec's extra_args (last wins).

    python -m evals.lib.preflight <card.yaml> <eval> <out.json>      exit 0 = every check passed
"""

import gc
import json
import shlex
import sys
from pathlib import Path

import yaml

from evals.lib.util import REPO, repo_path, sha256_file

# Inference-only settings that differ per checkpoint: the evals path takes them from the card's flags or the defaults,
# and they must equal the release config of the same weights.
INFERENCE_KEYS = ("data.split_identical_entities", "data.merge_single_protein_paired_msa")
RELEASE_DIR = "release_data/checkpoints"
SIDECAR_SUFFIX = ".nucleo_config.yaml"  # scripts/ckpt_config_flags.sidecar_path


def release_configs(card):
    """{sidecar path: its flags} of the release checkpoint configs of the card's weights: the sidecar beside the card's
    weights file or its fleet path (as given and resolved), and the sidecar of every file that a SHA256SUMS of
    release_data/checkpoints lists with the card's sha256 (release files are copies, so paths alone miss them), or of a
    symlink beside one of those files that resolves to it."""
    pts = {card.weights, card.fleet_weights()}
    pts |= {Path(p).resolve() for p in pts}
    root = repo_path(RELEASE_DIR)
    for sums in sorted(set(root.glob("*/SHA256SUMS*")) | set(root.glob("*/*/SHA256SUMS*"))):
        for line in sums.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0] == card.sha256:
                pts.add(sums.parent / parts[1].lstrip("*"))
    same = {p.resolve() for p in pts if p.exists()}  # aliases: a symlink beside a matched file
    pts |= {f for d in {p.parent for p in pts} if d.is_dir() for f in d.glob("*.pt") if f.resolve() in same}
    out = {}
    for pt in sorted(pts, key=str):
        sc = Path(str(pt)[:-3] + SIDECAR_SUFFIX if str(pt).endswith(".pt") else str(pt) + SIDECAR_SUFFIX)
        if sc.exists() and str(sc) not in out:
            out[str(sc)] = (yaml.safe_load(sc.read_text()) or {}).get("flags", {})
    return out


def inference_settings(card, cfgs):
    """The INFERENCE_KEYS each runner path resolves (cfgs: {path kind: config}) against the release configs of the
    card's weights. A key the code does not define is not compared."""
    rel = release_configs(card)
    out = {
        "release_configs": {sc: {k: f.get(k) for k in INFERENCE_KEYS if k in f} for sc, f in rel.items()},
        "resolved": {},
        "mismatch": [],
    }
    for kind, cfg in cfgs.items():
        data = cfg.get("data") or {}
        got = {k: data.get(k.split(".", 1)[1]) for k in INFERENCE_KEYS}
        out["resolved"][kind] = got
        for sc, flags in rel.items():
            for k in INFERENCE_KEYS:
                if k in flags and got[k] is not None and bool(got[k]) != bool(flags[k]):
                    out["mismatch"].append(
                        f"{kind} path runs {k}={got[k]}, the release config of these weights ({sc}) says {flags[k]}: "
                        f"add `--{k} {str(bool(flags[k])).lower()}` to the card's fleet_member.extra_args (a new card id: "
                        "a stored run keeps its own record)"
                    )
    out["ok"] = not out["mismatch"]
    return out


FLEET_IO = ("--input_json_path", "--dump_dir", "--load_checkpoint_dir", "--seeds", "--sample_diffusion.N_sample")


def fleet_path_args(card):
    """predict_rna.py flags as fleet_predict.py builds them for the card's one-member spec: its own predict_rna_cmd()
    (the template switches depend on whether the checkpoint carries a config), without the I/O flags."""
    import fleet_predict as fp

    ckpt = fp.Checkpoint.from_dict(card.fleet_spec()["checkpoints"][0])
    cmd = fp.predict_rna_cmd(Path("<in>"), ckpt, Path("<out>"), "101", 5, False, postprocess_family="v1")[2:]
    out, i = [], 0
    while i < len(cmd):
        if cmd[i] in FLEET_IO:
            i += 2
            continue
        out.append(cmd[i])
        i += 1
    return out


def runner_args(args):
    """(args without --ckpt_config / --override_ckpt_config, their values): runner/ckpt_config.pop_runner_args on a copy."""
    rest, explicit, override, i = [], None, False, 0
    while i < len(args):
        if args[i] in ("--ckpt_config", "--override_ckpt_config") and i + 1 < len(args):
            explicit, override = (
                (args[i + 1], override) if args[i] == "--ckpt_config" else (explicit, args[i + 1].lower() == "true")
            )
            i += 2
            continue
        rest.append(args[i])
        i += 1
    return rest, explicit, override


def build_config(path_kind, args, weights=None):
    """The config each runner resolves (inference_rna.py main / predict_rna.py main), including the checkpoint's own
    config where the runner applies one (runner/ckpt_config.apply_checkpoint_config: command line over --ckpt_config over
    the checkpoint's embedded or sidecar config); predict_rna applies the config of the .pt it loads (`weights`)."""
    from ml_collections.config_dict import ConfigDict

    from configs.configs_base import configs as configs_base
    from configs.configs_data import data_configs
    from configs.configs_model_type import model_configs
    from nucleo.config import parse_configs

    args, explicit, override = runner_args(list(args))
    base = {**configs_base, "data": data_configs}
    if path_kind == "fleet":
        from configs.configs_inference_rna import inference_rna_configs

        base = {**base, **inference_rna_configs}
    cfg = parse_configs(base, arg_str=shlex.join(args), fill_required_with_null=True)
    if path_kind == "inference_rna" or cfg.model_name in model_configs:
        cfg.update(ConfigDict(model_configs[cfg.model_name]))
    from runner.ckpt_config import apply_checkpoint_config, cli_keys

    if path_kind == "inference_rna":
        pt = cfg.get("load_checkpoint_path") or cfg.get("load_ema_checkpoint_path") or None
    else:
        pt = str(weights) if weights else None
    apply_checkpoint_config(cfg, pt, explicit, override, keys=cli_keys(["preflight"] + args), log=lambda *a, **k: None)
    return cfg


def load_state(path):
    import torch

    sd = torch.load(path, map_location="cpu", mmap=True, weights_only=False)["model"]
    return {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}


def strict_load(cfg, weights, exceptions=()):
    """0 missing / unexpected / shape-mismatched keys; with a card's load_strict_exceptions, 0 missing and the dropped
    (unexpected + shape-mismatched) keys exactly the listed ones."""
    from nucleo.model.nucleo import Nucleo

    own = Nucleo(cfg).state_dict()
    sd = load_state(weights)
    res = {
        "weights": str(weights),
        "n_param_M": round(sum(v.numel() for v in own.values()) / 1e6, 1),
        "missing": sorted(k for k in own if k not in sd),
        "unexpected": sorted(k for k in sd if k not in own),
        "shape": sorted(k for k in sd if k in own and own[k].shape != sd[k].shape),
    }
    dropped = sorted(res["unexpected"] + res["shape"])
    res["ok"] = not res["missing"] and dropped == sorted(exceptions)
    if exceptions:
        res["allowed_dropped"] = sorted(exceptions)
    del own, sd
    gc.collect()
    return res


def meta(weights):
    """The release file's nucleo_meta (mmap; the weights are not read)."""
    import torch

    ck = torch.load(weights, map_location="cpu", mmap=True, weights_only=False)
    return dict(ck.get("nucleo_meta") or {}) if isinstance(ck, dict) else {}


def run_fleet(card, eval_name):
    """The preflight record of a fleet card: every member's weights against their pinned sha256."""
    from evals.scoring.fleet import weights_ok

    bad = weights_ok(card)
    return {
        "card": card.id,
        "eval": eval_name,
        "members": sorted(card.raw["members"]),
        "weights": {"problems": [f"{m}: {why}" for m, why in bad], "ok": not bad},
        "ok": not bad,
    }


def run(card, protocol, eval_name):
    """The preflight record of a card: weights and their metadata, strict load under both runners, the resolved
    inference settings against the release configs, and the eval's inputs."""
    if card.kind == "fleet":
        return run_fleet(card, eval_name)
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    _, part = protocol.part(eval_name)
    cfg = protocol.eval(eval_name)
    w = card.weights
    fw = card.fleet_weights().resolve()
    m = meta(w)
    out = {
        "card": card.id,
        "eval": eval_name,
        "weights": {
            "path": str(w),
            "sha256": sha256_file(w),
            "card_sha256": card.sha256,
            "meta_step": m.get("step"),
            "card_step": card.step,
            "meta_ema": m.get("ema"),
            "card_ema": card.raw["ema"],
            "fleet_path": str(fw),
            "same_file": fw == w.resolve(),
        },
    }
    out["weights"]["ok"] = (
        out["weights"]["sha256"] == card.sha256
        and m.get("step") == card.step
        and m.get("ema") == card.raw["ema"]
        and out["weights"]["same_file"]
    )
    paths = {
        "inference_rna": (
            card.inference_rna_args(protocol, part, 101, "preflight", "/dev/null", card.template_source(cfg)),
            w,
        ),
        "fleet": (fleet_path_args(card), card.fleet_weights()),
    }
    cfgs = {}
    for kind, (args, weights) in paths.items():
        c = cfgs[kind] = build_config(kind, args, weights)
        out[kind] = {"args": args, "strict": strict_load(c, weights, card.strict_exceptions)}
    out["inference_settings"] = inference_settings(card, cfgs)
    out["ok"] = bool(
        out["weights"]["ok"] and all(out[k]["strict"]["ok"] for k in paths) and out["inference_settings"]["ok"]
    )
    return out


def main(argv):
    """argv: card path, eval name, output JSON path. Writes the preflight record and returns 1 when it fails."""
    from evals.lib.card import load
    from evals.lib.protocol import Protocol

    card, protocol = load(argv[0]), Protocol()
    out = run(card, protocol, argv[1])
    Path(argv[2]).parent.mkdir(parents=True, exist_ok=True)
    Path(argv[2]).write_text(json.dumps(out, indent=1, default=str) + "\n")
    if card.kind == "fleet":
        print("weights:", out["weights"])
        print("PREFLIGHT OK" if out["ok"] else "PREFLIGHT FAILED")
        return 0 if out["ok"] else 1
    for k in ("inference_rna", "fleet"):
        s = out[k]["strict"]
        print(
            f"{k}: {s['n_param_M']}M | missing {len(s['missing'])} | unexpected {len(s['unexpected'])} | "
            f"shape {len(s['shape'])}"
        )
    st = out["inference_settings"]
    print(
        "inference settings:", st["resolved"], "| release configs:", st["release_configs"] or "none for these weights"
    )
    for m in st["mismatch"]:
        print("   ", m)
    print("weights:", out["weights"])
    print("PREFLIGHT OK" if out["ok"] else "PREFLIGHT FAILED")
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
