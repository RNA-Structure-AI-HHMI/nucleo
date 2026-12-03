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

"""inference_rna.py builds every eval template featurizer in inference mode (top-K templates, no RNG).

A featurizer built without inference_mode gives training-style templates at eval: a random 1..K per chain in random
slot order, which changes with the seed. Checks: (1) source: a template featurizer that runner/inference_rna.py
constructs itself passes inference_mode=True, directly or in the dict it is splatted from (the runner builds its eval
cells through dataloader_rna._build_complex_dataset(mode="test"), so the check finds no construction site today and
guards against a new one); (2) real data: AF3RNAInference.init_data() on a bare instance (no model) gives every
affected set a featurizer in inference mode, and per item (random / np / torch seeded to seed_base + item index) the
token-template features are identical for seed_base 1000 vs 2000 and every feature is identical for PYTHONHASHSEED
1 vs 2 (child processes). Atom-template keys are left out of the seed_base check.
Run (on LSF, a few minutes): PYTHONPATH=. python tests/test_inference_eval_mode.py
"""

import ast
import hashlib
import importlib.util
import json
import os
import random
import subprocess
import sys
import tempfile

from configs.configs_data import DATA_ROOT_DIR as D

FEATURIZERS = {"PerChainTemplateFeaturizer", "build_template_featurizer"}
# The real-data check runs on the validation cells inference_rna builds (one cell each).
AFFECTED = ["eval_internal", "eval_external"]
SEED_FREE_EXCLUDE = ("atom_template",)


def _inference_rna_path():
    """runner/inference_rna.py of the tree on PYTHONPATH (else the repo this file sits in)."""
    for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) + [os.path.join(os.path.dirname(__file__), "..")]:
        f = os.path.join(p, "runner", "inference_rna.py")
        if p and os.path.isfile(f):
            return os.path.abspath(f)
    raise FileNotFoundError("runner/inference_rna.py")


def _is_true(node):
    return isinstance(node, ast.Constant) and node.value is True


def test_source_every_featurizer_in_inference_mode():
    tree = ast.parse(open(_inference_rna_path()).read())
    dict_assigns = {}  # name -> [ast.Call dict(...) / ast.Dict] assigned to it
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, (ast.Call, ast.Dict)):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    dict_assigns.setdefault(t.id, []).append(node.value)
        if isinstance(node, ast.Assign):  # no later kwargs["inference_mode"] = ... override
            for t in node.targets:
                if (
                    isinstance(t, ast.Subscript)
                    and isinstance(t.slice, ast.Constant)
                    and t.slice.value == "inference_mode"
                ):
                    assert _is_true(node.value), f"line {node.lineno}: inference_mode overridden"

    def dict_sets_true(v):
        if isinstance(v, ast.Call) and getattr(v.func, "id", None) == "dict":
            return any(k.arg == "inference_mode" and _is_true(k.value) for k in v.keywords)
        if isinstance(v, ast.Dict):
            return any(
                isinstance(k, ast.Constant) and k.value == "inference_mode" and _is_true(x)
                for k, x in zip(v.keys, v.values)
            )
        return False

    bad = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
        if name not in FEATURIZERS:
            continue
        kw = {k.arg: k.value for k in node.keywords if k.arg}
        if "inference_mode" in kw:
            ok = _is_true(kw["inference_mode"])
        else:
            splats = [k.value.id for k in node.keywords if k.arg is None and isinstance(k.value, ast.Name)]
            ok = bool(splats) and all(
                dict_assigns.get(s) and all(dict_sets_true(v) for v in dict_assigns[s]) for s in splats
            )
        if not ok:
            bad.append(f"line {node.lineno}: {name}(...) without inference_mode=True")
    # every eval cell is built by dataloader_rna._build_complex_dataset, which passes inference_mode for test sets
    assert not bad, "\n".join(bad)


def _child(seed_base, out_path, base_dir):
    """init_data() on a bare AF3RNAInference for AFFECTED; write per-item key hashes as JSON."""
    sys.argv = [
        "x",
        "--project",
        "p",
        "--run_name",
        "r",
        "--base_dir",
        base_dir,
        "--eval_interval",
        "1",
        "--log_interval",
        "1",
        "--max_steps",
        "1",
        "--model_name",
        "protenix_base_default_v1.0.0",
        "--data.num_dl_workers",
        "0",
        "--data.train_sets",
        "train_pdb",
        "--data.train_sampler.train_sample_weights",
        "1",
        "--data.test_sets",
        ",".join(AFFECTED),
        "--data.msa.enable",
        "true",
        "--data.msa.enable_rna_msa",
        "true",
        "--data.template.enable_3D",
        "true",
        "--data.chemical_mapping.enable_1D",
        "false",
        "--data.chemical_mapping.enable_2D",
        "false",
    ]
    import numpy as np
    import torch
    from ml_collections.config_dict import ConfigDict

    from configs.configs_base import configs as configs_base
    from configs.configs_data import data_configs
    from configs.configs_model_type import model_configs
    from nucleo.config import parse_configs, parse_sys_args
    import nucleo.data.per_chain_template_featurizer as tfm

    configs = parse_configs({**configs_base, **{"data": data_configs}}, parse_sys_args())
    configs.update(ConfigDict(model_configs[configs.model_name]))
    sel = []
    orig_sel = tfm.PerChainTemplateFeaturizer._select_templates

    def spy(self, templates):
        sel.append(len(templates))
        return orig_sel(self, templates)

    tfm.PerChainTemplateFeaturizer._select_templates = spy
    spec = importlib.util.spec_from_file_location("inference_rna_under_test", _inference_rna_path())
    inf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(inf)
    runner = inf.AF3RNAInference.__new__(inf.AF3RNAInference)
    runner.configs = configs
    runner.print = lambda m: None
    runner.init_data()

    def hx(x):
        h = hashlib.sha256()

        def feed(y):
            if isinstance(y, dict):
                for k in sorted(y, key=str):
                    h.update(repr(k).encode())
                    feed(y[k])
            elif isinstance(y, (list, tuple)):
                h.update(f"[{len(y)}".encode())
                for z in y:
                    feed(z)
            elif isinstance(y, torch.Tensor):
                t = y.detach().cpu().contiguous()
                h.update(f"T{t.dtype}{tuple(t.shape)}".encode())
                h.update((t.view(torch.int16) if t.dtype == torch.bfloat16 else t).numpy().tobytes())
            elif isinstance(y, np.ndarray):
                h.update(f"A{y.dtype}{y.shape}".encode())
                h.update(repr(y.tolist()).encode() if y.dtype == object else np.ascontiguousarray(y).tobytes())
            elif isinstance(y, (str, int, float, bool, type(None), np.generic)):
                h.update(f"S{type(y).__name__}:{y!r}".encode())
            else:  # AtomArray / TokenArray returned alongside the features
                h.update(f"O{type(y).__name__}".encode())

        feed(x)
        return h.hexdigest()[:16]

    out = {"modes": {}, "items": []}
    for name in sorted(runner.test_dls):
        dl = runner.test_dls[name]
        ds = dl.dataset
        while hasattr(ds, "dataset") and not hasattr(ds, "base_dataset"):
            ds = ds.dataset
        f = getattr(getattr(ds, "base_dataset", ds), "template_featurizer", None)
        subs = [x for _, x in f.featurizers] if hasattr(f, "featurizers") else ([f] if f is not None else [])
        out["modes"][name] = [bool(x.inference_mode) for x in subs]
        it = iter(dl)
        for i in range(len(dl)):
            s = seed_base + i
            random.seed(s)
            np.random.seed(s)
            torch.manual_seed(s)
            sel.clear()
            item = next(it)
            d = item if isinstance(item, dict) else next(x for x in item if isinstance(x, dict))
            feats = d.get("input_feature_dict") or {}
            out["items"].append(
                {
                    "set": name,
                    "i": i,
                    "all": {str(k): hx(d[k]) for k in sorted(d, key=str)},
                    "feat": {str(k): hx(feats[k]) for k in sorted(feats, key=str)},
                    "max_candidates": max(sel, default=0),
                }
            )
    with open(out_path, "w") as fh:
        json.dump(out, fh)


def _run_children(runs):
    """runs: {label: (PYTHONHASHSEED, seed_base)} -> {label: child JSON}, children in parallel."""
    tmp = tempfile.mkdtemp(prefix="test_inference_eval_mode_")
    procs = {}
    for label, (hs, sb) in runs.items():
        # the child imports configs: append the repo this file sits in (pytest's sys.path is not inherited)
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        env = dict(
            os.environ,
            PYTHONHASHSEED=hs,
            PYTHONPATH=os.pathsep.join(p for p in (os.environ.get("PYTHONPATH"), root) if p),
        )
        procs[label] = subprocess.Popen(
            [
                sys.executable,
                os.path.abspath(__file__),
                "--child",
                str(sb),
                os.path.join(tmp, f"{label}.json"),
                os.path.join(tmp, f"{label}_base"),
            ],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
    res = {}
    for label, p in procs.items():
        _, err = p.communicate()
        assert p.returncode == 0, f"child {label} failed:\n{err[-3000:]}"
        res[label] = json.load(open(os.path.join(tmp, f"{label}.json")))
    return res


def test_eval_features_deterministic_real_data():
    if not os.path.isdir(D):
        print(f"SKIP test_eval_features_deterministic_real_data: {D} not found")
        return
    res = _run_children({"h1_sb1000": ("1", 1000), "h2_sb1000": ("2", 1000), "h1_sb2000": ("1", 2000)})
    a, b, c = res["h1_sb1000"], res["h2_sb1000"], res["h1_sb2000"]
    assert sorted(a["modes"]) == sorted(AFFECTED), sorted(a["modes"])
    for name, modes in a["modes"].items():
        assert modes and all(modes), f"{name}: featurizer inference_mode {modes}"
    assert len(a["items"]) == len(b["items"]) == len(c["items"]) > 0
    # the check has teeth only if some chain had more candidates than one
    exposed = [x for x in a["items"] if x["max_candidates"] > 1]
    assert len(exposed) >= 5, f"only {len(exposed)} items with >1 candidate template on a chain"
    for x, y in zip(a["items"], b["items"]):
        assert (x["set"], x["i"]) == (y["set"], y["i"])
        assert x["all"] == y["all"], (x["set"], x["i"], [k for k in x["feat"] if x["feat"][k] != y["feat"].get(k)])
    for x, y in zip(a["items"], c["items"]):
        assert (x["set"], x["i"]) == (y["set"], y["i"])
        diff = [
            k
            for k in x["feat"]
            if ("template" in k or "contact" in k)
            and not any(e in k for e in SEED_FREE_EXCLUDE)
            and x["feat"][k] != y["feat"].get(k)
        ]
        assert not diff, f"{x['set']} item {x['i']}: {diff} change with seed_base"
    print(f"real data: {len(a['items'])} items in {len(a['modes'])} sets, {len(exposed)} with >1 candidate template")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        _child(int(sys.argv[2]), sys.argv[3], sys.argv[4])
        sys.exit(0)
    test_source_every_featurizer_in_inference_mode()
    test_eval_features_deterministic_real_data()
    print("OK")
