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

"""Every runner's checkpoint load reports missing / unexpected keys and warns about checkpoint weights it does not use.

A checkpoint loaded without its architecture flags (e.g. without --model.contact_map_module.enable true) must not
leave a module unused in silence. Loads nucleo_post_casp.pt (the release file) on CPU through the four load sites,
predict_rna.load_checkpoint, inference_rna (try_load_checkpoint, load_checkpoint_pair) and
train_rna.try_load_checkpoint (mmap; bare runner instances): (A) its own flags, load_strict true: report missing=0,
unexpected=0, no WARNING; (B) without the contact module, load_strict false: a WARNING naming contact_map_module, then
the load guard (runner/ckpt_config.py) refuses; (B') as B with --override_ckpt_config true: the guard only warns;
(C) as B with load_strict true: still raises; (D) own flags but a template embedder of 3 blocks (set on the config),
load_strict false: the prediction sites refuse (a release file must load exactly,
runner/ckpt_config.guard_release_load), training does not.
Run (on LSF, CPU): PYTHONPATH=. python tests/test_checkpoint_load_report.py
"""

import os
import sys

R = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CKPT_DIR = os.path.join(R, "release_data/checkpoints")
CKPT = os.path.join(CKPT_DIR, "nucleo_post_casp.pt")
# fleet_specs/nucleo_post_casp.yaml extra_args, no --load_strict.
FLAGS = (
    "--model.contact_map_module.enable true "
    "--model.template_embedder.empty_returns_zero true "
    "--data.chemical_mapping.enable_1D true --data.chemical_mapping.enable_2D true --data.template.enable_1D true "
    "--data.template.enable_2D true"
)
NO_CONTACT = FLAGS.replace("--model.contact_map_module.enable true", "--model.contact_map_module.enable false")
# The inference_rna.py base options of an eval.
EVAL_BASE = (
    "--model_name protenix_base_default_v1.0.0 --data.msa.enable true --data.msa.enable_rna_msa true "
    "--data.template.enable_3D true --data.template.enable_contact true "
    "--data.template.atom_template_inject_mode input --data.chemical_mapping.enable_1D false "
    "--data.chemical_mapping.enable_2D false"
)


def _predict_configs(flags, strict):
    from configs.configs_base import configs as configs_base
    from configs.configs_data import data_configs
    from configs.configs_inference_rna import inference_rna_configs
    from nucleo.config import parse_configs

    return parse_configs(
        {**configs_base, "data": data_configs, **inference_rna_configs},
        arg_str=f"--model_name nucleo_post_casp --load_checkpoint_dir {CKPT_DIR} {flags} "
        f"--load_strict {str(strict).lower()}",
        fill_required_with_null=True,
    )


def _eval_configs(flags, strict):
    from ml_collections.config_dict import ConfigDict

    from configs.configs_base import configs as configs_base
    from configs.configs_data import data_configs
    from configs.configs_model_type import model_configs
    from nucleo.config import parse_configs

    cfg = parse_configs(
        {**configs_base, "data": data_configs}, arg_str=f"{EVAL_BASE} {flags}", fill_required_with_null=True
    )
    cfg.update(ConfigDict(model_configs[cfg.model_name]))
    cfg.load_strict = strict
    cfg.load_checkpoint_path = CKPT
    cfg.load_ema_checkpoint_path = ""
    cfg.load_params_only = True
    return cfg


def _sites(pcfg, ecfg):
    """{site: callable(msgs)} running each runner's own load code on a bare instance (no data, no dumper)."""
    import torch

    from nucleo.model.nucleo import Nucleo
    from runner.inference_rna import AF3RNAInference
    from runner.predict_rna import NucleoInferenceRunner
    from runner.train_rna import AF3Trainer

    cpu = torch.device("cpu")
    pmodel, emodel = Nucleo(pcfg), Nucleo(ecfg)

    def bare(cls, cfg, model, msgs):
        r = cls.__new__(cls)
        r.configs, r.model, r.device, r.use_ddp = cfg, model, cpu, False
        r.step, r.iters_to_accumulate, r.print = 0, 1, msgs.append
        return r

    return {
        "predict_rna.load_checkpoint": lambda m: bare(NucleoInferenceRunner, pcfg, pmodel, m).load_checkpoint(),
        "inference_rna.try_load_checkpoint": lambda m: bare(AF3RNAInference, ecfg, emodel, m).try_load_checkpoint(),
        "inference_rna.load_checkpoint_pair": lambda m: bare(AF3RNAInference, ecfg, emodel, m).load_checkpoint_pair(
            CKPT
        ),
        "train_rna.try_load_checkpoint": lambda m: bare(AF3Trainer, ecfg, emodel, m).try_load_checkpoint(),
    }


def _run(sites):
    out = {}
    for name, fn in sites.items():
        msgs = []
        try:
            fn(msgs)
            err = None
        except RuntimeError as e:
            err = str(e).splitlines()[0]
        out[name] = ([m for m in msgs if m.startswith("Checkpoint load:") or m.startswith("WARNING")], err)
        print(f"  {name}: raised={err!r}\n    " + "\n    ".join(out[name][0] or ["(no load report)"]))
        sys.stdout.flush()
    return out


def test_load_report():
    if not os.path.isfile(CKPT):
        print(f"SKIP test_load_report: {CKPT} not found")
        return
    import torch

    from runner import ckpt_config

    _load, override = torch.load, ckpt_config.RUN_ARGS.get("override_ckpt_config")
    torch.load = lambda f, map_location=None, **kw: _load(f, map_location=map_location, mmap=True, **kw)
    try:
        _check_load_report()
    finally:  # module state: later tests in the same pytest process must get the real torch.load
        torch.load = _load
        ckpt_config.RUN_ARGS["override_ckpt_config"] = override


def _check_load_report():
    from runner import ckpt_config

    print("(A) own flags, load_strict true")
    a = _run(_sites(_predict_configs(FLAGS, True), _eval_configs(FLAGS, True)))
    print("(B) without the contact module, load_strict false")
    pcfg, ecfg = _predict_configs(NO_CONTACT, False), _eval_configs(NO_CONTACT, False)
    sites = _sites(pcfg, ecfg)
    b = _run(sites)
    print("(B') as B, --override_ckpt_config true")
    ckpt_config.RUN_ARGS["override_ckpt_config"] = True
    b2 = _run(sites)
    ckpt_config.RUN_ARGS["override_ckpt_config"] = False
    print("(C) without the contact module, load_strict true")
    pcfg.load_strict = ecfg.load_strict = True
    c = _run(sites)

    for name, (lines, err) in a.items():
        assert err is None, f"(A) {name}: {err}"
        assert lines == ["Checkpoint load: missing=0, unexpected=0"], f"(A) {name}: {lines}"
    for name, (lines, err) in b.items():
        assert err is not None and "contact_map_module" in err and "override_ckpt_config" in err, f"(B) {name}: {err}"
        assert lines and lines[0].startswith("Checkpoint load: missing=") and "unexpected=0" not in lines[0], lines
        assert any(x.startswith("WARNING") and "contact_map_module" in x for x in lines), f"(B) {name}: {lines}"
    for name, (lines, err) in b2.items():
        assert err is None, f"(B') {name}: {err}"
        assert any(x.startswith("WARNING: Checkpoint load") and "contact_map_module" in x for x in lines), lines
    for name, (lines, err) in c.items():
        assert err is not None and "Error(s) in loading state_dict" in err, f"(C) {name}: did not raise ({lines})"
    print("(D) own flags, a template embedder of 3 blocks, load_strict false")
    pcfg, ecfg = _predict_configs(FLAGS, False), _eval_configs(FLAGS, False)
    pcfg.model.template_embedder.n_blocks = ecfg.model.template_embedder.n_blocks = 3  # no flag sets the depth
    d = _run(_sites(pcfg, ecfg))
    for name, (lines, err) in d.items():
        if name.startswith("train_rna"):
            assert err is None, f"(D) {name}: {err}"
        else:
            assert err is not None and "release file must load exactly" in err, f"(D) {name}: {err} ({lines})"


if __name__ == "__main__":
    test_load_report()
    print("OK")
