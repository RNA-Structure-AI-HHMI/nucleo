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

"""runner/ckpt_config.py: a checkpoint's config (embedded / sidecar / --ckpt_config) fills every flag the command line leaves
unset, an architecture key that conflicts with the command line is refused unless --override_ckpt_config true, and the
load guard refuses weights for an unbuilt conditioning module or a built one with no weights.
Run: PYTHONPATH=. python tests/test_ckpt_config_runtime.py   (CPU, seconds)
"""

import os
import sys
import tempfile
import traceback

import torch
import yaml
from ml_collections.config_dict import ConfigDict

from runner.ckpt_config import apply_checkpoint_config, cli_keys, guard_load, guard_release_load, pop_runner_args


def _cfg():
    return ConfigDict(
        {
            "model_name": "protenix_base_default_v1.0.0",
            "model": {
                "N_cycle": 10,
                "contact_map_module": {"enable": True},
                "template_embedder": {"empty_returns_zero": True},
            },
            "data": {"global_allowed_mol_types": ["rna", "dna", "protein"]},
        }
    )


DOC = {
    "version": 2,
    "source": "test",
    "flags": {
        "model_name": "protenix_base_default_v1.0.0",
        "model.contact_map_module.enable": False,
        "model.template_embedder.empty_returns_zero": False,
        "data.global_allowed_mol_types": ["rna"],
    },
}


def _pt(tmp, embedded=None, sidecar=None):
    pt = os.path.join(tmp, "ckpt.pt")
    torch.save({"model": {"w": torch.zeros(1)}, **({"nucleo_config": embedded} if embedded else {})}, pt)
    if sidecar:
        with open(os.path.join(tmp, "ckpt.nucleo_config.yaml"), "w") as f:
            yaml.safe_dump(sidecar, f)
    return pt


def test_args():
    argv = ["x", "--seeds", "101", "--ckpt_config", "p.yaml", "--model.N_cycle", "4", "--override_ckpt_config", "true"]
    from runner import ckpt_config as cc

    assert pop_runner_args(argv) == ("p.yaml", True) and argv == ["x", "--seeds", "101", "--model.N_cycle", "4"]
    cc.RUN_ARGS.update(ckpt_config=None, override_ckpt_config=False)
    assert cli_keys(argv) == {"seeds", "model.N_cycle"}


def test_sidecar_fills_unset_flags():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _cfg()
        apply_checkpoint_config(cfg, _pt(tmp, sidecar=DOC), keys=set(), log=lambda m: None)
        assert cfg.model.contact_map_module.enable is False and cfg.model.template_embedder.empty_returns_zero is False
        assert list(cfg.data.global_allowed_mol_types) == ["rna"]


def test_embedded_wins_over_sidecar_and_cli_wins_on_featurization():
    with tempfile.TemporaryDirectory() as tmp:
        emb = {**DOC, "flags": {**DOC["flags"], "data.global_allowed_mol_types": ["dna"]}}
        cfg = _cfg()
        cfg.data.global_allowed_mol_types = ["protein"]
        apply_checkpoint_config(
            cfg,
            _pt(tmp, embedded=emb, sidecar=DOC),
            keys={"data.global_allowed_mol_types"},
            log=lambda m: None,
        )
        assert list(cfg.data.global_allowed_mol_types) == ["protein"]  # explicit CLI wins
        assert cfg.model.contact_map_module.enable is False  # from the embedded config


def test_arch_conflict_refused_unless_override():
    with tempfile.TemporaryDirectory() as tmp:
        pt = _pt(tmp, sidecar=DOC)
        try:
            apply_checkpoint_config(_cfg(), pt, keys={"model.contact_map_module.enable"}, log=lambda m: None)
            raise AssertionError("expected a refusal")
        except ValueError as e:
            assert "override_ckpt_config" in str(e)
        cfg = _cfg()
        apply_checkpoint_config(cfg, pt, override=True, keys={"model.contact_map_module.enable"}, log=lambda m: None)
        assert cfg.model.contact_map_module.enable is True


def test_explicit_profile_and_no_config_warning():
    with tempfile.TemporaryDirectory() as tmp:
        prof = os.path.join(tmp, "profile.yaml")
        with open(prof, "w") as f:
            yaml.safe_dump(DOC, f)
        cfg, logs = _cfg(), []
        apply_checkpoint_config(cfg, _pt(tmp), explicit=prof, keys=set(), log=logs.append)
        assert cfg.model.contact_map_module.enable is False and "--ckpt_config" in logs[0]
        logs.clear()
        os.remove(os.path.join(tmp, "ckpt.pt"))
        assert apply_checkpoint_config(_cfg(), _pt(tmp), keys=set(), log=logs.append) is None
        assert "carries no config" in logs[0]


def test_unknown_key_refused():
    # a config written by another version of the code: a leaf or a whole section this code does not have
    for key in ("model.template_embedder.version", "model.constraint_embedder.enable", "use_template"):
        with tempfile.TemporaryDirectory() as tmp:
            doc = {**DOC, "flags": {**DOC["flags"], key: "legacy"}}
            cfg = _cfg()
            before = cfg.to_dict()
            pt = _pt(tmp, sidecar=doc)
            try:
                apply_checkpoint_config(cfg, pt, keys=set(), log=lambda m: None)
                raise AssertionError("expected a refusal")
            except ValueError as e:
                assert key in str(e) and "ckpt.pt" in str(e) and "does not have" in str(e), str(e)
            assert cfg.to_dict() == before  # nothing applied, no key created
            try:  # on the command line or not, and with the override: still refused
                apply_checkpoint_config(cfg, pt, override=True, keys={key}, log=lambda m: None)
                raise AssertionError("expected a refusal")
            except ValueError as e:
                assert key in str(e)


def test_unknown_key_refused_in_training():
    # arch_only (train_rna.py) takes the architecture keys only, but the whole config is checked first: a key outside
    # the architecture keys that this code does not have is refused there too, embedded or sidecar
    for key in ("model.template_embedder.version", "data.template.enable_atom_template"):
        for where in ("sidecar", "embedded"):
            with tempfile.TemporaryDirectory() as tmp:
                doc = {**DOC, "flags": {**DOC["flags"], key: "legacy"}}
                cfg = _cfg()
                before = cfg.to_dict()
                pt = _pt(tmp, **{where: doc})
                try:
                    apply_checkpoint_config(cfg, pt, keys=set(), log=lambda m: None, arch_only=True)
                    raise AssertionError("expected a refusal")
                except ValueError as e:
                    assert key in str(e) and "ckpt.pt" in str(e) and "does not have" in str(e), str(e)
                assert cfg.to_dict() == before
    # a config of current keys: the architecture keys apply, the others stay the run's
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _cfg()
        apply_checkpoint_config(cfg, _pt(tmp, sidecar={**DOC, "flags": {**DOC["flags"], "use_msa": False}}), keys=set(),
                                log=lambda m: None, arch_only=True)
        assert cfg.model.contact_map_module.enable is False and "use_msa" not in cfg
        assert cfg.data.global_allowed_mol_types == ["rna", "dna", "protein"]


def test_predict_only_key_skipped_where_absent():
    # use_msa is a key of the prediction runner only: the eval and training runners skip it, the prediction runner
    # applies it
    with tempfile.TemporaryDirectory() as tmp:
        doc = {**DOC, "flags": {**DOC["flags"], "use_msa": False}}
        cfg = _cfg()
        apply_checkpoint_config(cfg, _pt(tmp, sidecar=doc), keys=set(), log=lambda m: None)
        assert "use_msa" not in cfg and cfg.model.contact_map_module.enable is False
        cfg = _cfg()
        cfg.use_msa = True
        apply_checkpoint_config(cfg, _pt(tmp, sidecar=doc), keys=set(), log=lambda m: None)
        assert cfg.use_msa is False


def test_model_name_not_compared():
    # inference_rna passes an architecture name for a file whose config records its fleet-spec stem
    with tempfile.TemporaryDirectory() as tmp:
        doc = {**DOC, "flags": {**DOC["flags"], "model_name": "nucleo_post_casp"}}
        cfg = _cfg()
        apply_checkpoint_config(cfg, _pt(tmp, sidecar=doc), keys={"model_name"}, log=lambda m: None)
        assert cfg.model_name == "protenix_base_default_v1.0.0" and cfg.model.contact_map_module.enable is False


def test_guard():
    model_keys = ["trunk.w", "contact_map_module.a", "contact_map_module.b"]
    guard_load(model_keys, [], [])
    guard_load(model_keys, ["contact_map_module.a"], [])  # partly missing: not this guard's case
    for missing, unexpected in (
        (["contact_map_module.a", "contact_map_module.b"], []),
        ([], ["module.atom_template_module.x"]),
    ):
        try:
            guard_load(model_keys, missing, unexpected)
            raise AssertionError("expected a refusal")
        except RuntimeError as e:
            assert "--override_ckpt_config" in str(e)
        logs = []
        guard_load(model_keys, missing, unexpected, override=True, log=logs.append)
        assert logs and logs[0].startswith("WARNING")
    logs = []  # training: a built module without weights starts fresh; weights for an unbuilt one still refuse
    guard_load(model_keys, ["contact_map_module.a", "contact_map_module.b"], [], log=logs.append, fresh_ok=True)
    assert "fresh initialisation" in logs[0]
    try:
        guard_load(model_keys, [], ["atom_template_module.x"], fresh_ok=True)
        raise AssertionError("expected a refusal")
    except RuntimeError:
        pass


def test_release_load_guard():
    """A release file (nucleo_meta) must load exactly on the prediction runners; other files are not checked here."""
    rel, other = {"model": {}, "nucleo_meta": {"step": 1}}, {"model": {}}
    guard_release_load(rel, [], [], [])
    guard_release_load(other, ["template_embedder.x"], ["y"], [("z", (1,), (2,))])
    for missing, unexpected, dropped in (
        (["template_embedder.pairformer_stack.blocks.2.w"], [], []),
        ([], ["u"], []),
        ([], [], [("v", (4,), (3,))]),
    ):
        try:
            guard_release_load(rel, missing, unexpected, dropped)
            raise AssertionError("expected a refusal")
        except RuntimeError as e:
            assert "release file must load exactly" in str(e) and "--override_ckpt_config" in str(e)
        logs = []
        guard_release_load(rel, missing, unexpected, dropped, override=True, log=logs.append)
        assert logs and logs[0].startswith("WARNING: Checkpoint load: a release file")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL {t.__name__}")
            traceback.print_exc()
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
