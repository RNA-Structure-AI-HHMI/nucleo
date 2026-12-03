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

"""Legacy RnaTemplateEmbedder: a sample with no template / chemmap / contact content returns `z` when
model.template_embedder.empty_returns_zero is False, and the caller's `z += ...` doubles the pair rep. With enable_3D False
(another channel left on) that logs one WARNING per embedder; a templated run without a template hit (doubles as in
training), real content, or empty_returns_zero True log none.
Run: python tests/test_template_embedder_doubling_warning.py   (or pytest)
"""

import logging
import sys
import traceback

import torch

from nucleo.model.modules.rna_template import RnaTemplateEmbedder

N = 6
ALL_ON = {"enable_3D": True, "enable_2D": True, "enable_1D": True, "enable_contact": True}
NO_3D = {"enable_3D": False, "enable_2D": True, "enable_1D": True, "enable_contact": True}  # enable_3D False alone


class _Records(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.records = []

    def emit(self, record):
        self.records.append(record)


def _embedder(cfg, empty_returns_zero=False):
    torch.manual_seed(0)
    return RnaTemplateEmbedder(
        n_blocks=1,
        c_s=32,
        c_z=16,
        c_s_inputs=24,
        pairformer_dropout=0.0,
        dropout_1D=0.0,
        dropout_3D=0.0,
        dropout_contact=0.0,
        template_configs=cfg,
        empty_returns_zero=empty_returns_zero,
    ).eval()


def _call(emb, feats):
    torch.manual_seed(1)
    s_inputs, s, z = torch.randn(N, 24), torch.randn(N, 32), torch.randn(N, N, 16)
    h = _Records()
    lg = logging.getLogger("nucleo.model.modules.rna_template")
    lg.addHandler(h)
    try:
        with torch.no_grad():
            out = emb(feats, s_inputs, s, z, None)
    finally:
        lg.removeHandler(h)
    return out, z, [r for r in h.records if "doubl" in r.getMessage()]


def test_warns_once_when_enable_3D_false_alone():
    emb = _embedder(NO_3D)
    out, z, rec = _call(emb, {"n_templates": 0})
    assert out is z, "expected the legacy `return z` (the 2z case)"
    assert len(rec) == 1, f"expected one doubling WARNING, got {len(rec)}"
    msg = rec[0].getMessage()
    assert "empty_returns_zero" in msg and "enable_contact" in msg, msg
    _, _, rec2 = _call(emb, {"n_templates": 0})
    assert not rec2, "the WARNING must be logged once per embedder"


def test_no_warning_when_templates_enabled_but_absent():
    out, z, rec = _call(_embedder(ALL_ON), {"n_templates": 0})
    assert out is z and not rec


def test_no_warning_with_empty_returns_zero():
    for cfg in (NO_3D, ALL_ON):
        out, _, rec = _call(_embedder(cfg, empty_returns_zero=True), {"n_templates": 0})
        assert out is None and not rec


def test_no_warning_with_content():
    gen = torch.Generator().manual_seed(2)
    tpl = {
        "n_templates": 1,
        "template_coords": torch.randn(1, N, 3, generator=gen) * 5,
        "template_coords_mask": torch.ones(1, N),
    }
    prof = {"n_templates": 0, "profile_1D": torch.rand(N, 10, generator=gen), "profile_1D_mask": torch.ones(N, 10)}
    cont = {"n_templates": 0, "contact_map": torch.ones(N, N), "contact_map_mask": torch.ones(N, N)}
    for cfg, feats in ((ALL_ON, tpl), (NO_3D, prof), (NO_3D, cont)):
        out, z, rec = _call(_embedder(cfg), feats)
        assert out is not None and out is not z and not rec, (cfg, sorted(feats))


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
