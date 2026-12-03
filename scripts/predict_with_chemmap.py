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

"""runner/predict_rna.py, unchanged, plus the chemical-mapping head's predicted profiles saved next to each structure.

Use it for a checkpoint trained with a chemmap head (Nucleo post-CASP: release_data/checkpoints/nucleo_post_casp.pt), with that
checkpoint's chemmap flags (--data.chemical_mapping.enable_1D true --data.chemical_mapping.enable_2D true ...; the model
then runs the head and joins its output across forward chunks). Writes, per seed:
    <dump_dir>/.../seed_<seed>/predictions/<name>_seed_<seed>_chemmap.npz
      profile_1D  float32 [N_sample, N_token, 10]   ch0 = DMS, ch1 = 2A3 (supervised); ch2-9 unsupervised, ignore
      profile_2D  float16 [N_sample, N_token, N_token, 7]   supervised channels 2, 3, 6 (docs/conditioning.md, section 6)
Row i matches the structure *_sample_<i>.cif of the same seed (the dumper's ranking_score order).

Trained heads (read from the weights, fleet_specs/README.md): Nucleo post-CASP (1D and 2D); Distilled-1, Distilled-2,
Distilled-3 (1D only: their 2D head never trained). PDB-1, PDB-2 and both specialists (contact; atom template and
contacts) saved an untrained head (every bias 0): their profiles carry no information, and guard 1 below does not
catch it.

Guards (the script runs the head as the checkpoint was trained):
  1. every chemical_mapping_head tensor must equal the checkpoint's: a head left at its init returns plausible noise,
     and --load_strict False would load one silently;
  2. no measured profile may reach the model as input (that would leak the answer): input masks must be empty;
  3. one profile per structure, or the run stops.

    python scripts/predict_with_chemmap.py --input_json_path ... --dump_dir ... [predict_rna.py args]
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import runner.predict_rna as PR  # noqa: E402
from nucleo.model.nucleo import Nucleo  # noqa: E402
from runner.dumper import DataDumper  # noqa: E402

_orig_load = PR.NucleoInferenceRunner.load_checkpoint


def _load_and_verify(self):
    _orig_load(self)
    head = self.model.chemical_mapping_head
    if head is None:
        raise SystemExit("this architecture has no chemical_mapping_head")
    path = f"{self.configs.load_checkpoint_dir}/{self.configs.model_name}.pt"
    ck = torch.load(path, map_location="cpu", mmap=True, weights_only=False)["model"]
    ck = {(k[len("module.") :] if k.startswith("module.") else k): v for k, v in ck.items()}
    want = {k[len("chemical_mapping_head.") :]: v for k, v in ck.items() if k.startswith("chemical_mapping_head.")}
    have = head.state_dict()
    if set(want) != set(have):
        raise SystemExit(f"head key mismatch: {len(set(want) ^ set(have))} keys differ")
    bad = [k for k in have if not torch.equal(have[k].detach().cpu(), want[k].cpu())]
    if bad:
        raise SystemExit(f"{len(bad)}/{len(have)} head tensors do NOT match the checkpoint, e.g. {bad[:3]}")
    print(f"CHEMMAP HEAD LOADED: all {len(have)} tensors equal the checkpoint", flush=True)


_orig_head = Nucleo.run_chemical_mapping_head


def _head_no_leak(self, input_feature_dict, *args, **kwargs):
    for k in ("profile_1D_mask", "profile_2D_mask"):
        m = input_feature_dict.get(k)
        if m is not None and int(m.sum()) != 0:
            raise SystemExit(f"{k} is non-empty in the INPUT features: measured reactivity would leak")
    out = _orig_head(self, input_feature_dict, *args, **kwargs)
    if out[0] is None and out[1] is None:
        raise SystemExit("the chemmap head returned nothing: pass the checkpoint's chemical_mapping flags")
    return out


_orig_dump = DataDumper.dump


def _dump_and_save(self, dataset_name, pdb_id, seed, pred_dict, atom_array, entity_poly_type):
    r = _orig_dump(self, dataset_name, pdb_id, seed, pred_dict, atom_array, entity_poly_type)
    n = pred_dict["coordinate"].shape[0]
    # the dumper writes raw sample i to *_sample_<ranks[i]>.cif (by ranking_score); put profile row i at the same rank
    ranks = np.asarray([int(x) for x in self._get_ranker_indices(data=pred_dict)])
    arrays = {}
    for key, dtype in (("profile_1D", np.float32), ("profile_2D", np.float16)):
        p = pred_dict.get(key)
        if p is None:
            continue
        p = p.float().cpu().numpy().astype(dtype)
        if p.shape[0] != n:
            raise SystemExit(f"{pdb_id}: {key} has {p.shape[0]} samples vs {n} structures")
        ranked = np.empty_like(p)
        ranked[ranks] = p
        arrays[key] = ranked
    if not arrays:
        raise SystemExit(f"{pdb_id}: no chemmap profiles in the prediction")
    d = os.path.join(self.base_dir, dataset_name, self._safe_path_name(pdb_id), f"seed_{seed}", "predictions")
    os.makedirs(d, exist_ok=True)
    np.savez_compressed(os.path.join(d, f"{pdb_id}_seed_{seed}_chemmap.npz"), **arrays)
    return r


PR.NucleoInferenceRunner.load_checkpoint = _load_and_verify
Nucleo.run_chemical_mapping_head = _head_no_leak
DataDumper.dump = _dump_and_save

if __name__ == "__main__":
    PR.run()
