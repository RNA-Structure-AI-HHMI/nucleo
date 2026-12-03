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

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0

"""
Nucleo Inference Configuration

Extends the base Protenix inference_configs with:
  - Inference dropout for structural diversity
  - Default CIF output format

Template conditioning flags (enable_3D, enable_contact, etc.) live in
data_configs["template"] and are overridden via command line:
  --data.template.enable_3D True
  --data.template.enable_contact True
"""

from configs.configs_inference import inference_configs

inference_rna_configs = {
    **inference_configs,
    # Inference-time dropout: keep dropout active in the pairformer for sample diversity
    "inference_dropout": False,
    # With --use_msa True, a protein chain with no MSA in the input JSON stops its sample (error file, no prediction);
    # True only warns.
    "allow_missing_protein_msa": False,
    # False: load finetuned checkpoints that have extra or missing keys
    "load_strict": False,
    # Post-prediction top-N ranking. When top_n > 0, after all seeds x samples
    # finish, predict_rna.py writes a symlink-backed top_{N}_by_{rank_by}/
    # subdir alongside seed_*/. See tutorial/03_output_and_ranking.md.
    "ranking": {
        "top_n": 0,  # 0 = disabled. Set to e.g. 5 for top-5.
        "rank_by": "plddt",  # plddt | gpde | ptm | ranking_score | random
        "random_seed": 101,  # used only when rank_by == "random"
    },
    # Post-prediction structural cleanup. When recipe != "none", every output CIF runs through the pipeline of
    # runner/postprocess.py (OpenMM). Output:
    # <dump_dir>/<sample>/seed_<S>/predictions/refined/<orig_stem>.refined.cif and a
    # <orig_stem>.refinement_stats.json next to it; the original CIF stays as it is.
    "postprocess": {
        "recipe": "none",  # none | openmm (the CASP / benchmark recipe)
        "model_family": "auto",  # v1 | auto (the same)
        "openmm_iter": 0,  # 0 = the default, 100
        "openmm_k": 0.0,  # restraint stiffness; 0 = unrestrained (recommended)
        "use_phenix": True,  # prefer phenix.clashscore over in-house VDW for stats
        "skip_failures": True,  # if a stage fails, keep going on the rest
    },
}
