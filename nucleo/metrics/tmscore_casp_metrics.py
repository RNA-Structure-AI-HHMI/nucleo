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

"""tmscore_casp: the benchmark's TM-score in the training eval loop.

Each predicted sample is scored with `benchmark/scoring`'s `score_tm` = `score_pair(tm_only=True).tm`: the same RNA
selection, prechecks, chemically exact model-to-reference correspondence (coverage / identity floors), on-register
renumbering and USalign C1' `-TMscore 6` / `-TMscore 2` (max of the two, normalised by the REFERENCE, Seq_ID 1.000
required) as every benchmark table. Only OST (lDDT) is skipped; the in-training lDDT stays the in-house one.

Reference: for the two eval cells, the reference file the evals harness scores against (evals/<eval>/targets.tsv), so
a wandb number equals the benchmark number for that structure; otherwise the ground truth the eval writes from the
processed structure. A failed score (any benchmark failure status) is NaN and is skipped by the aggregates.
Keys: tmscore_casp/rna/{best,worst,random,mean,median,<confidence> rankers,passrate@0.45,frac_scored}; per-sample JSON
keys tmscore_casp and tmscore_casp_reference.
"""

import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch

from nucleo.metrics.tmscore_metrics import TMScoreMetrics

_BENCH = Path(__file__).resolve().parents[2] / "benchmark"
_BENCH_GT_ROOT = Path(os.environ.get("NUCLEO_GT_ROOT") or _BENCH / "data/gt")
# test set -> the folders its references sit in (the shipped ones: evals/structure_*/targets.tsv)
_BENCH_GT = {
    "eval_internal": (_BENCH_GT_ROOT / "internal",),
    "eval_external": (
        _BENCH / "data/gt/external",
        _BENCH / "data/gt_public/external",
        _BENCH / "data/gt_public/crystal_monomer",
    ),
}


def _score_tm():
    if str(_BENCH) not in sys.path:
        sys.path.insert(0, str(_BENCH))
    from scoring.score import score_tm

    return score_tm


class TMScoreCASPMetrics(TMScoreMetrics):
    """Benchmark-identical TM-score per sample; aggregation and confidence rankers from TMScoreMetrics."""

    def __init__(self, configs):
        super().__init__(configs)
        self._gt_index: Dict[Path, Dict[str, Path]] = {}

    def reference_for(self, test_name: str, sample_name: str, eval_gt_path: str) -> str:
        """The benchmark's reference for this target if its test set has them, else the eval-written ground truth."""
        for prefix, dirs in _BENCH_GT.items():
            if not (test_name == prefix or test_name.startswith(prefix + "_")):
                continue
            for d in dirs:
                if d not in self._gt_index:
                    if not d.is_dir():
                        logging.warning(
                            f"tmscore_casp: benchmark reference dir {d} is missing (set NUCLEO_GT_ROOT); "
                            f"{prefix} falls back to the eval-written ground truth"
                        )
                    # .pdb wins over .cif for the same target.
                    self._gt_index[d] = (
                        {
                            p.stem.lower(): p
                            for ext in ("*.cif", "*.pdb")
                            for p in d.glob(ext)
                        }
                        if d.is_dir()
                        else {}
                    )
                hit = self._gt_index[d].get(str(sample_name).lower())
                if hit is not None:
                    return str(hit)
        return eval_gt_path

    def compute_tmscore(
        self,
        gt_pdb_path: str,
        pred_pdb_paths: List[str],
        device: torch.device,
        test_name: str = "",
        sample_name: str = "",
    ) -> dict:
        """TM-score of each predicted structure against the target's reference, with `benchmark/scoring`'s score_tm.

        The reference is the benchmark's own file when one exists for the target (reference_for), else gt_pdb_path.
        Returns {"rna": [N_pred] float32 tensor, NaN where scoring failed, "reference": the path used}."""
        if isinstance(sample_name, (list, tuple)):  # a collated pdb_id
            sample_name = sample_name[0] if sample_name else ""
        sample_name = str(sample_name)
        ref = self.reference_for(test_name, sample_name, gt_pdb_path)
        score_tm = _score_tm()
        vals = []
        for p in pred_pdb_paths:
            try:
                mv = score_tm(p, ref)
                vals.append(float(mv.value) if mv.is_ok else float("nan"))
                if not mv.is_ok:
                    logging.warning(
                        f"tmscore_casp {sample_name}: {mv.status.value} {mv.detail}"
                    )
            except Exception as e:  # a scoring failure must not stop the eval
                logging.warning(f"tmscore_casp {sample_name}: {type(e).__name__}: {e}")
                vals.append(float("nan"))
        return {
            "rna": torch.tensor(vals, dtype=torch.float32, device=device),
            "reference": ref,
        }

    def aggregate_tmscore(
        self,
        tmscore_dict: dict,
        summary_confidence: List[Dict[str, float]],
        aggregators: Optional[dict] = None,
    ):
        """The logged metrics `tmscore_casp/rna/<aggregator>` of one target, from compute_tmscore's output; ({}, {})
        when there is no score."""
        if not tmscore_dict or "rna" not in tmscore_dict:
            return {}, {}
        vals = tmscore_dict["rna"]
        out, _ = super().aggregate_tmscore(
            {"complex": vals}, summary_confidence, aggregators=aggregators or {}
        )
        out = {
            k.replace("tmscore/complex/", "tmscore_casp/rna/", 1): v
            for k, v in out.items()
        }
        # always finite, so its cross-target .avg exposes failures the other keys' NaN-skipping .avg would hide
        out["tmscore_casp/rna/frac_scored"] = torch.isfinite(vals).float().mean()
        return out, {}
