# Copied from benchmark/scoring/contract.py by evals/lib/vendor/sync.py. Do not edit here: re-copy. Never run its main().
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

"""Result types for RNA structure scoring.

The one rule this file exists to enforce: a metric is either a number that is
valid, or it is None plus a Status saying why. 0.0 is never emitted for a
failure and -1.0 never enters any column, because both are indistinguishable
from a real score once they reach a mean.
"""

from __future__ import annotations

import dataclasses
import enum
from typing import Any


class Status(str, enum.Enum):
    """Why a metric has no value. OK means the value is valid; every other member names a failure."""
    OK = "OK"
    NOT_APPLICABLE = "NOT_APPLICABLE"

    MISSING_MODEL = "MISSING_MODEL"
    MISSING_REFERENCE = "MISSING_REFERENCE"
    PARSE_FAILED = "PARSE_FAILED"

    INPUT_TOO_SHORT = "INPUT_TOO_SHORT"
    NON_FINITE_COORDINATE = "NON_FINITE_COORDINATE"
    DEGENERATE_GEOMETRY = "DEGENERATE_GEOMETRY"
    DUPLICATE_RESIDUE_KEY = "DUPLICATE_RESIDUE_KEY"
    MODEL_ORIGIN_ATOM = "MODEL_ORIGIN_ATOM"

    ALIGNMENT_FAILED = "ALIGNMENT_FAILED"
    COVERAGE_BELOW_THRESHOLD = "COVERAGE_BELOW_THRESHOLD"
    IDENTITY_BELOW_THRESHOLD = "IDENTITY_BELOW_THRESHOLD"

    SEQID_MISMATCH = "SEQID_MISMATCH"
    LENGTH_ASSERTION_FAILED = "LENGTH_ASSERTION_FAILED"
    CHEM_MAPPING_FAILED = "CHEM_MAPPING_FAILED"
    LDDT_ZERO_WITH_HIGH_TM = "LDDT_ZERO_WITH_HIGH_TM"

    TOOL_TIMEOUT = "TOOL_TIMEOUT"
    TOOL_PARSE_FAIL = "TOOL_PARSE_FAIL"
    TOOL_FAILURE = "TOOL_FAILURE"


# Non-fatal observations. The row is still scored; the flag travels with it.
FLAGS = (
    "COVERAGE_INCOMPLETE",  # coverage < 1.0: the model does not cover the whole reference
    "INPUT_CONSTRUCT_DIFFERS",  # two methods were given different constructs for one target
    "SURPLUS_MODEL_CHAIN",  # model has chains the reference lacks; no metric penalises this
    "CHAIN_MAP_AMBIGUOUS",  # best chain assignment within eps of the runner-up
    "CHAIN_MAP_DISAGREEMENT",  # our Hungarian assignment differs from USalign's
    "STOICHIOMETRY_DIFFERS",
    "NMR_ENSEMBLE",
    "MOD_RESIDUES_PRESENT",
    "CHAIN_EXCLUDED_MIN_LENGTH",
    "STEREO_DOMINATED",  # stereochecks account for most of the lDDT loss
    "SHORT_TARGET",  # N_ref <= 54; small TM differences are not admissible
)


@dataclasses.dataclass(frozen=True)
class MetricValue:
    """One metric: a valid value with status OK, or value None with the failure status and a detail."""
    value: Any = None
    status: Status = Status.OK
    detail: str | None = None

    @classmethod
    def ok(cls, value) -> "MetricValue":
        return cls(value=value, status=Status.OK)

    @classmethod
    def fail(cls, status: Status, detail: str | None = None) -> "MetricValue":
        return cls(value=None, status=status, detail=detail)

    @property
    def is_ok(self) -> bool:
        return self.status is Status.OK and self.value is not None

    def __float__(self) -> float:
        if not self.is_ok:
            raise ValueError(f"metric is {self.status.value}: {self.detail}")
        return float(self.value)


@dataclasses.dataclass(frozen=True)
class Provenance:
    """The tools, flags and files that produced one score record."""
    usalign_path: str = ""
    usalign_version: str = ""
    ost_env: str = ""
    ost_version: str = ""
    usalign_flags: tuple[str, ...] = ()
    ost_flags: tuple[str, ...] = ()
    prep_id: str = "onreg-v1"
    aligner: str = ""
    scored_at_utc: str = ""
    gt_source: str = ""
    gt_path: str = ""
    model_path: str = ""
    n_origin_atoms_stripped: int = 0
    stripped_composition: dict[str, int] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class ScoreRecord:
    """Every metric of one (model, reference) pair, with the correspondence it rests on, its flags and its
    provenance. to_row() flattens it for a TSV."""
    # identity
    target_key: str = ""
    method: str = ""
    condition: str = ""
    rank: int | None = None
    test_set: str = ""

    # correspondence
    chain_map: list[tuple[str, str]] = dataclasses.field(default_factory=list)
    chain_map_source: str = ""
    n_model_res: int = 0
    n_ref_res: int = 0
    n_matched: int = 0
    coverage: float = 0.0
    identity: float = 0.0
    n_model_chains: int = 0
    n_ref_chains: int = 0

    # metrics
    tm: MetricValue = dataclasses.field(default_factory=MetricValue)
    tm_tmscore6: MetricValue = dataclasses.field(default_factory=MetricValue)
    tm_tmscore2: MetricValue = dataclasses.field(default_factory=MetricValue)
    tm_seqid: MetricValue = dataclasses.field(default_factory=MetricValue)
    tm_mm_seqindep: MetricValue = dataclasses.field(default_factory=MetricValue)

    lddt_ost: MetricValue = dataclasses.field(default_factory=MetricValue)
    lddt_ost_nostereo: MetricValue = dataclasses.field(default_factory=MetricValue)
    ilddt_ost: MetricValue = dataclasses.field(default_factory=MetricValue)

    rmsd_c1p_kabsch: MetricValue = dataclasses.field(default_factory=MetricValue)
    rmsd_allatom_kabsch: MetricValue = dataclasses.field(default_factory=MetricValue)
    rmsd_ost: MetricValue = dataclasses.field(default_factory=MetricValue)
    usalign_core_rmsd: MetricValue = dataclasses.field(default_factory=MetricValue)
    frac_within_2A: MetricValue = dataclasses.field(default_factory=MetricValue)
    frac_within_4A: MetricValue = dataclasses.field(default_factory=MetricValue)

    dockq: MetricValue = dataclasses.field(default_factory=MetricValue)
    irmsd: MetricValue = dataclasses.field(default_factory=MetricValue)
    lrmsd: MetricValue = dataclasses.field(default_factory=MetricValue)
    fnat: MetricValue = dataclasses.field(default_factory=MetricValue)
    gdtts_ost: MetricValue = dataclasses.field(default_factory=MetricValue)

    # diagnostics straight from OST
    model_clashes: MetricValue = dataclasses.field(default_factory=MetricValue)
    model_bad_bonds: MetricValue = dataclasses.field(default_factory=MetricValue)
    ost_chain_mapping: dict | None = None
    ost_status: str = ""

    flags: list[str] = dataclasses.field(default_factory=list)
    provenance: Provenance = dataclasses.field(default_factory=Provenance)

    def metric_items(self):
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            if isinstance(v, MetricValue):
                yield f.name, v

    def fail_all(self, status: Status, detail: str) -> "ScoreRecord":
        for name, _ in list(self.metric_items()):
            setattr(self, name, MetricValue.fail(status, detail))
        return self

    def to_row(self) -> dict:
        """Flat dict for a TSV: one value column and one status column per metric."""
        row: dict[str, Any] = {
            "target_key": self.target_key,
            "method": self.method,
            "condition": self.condition,
            "rank": self.rank,
            "test_set": self.test_set,
            "n_model_res": self.n_model_res,
            "n_ref_res": self.n_ref_res,
            "n_matched": self.n_matched,
            "coverage": round(self.coverage, 4),
            "identity": round(self.identity, 4),
            "n_model_chains": self.n_model_chains,
            "n_ref_chains": self.n_ref_chains,
            "chain_map": ";".join(f"{a}>{b}" for a, b in self.chain_map),
            "ost_status": self.ost_status,
            "flags": ",".join(self.flags),
        }
        for name, mv in self.metric_items():
            row[name] = mv.value if mv.is_ok else ""
            row[f"{name}__status"] = mv.status.value
        row["gt_path"] = self.provenance.gt_path
        row["model_path"] = self.provenance.model_path
        return row
