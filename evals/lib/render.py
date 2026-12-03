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

"""The README tables, rendered from the published summaries (evals/paper_results/summary.tsv). Never edited by hand:

    python -m evals render      rewrites every <!-- NAME:BEGIN --> ... <!-- NAME:END --> block and report/index.html

Blocks: ACCURACY (evals/README.md: the 60 targets, then natural and synthetic) and CONFIDENCE (evals/README.md,
evals/calibration/README.md).
"""

import math
import re
from pathlib import Path

from evals.lib import baseline as B
from evals.lib.util import EVALS

METRICS = (("tm", "TM-score", 3), ("lddt", "lDDT", 3), ("gdtts", "GDT-TS", 3), ("rmsd", "RMSD (A)", 2))
CONF = (
    ("RNA pTM vs TM-score", "Spearman RNA pTM vs TM (structure)", "Spearman ptm_rna vs TM"),
    ("pTM (all chains) vs TM-score", "Spearman pTM (all chains) vs TM (structure)", "Spearman pTM vs TM"),
    ("pLDDT vs lDDT", "Spearman pLDDT vs lDDT (structure)", "Spearman pLDDT vs lDDT (structure)"),
)
BLOCKS = {EVALS / "README.md": ("ACCURACY", "CONFIDENCE"), EVALS / "calibration" / "README.md": ("CONFIDENCE",)}


def _f(v, d, sign=False):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    return f"{v:+.{d}f}" if sign else f"{v:.{d}f}"


def _ci(r, d, sign=False):
    return f"{_f(r.value, d, sign)} [{_f(r.lo, d, sign)}, {_f(r.hi, d, sign)}]"


def _row(sm, analysis, model, group, quantity):
    s = sm[(sm.analysis == analysis) & (sm.model == model) & (sm.group == group) & (sm.quantity == quantity)]
    if len(s) != 1:
        raise SystemExit(f"summary.tsv: {len(s)} rows for {analysis} / {model} / {group} / {quantity}")
    return next(s.itertuples())


def accuracy(sm=None):
    """The accuracy tables: all 60 targets, then natural and synthetic."""
    sm = B.summary() if sm is None else sm
    out = [
        "All 60 targets:",
        "",
        "| Metric | Nucleo post-CASP | Nucleo CASP fleet | Post-CASP minus fleet | Better / worse |",
        "|---|---|---|---|---|",
    ]
    for k, name, d in METRICS:
        p, f = (
            _row(sm, "accuracy", m, "all", f"mean best-of-5 {k}") for m in ("nucleo_post_casp", "nucleo_casp_fleet")
        )
        x = _row(sm, "accuracy", "nucleo_post_casp - nucleo_casp_fleet", "all", f"paired difference best-of-5 {k}")
        dd = 4 if k == "lddt" else d
        out.append(f"| {name} | {_ci(p, d)} | {_ci(f, d)} | {_ci(x, dd, True)} | {int(x.better)} / {int(x.worse)} |")
    out += [
        "",
        "Natural (35) and synthetic (25) targets:",
        "",
        "| Metric | Group | Nucleo post-CASP | Nucleo CASP fleet | Post-CASP minus fleet | Better / worse |",
        "|---|---|---|---|---|---|",
    ]
    for k, name, d in METRICS:
        for g in ("natural", "synthetic"):
            p, f = (
                _row(sm, "accuracy", m, g, f"mean best-of-5 {k}") for m in ("nucleo_post_casp", "nucleo_casp_fleet")
            )
            x = _row(sm, "accuracy", "nucleo_post_casp - nucleo_casp_fleet", g, f"paired difference best-of-5 {k}")
            dd = 4 if k == "lddt" else d
            out.append(
                f"| {name} | {g} | {_ci(p, d)} | {_ci(f, d)} | {_ci(x, dd, True)} | "
                f"{int(x.better)} / {int(x.worse)} |"
            )
    return "\n".join(out)


def confidence(sm=None):
    """Spearman of confidence with accuracy over structures: post-CASP on seeds 101-103 (900), the fleet's 4,500."""
    sm = B.summary() if sm is None else sm
    out = ["| Confidence vs accuracy | Nucleo post-CASP | Nucleo CASP fleet |", "|---|---|---|"]
    for name, fleet_q, post_q in CONF:
        p = _row(sm, "confidence", "nucleo_post_casp", "all", post_q)
        f = _row(sm, "fleet_calibration", "nucleo_casp_fleet", "all", fleet_q)
        out.append(f"| {name} | {_ci(p, 3)} | {_ci(f, 3)} |")
    return "\n".join(out)


def block(name):
    return {"ACCURACY": accuracy, "CONFIDENCE": confidence}[name]()


def put(text, name, body):
    """text with the block between <!-- NAME:BEGIN --> and <!-- NAME:END --> replaced by body."""
    begin, end = f"<!-- {name}:BEGIN -->", f"<!-- {name}:END -->"
    rx = re.compile(re.escape(begin) + r".*?" + re.escape(end), re.S)
    if not rx.search(text):
        raise SystemExit(f"no {begin} ... {end} block")
    return rx.sub(lambda _: f"{begin}\n{body}\n{end}", text)


def render_all():
    """Rewrite every generated table block of the README files, then report/index.html."""
    for path, names in BLOCKS.items():
        text = Path(path).read_text()
        for n in names:
            text = put(text, n, block(n))
        Path(path).write_text(text)
    from evals.report.build import build

    build()
