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

"""Per-category view of the published structure results: the 60 targets by origin (natural, selected in vitro,
designed; evals/categories/target_origin.tsv), internal and external together. Report only, no GPU.

Rows (categories.tsv): each system (Nucleo post-CASP, the Nucleo CASP fleet) x category x metric: n targets, the mean
best-of-5 value with its target-bootstrap interval, and for post-CASP the paired difference against the fleet with
its interval and better / worse counts. Read from evals/paper_results/per_target.tsv (lib/baseline.py).

    python -m evals.categories.build     # writes categories.tsv and the table block of README.md beside this file
"""

import sys
from pathlib import Path

import pandas as pd

from evals.lib import baseline as B
from evals.lib.render import put
from evals.lib.stats import cluster_boot

HERE = Path(__file__).parent
ORDER = ("natural", "selected", "designed")
METRICS = {"best5_tm": True, "best5_lddt": True, "best5_gdtts": True, "best5_rmsd": False}
COLS = [
    "model",
    "category",
    "metric",
    "n",
    "value",
    "ci_lo",
    "ci_hi",
    "delta_vs_fleet",
    "delta_lo",
    "delta_hi",
    "better",
    "worse",
]


def origin():
    t = pd.read_csv(HERE / "target_origin.tsv", sep="\t", keep_default_na=False, dtype=str)
    return dict(zip(t.target, t.origin))


def build():
    """The rows of categories.tsv: per model, category and metric the mean with its interval, and for
    post-CASP the paired difference against the fleet."""
    org, pt, rows = origin(), B.read("per_target.tsv"), []
    tab = {m: pt[pt.model == m].set_index("target") for m in B.MODELS}
    for cat in ORDER:
        ts = sorted(t for t, o in org.items() if o == cat)
        for metric, hib in METRICS.items():
            for m in ("nucleo_casp_fleet", "nucleo_post_casp"):
                v = tab[m].loc[ts, metric].to_numpy(float)
                lo, hi = cluster_boot(v)
                row = dict(model=m, category=cat, metric=metric, n=len(ts), value=v.mean(), ci_lo=lo, ci_hi=hi)
                if m == "nucleo_post_casp":
                    d = v - tab["nucleo_casp_fleet"].loc[ts, metric].to_numpy(float)
                    dlo, dhi = cluster_boot(d)
                    s = 1 if hib else -1
                    row.update(
                        delta_vs_fleet=d.mean(),
                        delta_lo=dlo,
                        delta_hi=dhi,
                        better=int((s * d > 0).sum()),
                        worse=int((s * d < 0).sum()),
                    )
                rows.append(row)
    return pd.DataFrame(rows, columns=COLS)


def table(df):
    """The Markdown table of the README block, from the rows build() returns."""
    out = [
        "| Metric | Category | n | Nucleo post-CASP | Nucleo CASP fleet | Post-CASP minus fleet | Better / worse |",
        "|---|---|---|---|---|---|---|",
    ]
    for metric in METRICS:
        for cat in ORDER:
            p = df[(df.model == "nucleo_post_casp") & (df.category == cat) & (df.metric == metric)].iloc[0]
            f = df[(df.model == "nucleo_casp_fleet") & (df.category == cat) & (df.metric == metric)].iloc[0]
            d = 2 if metric == "best5_rmsd" else 3
            out.append(
                f"| {metric} | {cat} | {p.n} | {p.value:.{d}f} [{p.ci_lo:.{d}f}, {p.ci_hi:.{d}f}] | "
                f"{f.value:.{d}f} [{f.ci_lo:.{d}f}, {f.ci_hi:.{d}f}] | {p.delta_vs_fleet:+.{d}f} "
                f"[{p.delta_lo:+.{d}f}, {p.delta_hi:+.{d}f}] | {int(p.better)} / {int(p.worse)} |"
            )
    return "\n".join(out)


def main():
    df = build()
    df.to_csv(HERE / "categories.tsv", sep="\t", index=False, float_format="%.4f", lineterminator="\n")
    readme = HERE / "README.md"
    readme.write_text(put(readme.read_text(), "CATEGORIES", table(df)))
    print(f"{len(df)} rows -> {HERE / 'categories.tsv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
