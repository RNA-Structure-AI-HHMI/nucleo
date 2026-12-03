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

"""figures/scatter.png: the campaign's best-of-5 TM and lDDT per target against the published Nucleo CASP fleet's
(scores/summary.tsv). Runs scored by the fleet (no bundle) are left out; points 0.1 or more off the diagonal are
labelled. Usage: python harness/plot_scatter.py"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = Path(__file__).resolve().parent.parent
cfg = dict(l.strip().split("=", 1) for l in open(C / "config/campaign.env") if "=" in l)
f = lambda x: float(x) if x not in ("", "None", None) else None
rows = [r for r in csv.DictReader(open(C / "scores/summary.tsv"), delimiter="\t") if r["src"] != "fleet"]
col = {"internal": "#0072B2", "external": "#E69F00", "blind": "#009E73"}
fig, axes = plt.subplots(1, 2, figsize=(9, 4.6))
for ax, (m, mlab) in zip(axes, (("tm", "TM-score"), ("lddt", "lDDT"))):
    for ev in ("internal", "external", "blind"):
        s = [r for r in rows if r["eval"] == ev and f(r[f"agent_{m}"]) is not None and f(r[f"fleet_{m}"]) is not None]
        if not s:
            continue
        x = [f(r[f"fleet_{m}"]) for r in s]
        y = [f(r[f"agent_{m}"]) for r in s]
        d = [b - a for a, b in zip(x, y)]
        ax.scatter(
            x,
            y,
            s=22,
            color=col[ev],
            edgecolor="white",
            linewidth=0.5,
            label=f"{ev} (n {len(s)}, mean {sum(d) / len(d):+.3f})",
        )
        for r, a, b in zip(s, x, y):
            if abs(b - a) >= 0.1:
                ax.annotate(r["target"], (a, b), fontsize=6, xytext=(3, -3), textcoords="offset points")
    ax.plot([0, 1], [0, 1], color="#888", linewidth=0.8, zorder=0)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel(f"Nucleo CASP fleet (published), best-of-5 {mlab}", fontsize=8)
    ax.set_ylabel(f"{cfg['AGENT']} {cfg['MODEL']} {cfg['EFFORT']}, best-of-5 {mlab}", fontsize=8)
    ax.legend(fontsize=7, loc="lower right", frameon=False)
plt.tight_layout()
plt.savefig(C / "figures/scatter.png", dpi=200)
print(C / "figures/scatter.png")
