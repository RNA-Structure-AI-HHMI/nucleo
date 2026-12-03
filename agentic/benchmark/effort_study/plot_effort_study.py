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

"""Effort study figure: mean best-of-5 TM / lDDT against agent effort, API-equivalent cost, output tokens and
H100-equivalent GPU-hours per target, one line per agent, from the Nucleo CASP fleet without an agent (the zero-effort
point, x = 0 on every axis).

Reads every cell folder ../results/<agent>_<effort>/ (summary.tsv from harness/score.py summary, usage.tsv from
harness/usage.py). Every cell must hold the same 60 evaluation targets, one row each, all scored; the script stops
otherwise. A run without an EXPERT bundle is scored by its BASE bundle, else by the fleet's prediction (summary `src`);
each point's label in the effort panel counts those runs. Cost, tokens and GPU-hours come from the same scored run; a
target scored by the fleet stays in the accuracy means but not in the usage means (a refused run's near-zero spend
would pull the cell down). The fleet point is the mean of the `fleet_tm` / `fleet_lddt` columns the cells were scored
against.

Usage: python plot_effort_study.py [--shipped]
  writes effort_study.png beside this file; --shipped writes effort_study_shipped.png over only the targets every
  cell's agent shipped, so each point is the named agent's own accuracy."""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
N_TARGETS = 60
LADDER = ["none", "low", "medium", "high", "xhigh", "max"]
# One line per series (a results folder's name without its trailing _<effort>). A new agent or workflow variant gets
# its own line; give it a colour and a label here (else grey and the folder name).
COL = {"claude": "#E69F00", "codex": "#0072B2", "fleet": "#555555"}
LABEL = {"claude": "Opus 5.5 / Opus 5 fallback (Claude Code)", "codex": "Sol 6.1 (Codex)"}
SHIPPED = "--shipped" in sys.argv


def f(x):
    return float(x) if x not in ("", "None", None) else None


def tsv(p):
    with open(p) as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def lddt_partial(r):
    """A summary row whose lDDT covers fewer than 5 models (agent_lddt_n < 5)."""
    return f(r.get("agent_lddt_n")) is not None and f(r["agent_lddt_n"]) < 5


score, src, use, fleet, targets = {}, {}, {}, {}, None
for d in sorted(RES.iterdir()):
    if not (d / "summary.tsv").exists():
        continue
    series, effort = d.name.rsplit("_", 1)
    if effort not in LADDER:  # e.g. a real-mode cell (_real): not on the effort ladder
        print(f"skipped {d.name}: '{effort}' is not an effort level")
        continue
    cell = (series, effort)
    rows = tsv(d / "summary.tsv")
    names = sorted(r["target"] for r in rows)
    miss = [r["target"] for r in rows if r["src"] == "pending" or f(r["agent_tm"]) is None]
    if len(rows) != N_TARGETS or len(set(names)) != N_TARGETS or miss:
        sys.exit(
            f"{d.name}: {len(rows)} rows ({len(set(names))} targets), unscored or pending {miss}: "
            f"a cell needs all {N_TARGETS} evaluation targets scored"
        )
    if targets is None:
        targets = names
    elif names != targets:
        sys.exit(f"{d.name}: its targets differ from the other cells'")
    print(f"{d.name}: src", {k: sum(r["src"] == k for r in rows) for k in ("expert", "base", "fleet")})
    score[cell] = {r["target"]: (f(r["agent_tm"]), None if lddt_partial(r) else f(r["agent_lddt"])) for r in rows}
    if any(lddt_partial(r) for r in rows):
        print(
            f"{d.name}: lDDT from fewer than 5 models, skipped in the lDDT panels:",
            ", ".join(r["target"] for r in rows if lddt_partial(r)),
        )
    src[cell] = {r["target"]: r["src"] for r in rows}
    use[cell] = {r["target"]: r for r in tsv(d / "usage.tsv")}
    for r in rows:
        fleet.setdefault(r["target"], (f(r["fleet_tm"]), f(r["fleet_lddt"])))
if not score:
    sys.exit(f"no cell folders with a summary.tsv under {RES}")
score[("fleet", "none")] = fleet
T = sorted(t for t in fleet if not (SHIPPED and any(h.get(t) == "fleet" for h in src.values())))


def x_of(cell, key):
    if cell[0] == "fleet":
        return 0.0
    if key == "effort":
        return LADDER.index(cell[1])
    v = [f(use[cell].get(t, {}).get(key) or None) for t in T if src[cell].get(t) != "fleet"]
    v = [a for a in v if a is not None]
    return float(np.mean(v)) / (1e3 if key == "tok_output" else 1) if v else None


def mean(cell, i):
    return float(np.mean([score[cell][t][i] for t in T if score[cell][t][i] is not None]))


fig, axes = plt.subplots(2, 4, figsize=(15, 7))
for i, mlab in enumerate(("TM-score", "lDDT")):
    for j, (xk, xlab) in enumerate(
        (
            ("effort", "Agent effort"),
            ("cost_usd", "API-equivalent cost per target (USD)"),
            ("tok_output", "Agent output tokens per target (thousands)"),
            ("gpu_h100eq_h", "Agent GPU-hours per target (H100-equivalent)"),
        )
    ):
        ax = axes[i][j]
        for agent in sorted({c[0] for c in score if c[0] != "fleet"}):
            cells = sorted((c for c in score if c[0] == agent), key=lambda c: LADDER.index(c[1]))
            colour = COL.get(agent, "#999999")
            pts = [(x_of(c, xk), mean(c, i)) for c in [("fleet", "none")] + cells]
            ax.plot(*zip(*pts), "-", color=colour, lw=1.5, zorder=1)
            for c in cells:
                ax.scatter(
                    [x_of(c, xk)],
                    [mean(c, i)],
                    s=55,
                    color=colour,
                    marker="o" if agent == "claude" else "s",
                    zorder=3,
                    label=LABEL.get(agent, agent) if c == cells[0] else None,
                )
                fb = [
                    f"{n} {k.upper() if k == 'base' else k}"
                    for k in ("base", "fleet")
                    if (n := sum(src[c].get(t) == k for t in T))
                ]
                # fallback counts in the effort panel only; elsewhere Claude labels right, Codex labels left
                lab = c[1] + (f" ({', '.join(fb)})" if fb and xk == "effort" else "")
                right = agent == "claude" or xk == "effort"
                ax.annotate(
                    lab,
                    (x_of(c, xk), mean(c, i)),
                    xytext=(6 if right else -6, -9 if agent == "claude" else 3),
                    textcoords="offset points",
                    fontsize=7,
                    ha="left" if right else "right",
                    color=colour,
                )
        ax.scatter(
            [0],
            [mean(("fleet", "none"), i)],
            s=55,
            color=COL["fleet"],
            marker="D",
            zorder=3,
            label="Nucleo CASP fleet (no agent)",
        )
        if xk == "effort":
            used = sorted({LADDER.index(c[1]) for c in score})
            ax.set_xticks(used)
            ax.set_xticklabels(["none\n(fleet)" if k == 0 else LADDER[k] for k in used], fontsize=8)
        ax.margins(x=0.3, y=0.15)
        ax.set_xlabel(xlab, fontsize=8)
        ax.set_ylabel(f"mean best-of-5 {mlab} ({len(T)} targets)", fontsize=8)
        if i == 0 and j == 0:
            ax.legend(fontsize=7, frameon=False, loc="upper left")
fig.suptitle(
    f"Agentic Folding (predict-and-select on the Nucleo CASP fleet), {len(T)} evaluation targets"
    + (" (only those every cell's agent shipped)" if SHIPPED else "")
    + "\n"
    "Scores: one run per target (in brackets: runs scored by their BASE bundle or the fleet's prediction). "
    "Cost, tokens, GPU-hours: the same scored run" + ("" if SHIPPED else ", fleet-scored runs left out") + "\n"
    "Codex cost priced per request at the model's list prices; GPU-hours in H100 equivalents "
    "(A100 runtime / 1.12)",
    fontsize=9,
)
plt.tight_layout()
plt.savefig(HERE / ("effort_study_shipped.png" if SHIPPED else "effort_study.png"), dpi=180)
for c in sorted(score, key=lambda c: (c[0], LADDER.index(c[1]))):
    print(
        c,
        "n",
        len(T),
        {k: sum(src.get(c, {}).get(t) == k for t in T) for k in ("expert", "base", "fleet")},
        "TM %.4f lDDT %.4f" % (mean(c, 0), mean(c, 1)),
        "cost %s fallback %s tok %s gpu %s gpu_h100eq %s"
        % tuple(x_of(c, k) for k in ("cost_usd", "fallback_cost_usd", "tok_output", "gpu_h", "gpu_h100eq_h")),
    )
