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

"""Build evals/report/index.html: one self-contained page with the published numbers of Nucleo post-CASP and the
Nucleo CASP fleet (evals/paper_results/): the accuracy and confidence summaries and the per-target best-of-5 TM-score
of both systems. It reads only paper_results/ (lib/baseline.py checks every file against SHA256SUMS).

    python -m evals render       # also rewrites the README tables
    python -m evals.report.build # this page only
"""

import html
from pathlib import Path

from evals.lib import baseline as B
from evals.lib import render as R

HERE = Path(__file__).resolve().parent
OUT = HERE / "index.html"


def md_table(md):
    """A markdown table (the README renderer's) as an HTML table."""
    lines = [l for l in md.splitlines() if l.startswith("|")]
    head = [c.strip() for c in lines[0].strip("|").split("|")]
    body = [[c.strip() for c in l.strip("|").split("|")] for l in lines[2:]]
    th = "".join(f'<th class="{"l" if i == 0 else ""}">{html.escape(h)}</th>' for i, h in enumerate(head))
    tr = "".join(
        "<tr>"
        + "".join(f'<td class="{"l" if i == 0 else ""}">{html.escape(c)}</td>' for i, c in enumerate(r))
        + "</tr>"
        for r in body
    )
    return f'<div class="tblwrap"><table class="hl"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'


def tables(md):
    """Each markdown table of a block, with its lead line as a heading."""
    out, buf, lead = [], [], ""
    for line in md.splitlines() + [""]:
        if line.startswith("|"):
            buf.append(line)
        else:
            if buf:
                out.append((f'<h3 class="tbl">{html.escape(lead)}</h3>' if lead else "") + md_table("\n".join(buf)))
                buf, lead = [], ""
            if line.strip():
                lead = line.strip().rstrip(":")
    return "".join(out)


def scatter():
    """Per-target best-of-5 TM-score: the fleet (x) against post-CASP (y), coloured by cell."""
    pt = B.read("per_target.tsv")
    cell = B.targets().set_index("target").cell
    post = pt[pt.model == "nucleo_post_casp"].set_index("target").best5_tm
    fleet = pt[pt.model == "nucleo_casp_fleet"].set_index("target").best5_tm
    S, M = 400, 40
    xy = lambda v: M + v * (S - 2 * M)
    pts = []
    for t in sorted(post.index):
        cls = "int" if cell[t] == "eval_internal" else "ext"
        pts.append(
            f'<circle class="pt {cls}" cx="{xy(fleet[t]):.1f}" cy="{S - xy(post[t]):.1f}" r="3.5">'
            f"<title>{html.escape(t)}: post-CASP {post[t]:.3f}, fleet {fleet[t]:.3f}</title></circle>"
        )
    ticks = "".join(
        f'<text class="tk" x="{xy(v):.1f}" y="{S - M + 14}" text-anchor="middle">{v:.1f}</text>'
        f'<text class="tk" x="{M - 6}" y="{S - xy(v) + 3:.1f}" text-anchor="end">{v:.1f}</text>'
        for v in (0, 0.2, 0.4, 0.6, 0.8, 1.0)
    )
    return (
        f'<div class="panel"><svg class="svg" viewBox="0 0 {S} {S}" role="img" '
        f'aria-label="Per-target best-of-5 TM-score, Nucleo post-CASP against the Nucleo CASP fleet">'
        f'<line class="ax" x1="{M}" y1="{S - M}" x2="{S - M}" y2="{S - M}"/>'
        f'<line class="ax" x1="{M}" y1="{M}" x2="{M}" y2="{S - M}"/>'
        f'<line class="dg" x1="{M}" y1="{S - M}" x2="{S - M}" y2="{M}"/>{ticks}{"".join(pts)}'
        f'<text class="al" x="{S / 2}" y="{S - 6}" text-anchor="middle">Nucleo CASP fleet, best-of-5 TM-score</text>'
        f'<text class="al" x="12" y="{S / 2}" text-anchor="middle" transform="rotate(-90 12 {S / 2})">'
        f'Nucleo post-CASP, best-of-5 TM-score</text></svg>'
        f'<p class="sec-note">Each point is one target: blue internal (33), red external (27).</p></div>'
    )


def build():
    """Write report/index.html: the accuracy and confidence tables and the per-target scatter."""
    body = (
        '<header><h1>Nucleo evaluation results</h1><p class="lede">Nucleo post-CASP and the Nucleo CASP fleet on '
        "the 60 targets of the evaluation set. Means over targets of the best of the five shipped structures, "
        "with 95% target-bootstrap intervals (10,000 resamples). Every number comes from evals/paper_results/."
        "</p></header>"
        f"<section><h2>Accuracy</h2>{tables(R.accuracy())}</section>"
        '<section><h2>Confidence</h2><p class="sec-note">Spearman correlation of confidence with accuracy over '
        "structures, with a target-bootstrap interval. Post-CASP: 15 structures per target (seeds 101-103); the "
        f"fleet: 75 per target.</p>{tables(R.confidence())}</section>"
        f"<section><h2>Per target</h2>{scatter()}</section>"
    )
    page = (HERE / "template.html").read_text()
    page = page.replace("/*__CSS__*/", (HERE / "style.css").read_text()).replace("__BODY__", body)
    OUT.write_text(page)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    build()
