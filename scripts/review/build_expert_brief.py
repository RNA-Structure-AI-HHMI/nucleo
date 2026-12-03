#!/usr/bin/env python3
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

"""build_expert_brief: filled expert-brief Markdown -> one self-contained HTML page (PLAYBOOK REV-06).

Input is a copy of agentic/templates/expert_brief_TEMPLATE.md with every section filled. Output is one HTML file
that opens offline: no <script>, no 3D viewer, no external resource; every figure is inlined as a base64 PNG
(or JPEG). The structures themselves are viewed in the ChimeraX scenes shipped beside the brief.

Figures are placed with Markdown image syntax:
  ![caption](figs/ss.png)      a local PNG/JPEG, resolved relative to the Markdown file
  ![caption](plot:confidence)  per-residue confidence of --models, read from the B-factor column (pLDDT)
  ![caption](plot:scores)      one bar panel per --score-cols column of --scores (a TSV, one row per model)

Raw HTML and HTML comments in the Markdown are not passed through (comments are dropped, other HTML is shown as
text). A template placeholder left unfilled, such as <TARGET>, or a bare tag such as <br>, is an error.

Optional PDF of the same HTML with wkhtmltopdf from the env $NUCLEO_HTMLPDF_ENV (a mamba env prefix); when that
variable is unset the PDF step is skipped with a message.

Usage:
  python scripts/review/build_expert_brief.py expert_brief.md -o expert_brief.html \
      [--models rank_01.pdb ... --labels r1 ...] [--scores scores.tsv --score-cols plddt ptm tm] \
      [--pdf expert_brief.pdf]
"""

from __future__ import annotations

import argparse
import base64
import csv
import html
import io
import os
import re
import subprocess
import sys
from pathlib import Path

# Categorical slots in fixed order; a bundle with more models than slots is refused, not recoloured.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
PLACEHOLDER = re.compile(r"<[A-Za-z][\w ,/.'-]{0,60}>")
FORBIDDEN = re.compile(r"<\s*(script|iframe|object|embed|link|canvas)\b", re.I)

CSS = """
:root{color-scheme:light}
*{box-sizing:border-box}
body{background:#fcfcfb;color:#0b0b0b;font-family:-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
max-width:1000px;margin:24px auto;padding:0 16px;line-height:1.55}
h1{font-size:26px;border-bottom:3px solid #2a78d6;padding-bottom:8px}
h2{font-size:21px;margin-top:32px;border-bottom:1px solid #ddd;padding-bottom:4px}
h3{font-size:17px;color:#52514e}
table{border-collapse:collapse;width:100%;font-size:13.5px;margin:10px 0;display:block;overflow-x:auto}
th,td{border:1px solid #ddd;padding:5px 8px;text-align:left;vertical-align:top}
th{background:#f0efec}
code{background:#f0efec;padding:0 3px;border-radius:3px;font-size:0.9em;line-height:1.7;overflow-wrap:anywhere}
pre{background:#f0efec;padding:10px;overflow-x:auto}
pre code{padding:0}
.fig{display:block;margin:14px 0;text-align:center}
.fig img{max-width:100%;border:1px solid #eee;border-radius:6px}
.cap{display:block;font-size:12.5px;color:#52514e;margin-top:4px}
blockquote{border-left:4px solid #ddd;margin:10px 0;padding:2px 12px;color:#52514e}
@media print{body{max-width:none;margin:0}.fig,table{page-break-inside:avoid}}
"""


def fig_png(fig):
    import matplotlib.pyplot as plt

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight", facecolor="#fcfcfb")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _axes_style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#e5e4e0", lw=0.6)
    ax.set_axisbelow(True)


def residue_confidence(path):
    """-> list of (chain, resnum, mean heavy-atom B-factor) over polymer residues of the first model."""
    import gemmi

    st = gemmi.read_structure(str(path))
    st.setup_entities()
    out = []
    for chain in st[0]:
        for res in chain:
            if res.entity_type != gemmi.EntityType.Polymer:
                continue
            b = [a.b_iso for a in res if not a.element.is_hydrogen]
            if b:
                out.append((chain.name, res.seqid.num, sum(b) / len(b)))
    return out


def plot_confidence(models, labels):
    """PNG bytes of the per-residue pLDDT (B-factor) of each model, one line per model; the models must share
    one chain and residue numbering.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [residue_confidence(m) for m in models]
    keys = [[(c, n) for c, n, _ in r] for r in rows]
    if any(k != keys[0] for k in keys[1:]):
        sys.exit("error: --models do not share one chain/residue numbering; the confidence plot needs it")
    fig, ax = plt.subplots(figsize=(9, 3.2))
    x = range(1, len(keys[0]) + 1)
    for i, (r, lab) in enumerate(zip(rows, labels)):
        ax.plot(x, [b for _, _, b in r], color=SERIES[i], lw=1.6, label=lab)
    chains = [c for c, _ in keys[0]]
    for i in range(1, len(chains)):
        if chains[i] != chains[i - 1]:
            ax.axvline(i + 0.5, color="#888", lw=0.8, ls=":")
    starts = [i for i in range(len(chains)) if i == 0 or chains[i] != chains[i - 1]]
    if len(starts) > 1:
        for i in starts:
            ax.text(
                i + 1,
                1.0,
                f"chain {chains[i]}",
                transform=ax.get_xaxis_transform(),
                fontsize=8,
                color="#52514e",
                va="bottom",
            )
    ax.set_xlim(0.5, len(chains) + 0.5)
    ax.set_xlabel("residue (index along the polymer chains)")
    ax.set_ylabel("pLDDT (B-factor column)")
    _axes_style(ax)
    if len(models) > 1:
        ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    return fig_png(fig)


def read_scores(path, cols, label_col):
    """(row labels, {column: values}) of the numeric columns `cols` of a scores TSV; the label column defaults
    to the first.
    """
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    if not rows:
        sys.exit(f"error: {path} has no rows")
    label_col = label_col or list(rows[0])[0]
    missing = [c for c in [label_col, *cols] if c not in rows[0]]
    if missing:
        sys.exit(f"error: {path} has no column(s) {missing}; columns: {list(rows[0])}")
    try:
        vals = {c: [float(r[c]) for r in rows] for c in cols}
    except ValueError as e:
        sys.exit(f"error: non-numeric value in {path}: {e}")
    return [r[label_col] for r in rows], vals


def plot_scores(labels, vals):
    """PNG bytes of one bar panel per score column."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(vals)
    fig, axes = plt.subplots(1, n, figsize=(min(3.2 * n, 10), 3.0), squeeze=False)
    for ax, (col, v) in zip(axes[0], vals.items()):
        x = range(len(v))
        ax.bar(x, v, color=SERIES[: len(v)], width=0.7, edgecolor="#fcfcfb", linewidth=2)
        for xi, vi in zip(x, v):
            ax.text(xi, vi, f"{vi:.3g}", ha="center", va="bottom", fontsize=7.5, color="#52514e")
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, fontsize=8, rotation=45, ha="right", rotation_mode="anchor")
        ax.set_title(col, fontsize=10)
        lo = min(0.0, min(v))
        ax.set_ylim(lo, max(v) * 1.15 if max(v) > 0 else 1)
        _axes_style(ax)
    fig.tight_layout()
    return fig_png(fig)


def file_data_uri(path):
    mime = IMAGE_TYPES.get(path.suffix.lower())
    if mime is None:
        sys.exit(f"error: figure {path} must be PNG or JPEG (convert SVG to PNG first)")
    if not path.is_file():
        sys.exit(f"error: figure not found: {path}")
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()


def render(md_text, base_dir, plots):
    """The HTML body of the brief: Markdown rendered with plots placed at `plot:<name>` images and local figures
    inlined as data URIs.
    """
    try:
        import mistune
    except ImportError:
        sys.exit("error: the Markdown renderer mistune is not installed (pip install mistune)")
    used = set()

    class Renderer(mistune.HTMLRenderer):
        def image(self, text, url, title=None):
            url = html.unescape(url)
            if url.startswith("plot:"):
                name = url[5:]
                if name not in plots:
                    sys.exit(f"error: {url} needs its data (plot:confidence -> --models, plot:scores -> --scores)")
                used.add(name)
                src = plots[name]
            elif re.match(r"^[a-z][a-z0-9+.-]*:", url, re.I):
                sys.exit(f"error: figure {url} is not a local file; the brief must open offline")
            else:
                src = file_data_uri(base_dir / url)
            return f'<span class="fig"><img src="{src}" alt="{text}"><span class="cap">{text}</span></span>'

    md = mistune.create_markdown(escape=True, renderer=Renderer(escape=True), plugins=["table", "strikethrough"])
    body = md(md_text)
    for name in sorted(set(plots) - used):
        print(f"warning: plot:{name} was built but the Markdown does not place it", file=sys.stderr)
    return body


def check_html(page):
    """The number of images in the page; raises when it holds a forbidden tag or an image that is not inlined."""
    bad = FORBIDDEN.findall(page)
    if bad:
        raise RuntimeError(f"forbidden tags in output: {sorted(set(bad))}")
    srcs = re.findall(r'<img\b[^>]*\bsrc="([^"]*)"', page)
    remote = [s[:40] for s in srcs if not s.startswith(("data:image/png;base64,", "data:image/jpeg;base64,"))]
    if remote:
        raise RuntimeError(f"<img> not inlined: {remote}")
    return len(srcs)


def write_pdf(html_path, pdf_path):
    """Print the HTML to PDF with wkhtmltopdf from $NUCLEO_HTMLPDF_ENV; skipped with a notice when it is unset."""
    env = os.environ.get("NUCLEO_HTMLPDF_ENV")
    if not env:
        print("NUCLEO_HTMLPDF_ENV is not set (site config): PDF skipped", file=sys.stderr)
        return
    exe = Path(env) / "bin" / "wkhtmltopdf"
    if not exe.is_file():
        sys.exit(f"error: {exe} not found; NUCLEO_HTMLPDF_ENV must be an env prefix holding wkhtmltopdf")
    r = subprocess.run(
        [str(exe), "-q", "--enable-local-file-access", "--print-media-type", str(html_path), str(pdf_path)],
        capture_output=True,
        text=True,
    )
    if not pdf_path.is_file() or pdf_path.stat().st_size == 0:
        sys.exit(f"error: wkhtmltopdf failed (exit {r.returncode}): {r.stderr[-600:]}")
    print(f"wrote {pdf_path} ({pdf_path.stat().st_size / 1e6:.2f} MB)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("brief", type=Path, help="filled expert_brief.md")
    ap.add_argument("-o", "--out", type=Path, required=True, help="output HTML")
    ap.add_argument("--models", type=Path, nargs="+", help="shipped model files for plot:confidence")
    ap.add_argument("--labels", nargs="+", help="one label per --models file (default: file stem)")
    ap.add_argument("--scores", type=Path, help="TSV, one row per model, for plot:scores")
    ap.add_argument("--score-cols", nargs="+", help="numeric columns of --scores to plot")
    ap.add_argument("--label-col", help="model label column of --scores (default: the first column)")
    ap.add_argument("--pdf", type=Path, help="also write a PDF (needs $NUCLEO_HTMLPDF_ENV; skipped when unset)")
    a = ap.parse_args(argv)

    text = a.brief.read_text()
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    left = sorted(set(PLACEHOLDER.findall(text)))
    if left:
        sys.exit(f"error: unfilled template placeholder(s) or raw HTML tag(s) in {a.brief}: {left}")
    m = re.search(r"^#\s+(.+)$", text, re.M)
    title = m.group(1).strip() if m else a.brief.stem

    plots = {}
    if a.models:
        labels = a.labels or [p.stem for p in a.models]
        if len(labels) != len(a.models):
            sys.exit("error: --labels needs one label per --models file")
        if len(a.models) > len(SERIES):
            sys.exit(f"error: at most {len(SERIES)} models in one confidence plot")
        plots["confidence"] = plot_confidence(a.models, labels)
    if a.scores:
        if not a.score_cols:
            sys.exit("error: --scores needs --score-cols")
        labels, vals = read_scores(a.scores, a.score_cols, a.label_col)
        if len(labels) > len(SERIES):
            sys.exit(f"error: at most {len(SERIES)} rows in --scores")
        plots["scores"] = plot_scores(labels, vals)

    body = render(text, a.brief.resolve().parent, plots)
    page = (
        f'<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">\n'
        f'<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{html.escape(title)}</title>\n<style>{CSS}</style></head>\n<body>\n{body}</body></html>\n"
    )
    n_img = check_html(page)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(page)
    print(f"wrote {a.out} ({len(page) / 1e6:.2f} MB, {n_img} inlined figure(s))")
    if a.pdf:
        write_pdf(a.out.resolve(), a.pdf)


if __name__ == "__main__":
    main()
