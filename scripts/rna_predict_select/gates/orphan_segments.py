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

"""orphan_segments: dangling untemplated segments (GATE-06).

Global gates (contacts, Rg, core RMSD) cannot see a local defect: a stretch with no template can hang free in
solvent while the molecule still reads as compact. A residue of a segment is an ORPHAN when its closest
heavy-atom distance to anything outside the segment's own run (the segment plus --flank residues each side,
along the chain) exceeds --cut (default 5 A). Calibrate --cut and the allowed count on an experimental
structure of the target class before gating.

Segments come from --segment selections (one run each, file numbering), or from a template CSV
(--template-csv CHAIN=path, .csv or .csv.gz): every run of residues with no template coordinates in any slot (empty, NaN or
the -1e8 sentinel) is a segment. Template CSV rows are 1-based positions along the chain; they map to the
chain's nucleotides in file order.

Per structure: n_orphan, worst (largest closest-distance over checked residues, A), orphans (labels),
per_segment (orphan count per segment).

Usage:
  python orphan_segments.py model.pdb --segment A:104-115 [--cut 5.0] [--flank 3]
  python orphan_segments.py --pool pool.tsv --template-csv A=template_A.templates.csv --out orphans.tsv
"""

from __future__ import annotations
import argparse, csv, gzip, math, os, sys


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _structure as S


def untemplated_runs(csv_path):
    """[(lo, hi)] 1-based positions of the runs with no template coordinates (.csv or .csv.gz)."""
    bare = []
    opener = gzip.open if str(csv_path).endswith(".gz") else open
    with opener(csv_path, "rt") as f:
        for row in csv.DictReader(f):
            vals = [v for k, v in row.items() if k and k[:2] in ("x_", "y_", "z_")]
            has = False
            for v in vals:
                try:
                    x = float(v)
                except (TypeError, ValueError):
                    continue
                if not math.isnan(x) and x > -1e7:
                    has = True
                    break
            if not has:
                bare.append(int(row["resid"]))
    runs = []
    for p in sorted(bare):
        if runs and p == runs[-1][1] + 1:
            runs[-1][1] = p
        else:
            runs.append([p, p])
    return [tuple(r) for r in runs]


def measure(path, segments=(), templates=(), cut=5.0, flank=3):
    """The orphan columns of one structure: residues of each segment whose closest heavy atom outside the
    segment's run (plus `flank` residues each side) is farther than `cut` A; their count, labels, the largest
    such distance, and the count per segment.
    """
    res = S.read(path)
    segs = []  # (name, chain, [indices into the chain's nucleotides])
    for spec in segments:
        rr = S.select(res, spec, ("nuc",))
        ch = rr[0].chain
        if any(r.chain != ch for r in rr):
            raise ValueError(f"segment {spec} spans chains")
        nucs = S.chain_residues(res, ch)
        segs.append((spec, ch, [nucs.index(r) for r in rr]))
    for ch, runs in templates:
        nucs = S.chain_residues(res, ch)
        for lo, hi in runs:
            if hi > len(nucs):
                raise ValueError(f"template run {ch}:{lo}-{hi} is past chain {ch}'s {len(nucs)} nucleotides")
            segs.append((f"{ch}:{lo}-{hi}", ch, list(range(lo - 1, hi))))
    worst, orphans, per = 0.0, [], []
    for name, ch, idx in segs:
        nucs = S.chain_residues(res, ch)
        shell = set(id(nucs[k]) for k in range(max(0, min(idx) - flank), min(len(nucs), max(idx) + flank + 1)))
        outside = S.coords([r for r in res if id(r) not in shell])
        n = 0
        for k in idx:
            d = S.min_dist(S.coords([nucs[k]]), outside)[0]
            worst = max(worst, d)
            if d > cut:
                n += 1
                orphans.append(nucs[k].label())
        per.append(f"{name}:{n}")
    return {
        "n_segments": len(segs),
        "n_orphan": len(orphans),
        "worst": worst,
        "orphans": ",".join(orphans) or "-",
        "per_segment": ";".join(per) or "-",
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    S.add_io_args(ap)
    ap.add_argument("--segment", action="append", default=[], help="one run as a selection; repeat")
    ap.add_argument(
        "--template-csv",
        action="append",
        default=[],
        help="CHAIN=path of a template CSV; its untemplated runs become segments; repeat per chain",
    )
    ap.add_argument("--cut", type=float, default=5.0, help="orphan distance (A)")
    ap.add_argument("--flank", type=int, default=3, help="residues each side of a run excluded as its own")
    a = ap.parse_args()
    templates = []
    for t in a.template_csv:
        ch, sep, p = t.partition("=")
        if not sep:
            sys.exit(f"ERROR --template-csv {t!r}: write CHAIN=path")
        templates.append((ch, untemplated_runs(p)))
        print(f"{p}: untemplated runs {templates[-1][1]}", file=sys.stderr)
    if not a.segment and not any(r for _, r in templates):
        sys.exit("ERROR: no segments (give --segment, or a template CSV with untemplated runs)")
    rows = S.run_all(measure, S.inputs(a), a.workers, segments=a.segment, templates=templates, cut=a.cut, flank=a.flank)
    S.write_tsv(rows, a.out)


if __name__ == "__main__":
    main()
