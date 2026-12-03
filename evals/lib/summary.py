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

"""The published summaries, recomputed from the shipped tables (evals/paper_results/), and the statistics a fresh run
reports with the same code.

accuracy(per_target)   mean best-of-5 TM-score, lDDT, GDT-TS and RMSD of each system and the paired difference
                       Nucleo post-CASP minus the Nucleo CASP fleet, over all targets and the natural / synthetic
                       groups, each with its target-bootstrap interval (lib/stats.cluster_boot) and better / worse
                       counts
confidence(structures) per arm (Nucleo post-CASP on seeds 101-103; the fleet; each fleet member): Spearman of RNA pTM,
                       pTM and pLDDT against TM-score, of pLDDT against lDDT, and the mean biases RNA pTM - TM-score
                       and pLDDT/100 - lDDT, over structures (confidence of the raw structure, accuracy of the relaxed
                       one), each with an interval that resamples targets with all their structures
                       (lib/stats.unit_boot); the length-partialled and median within-target Spearman beside them
members(structures)    the fleet members' differences under one joint target resample, and the pooled fleet minus
                       the mean of its members
agentic(targets)       per Agentic Folding cell (agentic/benchmark/results/<cell>/summary.tsv), the paired difference
                       of best-of-5 TM-score and lDDT, the agent minus the fleet row it was scored against, over all
                       targets and the natural / synthetic groups, with its target-bootstrap interval

    python -m evals summary [--check] [--out FILE]

--check compares every recomputed row with paper_results/summary.tsv to four decimals and exits 1 on a difference.
Rows built from per-residue data (labelled "residue") are not recomputable from the shipped tables and are listed as
such.
"""

import argparse
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from evals.lib import baseline as B
from evals.lib.stats import cluster_boot, unit_boot
from evals.lib.util import EVALS

MEMBERS = ("PDB-1", "PDB-2", "Distilled-1", "Distilled-2", "Distilled-3")
CAL_SEEDS = (101, 102, 103)
ACC = {"tm": "best5_tm", "lddt": "best5_lddt", "gdtts": "best5_gdtts", "rmsd": "best5_rmsd"}
GROUPS = ("all", "natural", "synthetic")
# (key, confidence column, accuracy column, label)
RHO = [
    ("ptm_rna_tm", "ptm_rna", "relaxed_tm", "RNA pTM vs TM-score"),
    ("ptm_tm", "ptm", "relaxed_tm", "pTM (all chains) vs TM-score"),
    ("plddt_tm", "plddt", "relaxed_tm", "pLDDT vs TM-score"),
    ("plddt_lddt", "plddt", "relaxed_lddt_ost", "pLDDT vs lDDT"),
]
BIAS = [
    ("bias_ptm_rna_tm", "ptm_rna", "relaxed_tm", 1, "mean RNA pTM - TM-score"),
    ("bias_plddt_lddt", "plddt", "relaxed_lddt_ost", 100, "mean pLDDT/100 - lDDT"),
]
# summary.tsv quantity -> (statistic key) for the rows the shipped tables recompute
PUBLISHED = {
    "Spearman pLDDT vs lDDT (structure)": "plddt_lddt",
    "Spearman pTM vs TM": "ptm_tm",
    "Spearman ptm_rna vs TM": "ptm_rna_tm",
    "Spearman pLDDT vs lDDT (structure) (confidence_fig)": "plddt_lddt",
    "Spearman pTM vs TM (confidence_fig)": "ptm_tm",
    "Spearman RNA pTM vs TM (structure)": "ptm_rna_tm",
    "Spearman pTM (all chains) vs TM (structure)": "ptm_tm",
    "Spearman pLDDT vs TM (structure)": "plddt_tm",
    "mean RNA pTM - TM (structure)": "bias_ptm_rna_tm",
    "mean pLDDT/100 - lDDT (structure)": "bias_plddt_lddt",
}
MEMBER_KEYS = {
    "rho ptm_rna-tmr": "ptm_rna_tm",
    "rho ptm-tmr": "ptm_tm",
    "rho plddt-tmr": "plddt_tm",
    "rho plddt-lddt": "plddt_lddt",
    "bias ptm_rna-tmr": "bias_ptm_rna_tm",
    "bias plddt-lddt": "bias_plddt_lddt",
}


# ------------------------------------------------------------------ statistics
def rho(x, y):
    """Spearman (average ranks) as the Pearson of the ranks; nan for fewer than 3 values or a constant input."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return np.nan
    rx, ry = rankdata(x) - (len(x) + 1) / 2, rankdata(y) - (len(y) + 1) / 2
    d = np.sqrt((rx * rx).sum() * (ry * ry).sum())
    return float((rx * ry).sum() / d) if d else np.nan


def _residual(a, z):
    zc = z - z.mean()
    v = (zc * zc).sum()
    return a - a.mean() - (zc * (a - a.mean())).sum() / v * zc if v else np.full(len(a), np.nan)


def partial_rho(x, y, size):
    """Spearman of x and y with the length partialled out: ranks residualised on rank(size), then their Spearman."""
    if len(x) < 3:
        return np.nan
    rz = rankdata(size)
    a, b = _residual(rankdata(x), rz), _residual(rankdata(y), rz)
    return rho(a, b) if np.isfinite(a).all() and np.isfinite(b).all() else np.nan


def within_rho(x, y, targets):
    """Median over targets of the within-target Spearman (targets with a constant input left out)."""
    v = [rho(x[targets == t], y[targets == t]) for t in np.unique(targets)]
    v = [r for r in v if np.isfinite(r)]
    return float(np.median(v)) if v else np.nan


def _valid(d, cols):
    return d.dropna(subset=list(cols)).reset_index(drop=True)


def confidence_arm(d, n=10000, seed=0):
    """{key: (value, lo, hi, n structures, n targets)} for one arm's structures; plus partial_<key> and within_<key>
    (no interval). d: plddt, ptm, ptm_rna, relaxed_tm, relaxed_lddt_ost, n_ref_res, target."""
    out = {}
    for key, c, a, _ in RHO:
        s = _valid(d, (c, a))
        if s.empty:
            continue
        x, y, tg = s[c].to_numpy(float), s[a].to_numpy(float), s.target.to_numpy()
        lo, hi = unit_boot(
            np.arange(len(x)), tg, n=n, seed=seed, stat=lambda ii: rho(x[ii.astype(int)], y[ii.astype(int)])
        )
        out[key] = (rho(x, y), lo, hi, len(s), len(set(tg)))
        if "n_ref_res" in s.columns and s.n_ref_res.notna().all():
            out[f"partial_{key}"] = (
                partial_rho(x, y, s.n_ref_res.to_numpy(float)),
                np.nan,
                np.nan,
                len(s),
                len(set(tg)),
            )
        out[f"within_{key}"] = (within_rho(x, y, tg), np.nan, np.nan, len(s), len(set(tg)))
    for key, c, a, scale, _ in BIAS:
        s = _valid(d, (c, a))
        if s.empty:
            continue
        v = (s[c] / scale - s[a]).to_numpy(float)
        lo, hi = unit_boot(v, s.target.to_numpy(), n=n, seed=seed)
        out[key] = (float(v.mean()), lo, hi, len(s), s.target.nunique())
    return out


def arms(structures):
    """{arm name: its structures} of the published structures (or a run's): Nucleo post-CASP on the calibration seeds,
    the fleet, each fleet member."""
    out = {}
    post = structures[structures.model == "nucleo_post_casp"]
    if len(post):
        out["nucleo_post_casp"] = post[post.seed.isin(CAL_SEEDS)]
    fl = structures[structures.model == "nucleo_casp_fleet"]
    if len(fl):
        out["nucleo_casp_fleet"] = fl
        for m in MEMBERS:
            if (fl.member == m).any():
                out[m] = fl[fl.member == m]
    return out


def member_differences(fleet, n=10000, seed=0):
    """{(member a, member b, key): (difference, lo, hi)} and {("fleet", key): (pooled fleet minus mean of members, lo,
    hi)} under one joint target resample (figure script joint())."""
    fl = _valid(fleet, ("ptm_rna", "ptm", "plddt", "relaxed_tm", "relaxed_lddt_ost")).reset_index(drop=True)
    cl = fl.target.to_numpy()
    uc = np.unique(cl)
    groups = list(MEMBERS) + ["fleet"]
    gidx = {
        g: [np.where((cl == c) & ((fl.member == g).to_numpy() if g != "fleet" else True))[0] for c in uc]
        for g in groups
    }
    V = {c: fl[c].to_numpy(float) for c in ("ptm_rna", "ptm", "plddt", "relaxed_tm", "relaxed_lddt_ost")}
    keys = [(k, c, a, None) for k, c, a, _ in RHO] + [(k, c, a, s) for k, c, a, s, _ in BIAS]

    def stat(ii, k):
        x, y = V[k[1]][ii], V[k[2]][ii]
        return rho(x, y) if k[3] is None else float(np.mean(x / k[3] - y))

    full = {(g, k[0]): stat(np.concatenate(gidx[g]), k) for g in groups for k in keys}
    rng = np.random.default_rng(seed)
    reps = {(g, k[0]): np.empty(n) for g in groups for k in keys}
    for i in range(n):
        pick = rng.integers(0, len(uc), len(uc))
        for g in groups:
            ii = np.concatenate([gidx[g][j] for j in pick])
            for k in keys:
                reps[(g, k[0])][i] = stat(ii, k)
    out = {}
    for k in keys:
        for a, b in combinations(MEMBERS, 2):
            d = reps[(a, k[0])] - reps[(b, k[0])]
            lo, hi = np.percentile(d, [2.5, 97.5])
            out[(a, b, k[0])] = (full[(a, k[0])] - full[(b, k[0])], float(lo), float(hi))
        if k[3] is None:
            M = np.array([reps[(m, k[0])] for m in MEMBERS])
            f = np.array([full[(m, k[0])] for m in MEMBERS])
            d = reps[("fleet", k[0])] - M.mean(0)
            lo, hi = np.percentile(d, [2.5, 97.5])
            out[("fleet", k[0])] = (full[("fleet", k[0])] - f.mean(), float(lo), float(hi))
    return out


def accuracy(per_target, targets, n=10000, seed=0):
    """Rows (model, group, quantity, n, value, lo, hi, better, worse) of the accuracy summaries."""
    groups = targets.set_index("target").group
    tab = {m: per_target[per_target.model == m].set_index("target") for m in B.MODELS}
    rows = []
    for g in GROUPS:
        sel = sorted(groups.index if g == "all" else groups.index[groups == g])
        for k, col in ACC.items():
            for m in ("nucleo_casp_fleet", "nucleo_post_casp"):
                x = tab[m].loc[[t for t in sel if t in tab[m].index], col].dropna()
                lo, hi = cluster_boot(x.to_numpy(float), n=n, seed=seed)
                rows.append(
                    dict(model=m, group=g, quantity=f"mean best-of-5 {k}", n=len(x), value=x.mean(), lo=lo, hi=hi)
                )
            both = [t for t in sel if t in tab["nucleo_post_casp"].index and t in tab["nucleo_casp_fleet"].index]
            d = (tab["nucleo_post_casp"].loc[both, col] - tab["nucleo_casp_fleet"].loc[both, col]).dropna()
            lo, hi = cluster_boot(d.to_numpy(float), n=n, seed=seed)
            rows.append(
                dict(
                    model="nucleo_post_casp - nucleo_casp_fleet",
                    group=g,
                    quantity=f"paired difference best-of-5 {k}",
                    n=len(d),
                    value=d.mean(),
                    lo=lo,
                    hi=hi,
                    better=int(((d < 0) if k == "rmsd" else (d > 0)).sum()),
                    worse=int(((d > 0) if k == "rmsd" else (d < 0)).sum()),
                )
            )
    return rows


AGENTIC_DIR = EVALS.parent / "agentic" / "benchmark" / "results"
AGENTIC_CELLS = tuple(f"{a}_{e}" for a in ("claude", "codex") for e in ("low", "medium", "high", "xhigh"))


def agentic(targets, n=10000, seed=0, root=AGENTIC_DIR):
    """Rows (model, group, quantity, n, value, lo, hi, better, worse) of the Agentic Folding summaries: per cell, the
    agent's best-of-5 minus the paired fleet row's, by target."""
    groups = targets.set_index("target").group
    rows = []
    for cell in AGENTIC_CELLS:
        t = pd.read_csv(root / cell / "summary.tsv", sep="\t", keep_default_na=False, na_values=[""])
        t = t.assign(target=t.target.str.lower()).set_index("target")
        for k in ("tm", "lddt"):
            for g in GROUPS:
                sel = sorted(groups.index if g == "all" else groups.index[groups == g])
                d = (
                    t.loc[[x for x in sel if x in t.index], f"agent_{k}"]
                    - t.loc[[x for x in sel if x in t.index], f"fleet_{k}"]
                ).dropna()
                lo, hi = cluster_boot(d.to_numpy(float), n=n, seed=seed)
                rows.append(
                    dict(
                        model=f"{cell} - fleet",
                        group=g,
                        quantity=f"paired difference best-of-5 {k}",
                        n=len(d),
                        value=d.mean(),
                        lo=lo,
                        hi=hi,
                        better=int((d > 0).sum()),
                        worse=int((d < 0).sum()),
                    )
                )
    return rows


# ------------------------------------------------------------------ the published table
def recompute(n=10000, seed=0):
    """Every summary row the shipped tables recompute, keyed like paper_results/summary.tsv."""
    st = B.read("structures.tsv").rename(columns=B.STRUCTURE_COLS)
    out = {}
    for r in accuracy(B.read("per_target.tsv"), B.targets(), n, seed):
        out[("accuracy", r["model"], r["group"], r["quantity"])] = r
    for r in agentic(B.targets(), n, seed):
        out[("agentic", r["model"], r["group"], r["quantity"])] = r
    stats = {name: confidence_arm(d, n, seed) for name, d in arms(st).items()}
    sm = B.summary()
    for r in sm.itertuples():
        key = PUBLISHED.get(r.quantity)
        if r.analysis in ("confidence", "fleet_calibration") and key and key in stats.get(r.model, {}):
            v, lo, hi, ns, nt = stats[r.model][key]
            out[(r.analysis, r.model, r.group, r.quantity)] = dict(value=v, lo=lo, hi=hi, n=ns)
    md = member_differences(st[st.model == "nucleo_casp_fleet"], n, seed)
    for r in sm.itertuples():
        if r.analysis != "fleet_calibration":
            continue
        for lab, key in MEMBER_KEYS.items():
            if r.quantity == f"member difference {lab} (joint bootstrap)":
                a, b = r.model.split(" - ")
                v, lo, hi = md[(a, b, key)]
                out[(r.analysis, r.model, r.group, r.quantity)] = dict(value=v, lo=lo, hi=hi)
            elif r.quantity == f"pooled fleet minus mean of members {lab}":
                v, lo, hi = md[("fleet", key)]
                out[(r.analysis, r.model, r.group, r.quantity)] = dict(value=v, lo=lo, hi=hi)
    return out


def check(rec, tol=5e-5):
    """(rows, failures): every summary.tsv row with its recomputed values and status (pass | fail |
    not_recomputable)."""
    rows, fail = [], 0
    for r in B.summary().itertuples():
        key = (r.analysis, r.model, r.group, r.quantity)
        got = rec.get(key)
        if got is None:
            status = "not_recomputable" if "residue" in r.quantity else "missing"
            fail += status == "missing"
            rows.append(dict(zip(("analysis", "model", "group", "quantity"), key), status=status))
            continue
        bad = []
        for f in ("value", "lo", "hi", "n", "better", "worse"):
            want = getattr(r, f)
            if f not in got or pd.isna(want):
                continue
            if not abs(float(got[f]) - float(want)) <= tol:
                bad.append(f"{f} {got[f]:.6f} != {float(want):.6f}")
        fail += bool(bad)
        rows.append(
            dict(
                zip(("analysis", "model", "group", "quantity"), key),
                status="fail" if bad else "pass",
                value=got["value"],
                note="; ".join(bad),
            )
        )
    return pd.DataFrame(rows), fail


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m evals summary", description=__doc__.split("\n")[0])
    ap.add_argument(
        "--check", action="store_true", help="compare with paper_results/summary.tsv (exit 1 on a difference)"
    )
    ap.add_argument("--out", help="write the recomputed rows (with their check status) to this TSV")
    ap.add_argument("--n", type=int, default=10000, help="bootstrap resamples (10,000 as published)")
    a = ap.parse_args(argv)
    rec = recompute(a.n)
    rows, fail = check(rec)
    if a.out:
        rows.to_csv(a.out, sep="\t", index=False, float_format="%.8f")
    print(rows.status.value_counts().to_string())
    if a.check and fail:
        print(rows[rows.status.isin(["fail", "missing"])].to_string(index=False))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
