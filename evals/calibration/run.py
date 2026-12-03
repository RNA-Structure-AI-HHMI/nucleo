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

"""calibration: does a card's confidence track the accuracy of its relaxed structures? (README.md, this directory)

No GPU and no relax of its own. The structures are the ones structure_internal and structure_external produced for the
same card (each source run aggregated, integrity ok, under the protocol's current eval sha), every one already relaxed
and scored there. Confidence is read from the raw structure (pLDDT, pTM, RNA pTM, gPDE), accuracy from the relaxed one
(TM-score, lDDT). A checkpoint contributes its seeds 101-103 (15 structures per target); a fleet all its 75 per target
and each member its 15, as the paper's analyses.

The statistics are evals/lib/summary.py confidence_arm(), the code that recomputes the published numbers: Spearman over
structures with a target-bootstrap interval (a target's structures resampled together), the length-partialled and
median within-target Spearman, and the mean biases. A fresh run covers only the targets whose references resolve (the
27 external and the five internal ones that ship, unless a private reference folder is set), so every row carries its
n and its target counts, and compare() reads the published structures recomputed on the same targets, never the
60-target numbers, with evals/compare_baseline/'s structures for the targets rescored against the shipped references
(the `rescored` column names them).
"""

import json

import numpy as np
import pandas as pd

from evals.lib import baseline as B
from evals.calibration import rna_ptm
from evals.lib.context import Ctx
from evals.lib.summary import BIAS, CAL_SEEDS, RHO, confidence_arm

COLS = ["arm", "quantity", "statistic", "value", "lo", "hi", "n_structures", "n_targets", "n_internal", "n_external"]
LABEL = {k: lab for k, _, _, lab in RHO} | {k: lab for k, _, _, _, lab in BIAS}


def tasks(card, protocol, ctx):
    """No GPU work: the structures come from the source evals (collect)."""
    return []


def source(name, card, protocol, ctx):
    """The source eval's run of this card, refused unless aggregated with integrity ok under the current eval sha."""
    src = Ctx(name, card, protocol, ctx.executor, ctx.queues)
    run, integ = src.run_json(), src.run_dir / "integrity.json"
    bad = []
    if run is None or not integ.exists():
        bad.append("no run.json / integrity.json (run its aggregate stage first)")
    else:
        if run.get("eval_sha") != protocol.eval_sha(name):
            bad.append("made under another protocol eval sha")
        if not json.loads(integ.read_text())["ok"]:
            bad.append("integrity not ok")
    if bad:
        raise SystemExit(f"calibration source {name}: {src.run_dir}: " + "; ".join(bad))
    return src


def collect(card, protocol, ctx):
    """The source evals' scored structures of this card (a checkpoint: seeds 101-103), with `group` = the source part."""
    frames = []
    for group, name in ctx.cfg["sources"].items():
        src = source(name, card, protocol, ctx)
        st = pd.read_csv(
            src.run_dir / "scored_structures.tsv",
            sep="\t",
            keep_default_na=False,
            na_values=[""],
            dtype={"target": str, "member": str},
        ).fillna({"member": ""})
        if card.kind == "checkpoint":
            st = st[st.seed.isin(ctx.cfg["checkpoint_seeds"])]
        frames.append(st.assign(group=group, source_eval=name))
    return pd.concat(frames, ignore_index=True)


def score(card, protocol, ctx, shard, n_shards):
    """Nothing to score: collect joined the source evals' relaxed scores."""
    print("calibration: no scoring stage (the source evals scored every structure)")


def failed_models(card, protocol, ctx):
    return []


def arms(df, card):
    """{arm: structures}: the card, and for a fleet each member."""
    out = {card.id: df}
    if card.kind == "fleet":
        for m in sorted(set(df.member) - {""}):
            out[m] = df[df.member == m]
    return out


def table(df, card, n=10000, seed=0):
    """The calibration rows of a structures table: one per arm x quantity x statistic."""
    rows = []
    groups = df.groupby("target").group.first()
    for arm, d in arms(df, card).items():
        if not rna_ptm.check(d, arm):
            d = d.drop(columns=[rna_ptm.KEY], errors="ignore").assign(**{rna_ptm.KEY: np.nan})
        for key, (v, lo, hi, ns, nt) in confidence_arm(d, n, seed).items():
            stat, base = (
                ("partial", key[8:])
                if key.startswith("partial_")
                else (("within", key[7:]) if key.startswith("within_") else ("pooled", key))
            )
            stat = "mean" if base.startswith("bias_") else stat
            t = set(d.target)
            rows.append(
                dict(
                    arm=arm,
                    quantity=LABEL[base],
                    statistic=stat,
                    value=v,
                    lo=lo,
                    hi=hi,
                    n_structures=ns,
                    n_targets=nt,
                    n_internal=int((groups.loc[sorted(t)] == "internal").sum()),
                    n_external=int((groups.loc[sorted(t)] == "external").sum()),
                )
            )
    return pd.DataFrame(rows, columns=COLS)


def aggregate(card, protocol, ctx):
    """The calibration table of a run, from its structures.tsv, with the protocol's bootstrap settings."""
    df = pd.read_csv(
        ctx.run_dir / "structures.tsv",
        sep="\t",
        keep_default_na=False,
        na_values=[""],
        dtype={"target": str, "member": str},
    ).fillna({"member": ""})
    bs = protocol["bootstrap"]
    return table(df, card, bs["n"], bs["seed"])


def published(card, targets, against=None, rescored=False):
    """The published structures of the card's model (or `against`) on `targets`, in a run's columns; rescored: with
    compare_baseline/'s structures in place of the published ones of its targets."""
    model = against or card.id
    st = (B.compare_structures if rescored else B.structures)(model, only=targets)
    if model == "nucleo_post_casp":
        st = st[st.seed.isin(CAL_SEEDS)]
    cell = B.targets().set_index("target").cell
    return st.assign(
        group=["internal" if cell[t] == "eval_internal" else "external" for t in st.target], member=st.member.fillna("")
    )


def compare(card, protocol, ctx, against=None):
    """Rows: the run's calibration and the published structures recomputed on the same targets, side by side."""
    run = pd.read_csv(ctx.run_dir / "per_target.tsv", sep="\t")
    df = pd.read_csv(
        ctx.run_dir / "structures.tsv",
        sep="\t",
        keep_default_na=False,
        na_values=[""],
        dtype={"target": str, "member": str},
    ).fillna({"member": ""})
    bs = protocol["bootstrap"]
    pub = table(published(card, sorted(set(df.target)), against, rescored=True), card, bs["n"], bs["seed"])
    if against:
        pub["arm"] = pub.arm.replace({against: card.id})
    m = run.merge(pub, on=["arm", "quantity", "statistic"], how="left", suffixes=("", "_published"))
    m["delta"] = m.value - m.value_published
    n_int, n_ext = int(run.n_internal.max()), int(run.n_external.max())
    m["label"] = (
        f"fresh calibration, n = {n_int + n_ext} ({n_ext} external, {n_int} internal), not the " f"paper's 60"
        if n_int + n_ext < 60
        else "the paper's 60 targets"
    )
    m["rescored"] = ",".join(t for t in B.rescored() if t in set(df.target))
    return m
