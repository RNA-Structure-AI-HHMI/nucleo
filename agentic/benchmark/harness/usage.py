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

"""scores/usage.tsv: per target, the usage of the scored run (score.py canonical(); cost and score describe the same
run): API-equivalent cost, output tokens, GPU-hours. A run scored by the fleet (the agent shipped nothing) is still
listed; the effort study leaves it out of its cost / token / GPU means.
  Claude   Claude Code's total_cost_usd, each session's last (cumulative) value, summed over the run's sessions
           (total_cost_usd and modelUsage are cumulative over a session across --resume; `usage` covers one call).
           Tokens x list price reproduce it to 0.5%. fallback_cost_usd = the part served by claude-opus-5
           (Opus 5.5's safety classifiers decline a request and Claude Code falls back; its cache is per model).
  Codex    reports no cost: every model request in the run's session rollouts ($CODEX_HOME/sessions, token_count
           events, last_token_usage), its guardian subagent included (turn.completed leaves it out), priced at
           the model's list prices (PRICE: per M tokens, uncached input / cached input / output with reasoning, and the
           higher prices for a request over the long-context threshold). Another model needs its own prices in PRICE.
  GPU      LSF "Run time" of each GPU job whose output file is under the run (a queue matching GPU_QUEUE_PATTERN of
           harness.env; one GPU per job, deduplicated by job id); gpu_h100eq_h divides by the queue's runtime ratio to
           H100 (GPU_H100_FACTORS, measured on paired smoke jobs: A100 1.12, H200 1.00); a queue not listed counts as
           H100 (measure it before comparing cells that use it).
  Wall     wall_h: the agent session segments' wall time (start to end of each segment in _harness/segment_*.meta),
           summed; a separate column, not part of the cost or GPU accounting above.
Usage: python harness/usage.py"""

import csv, glob, json, re, sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score import C, TARGETS, canonical  # noqa: E402

AGENT = re.search(r"^AGENT=(\S+)", (C / "config/campaign.env").read_text(), re.M).group(1)
HENV = (C / "config/harness.env").read_text()


def setting(name, default):
    m = re.search(rf"^{name}=['\"]?([^'\"\n]*)", HENV, re.M)
    return m.group(1) if m else default


# model: (short-context prices, long-context prices, input tokens above which a request is long context)
PRICE = {"gpt-6.1-sol": ((2, 0.10, 10), (4, 0.20, 15), 272_000)}
H100 = {q: float(x) for q, x in (kv.split("=") for kv in setting("GPU_H100_FACTORS", "").split())}
GPU_Q = re.compile(setting("GPU_QUEUE_PATTERN", "^gpu_"))
LSF = re.compile(r"Subject: Job (\d+(?:\[\d+\])?): <[^>]*>.*?in queue <([a-z0-9_]+)>.*?Run time :\s+(\d+) sec", re.S)


def gpu(run):
    """GPU-hours of a run from the LSF job reports in its files: (total, H100-equivalent)."""
    seen, h, h100 = set(), 0.0, 0.0
    for f in run.rglob("*"):
        if not f.is_file() or f.suffix not in (".out", ".log", ".err", ".txt") or f.stat().st_size > 20_000_000:
            continue
        for jid, q, sec in LSF.findall(f.read_text(errors="ignore")):
            if GPU_Q.search(q) and jid not in seen:
                seen.add(jid)
                h += int(sec) / 3600
                h100 += int(sec) / 3600 / H100.get(q, 1.0)
    return h, h100


def claude(run):
    """(cost in USD, cost of the fallback model, output tokens) of a Claude Code run; None without results."""
    last = {}
    for j in sorted(run.glob("_harness/segment_*.jsonl")):
        for line in open(j, errors="ignore"):
            if '"type":"result"' not in line:
                continue
            try:
                d = json.loads(line)
            except ValueError:
                continue
            s = d.get("session_id")
            if s not in last or d.get("total_cost_usd", 0) >= last[s].get("total_cost_usd", 0):
                last[s] = d
    if not last:
        return None
    mu = [u for d in last.values() for u in (d.get("modelUsage") or {}).items()]
    return (
        sum(d.get("total_cost_usd", 0) for d in last.values()),
        sum(u.get("costUSD", 0) for m, u in mu if m == "claude-opus-5"),
        sum(u.get("outputTokens", 0) for _, u in mu),
    )


def codex(run):
    """(cost in USD, 0.0, output tokens) of a Codex run, priced from its session rollouts, in the shape claude()
    returns (Codex has no fallback model); None when the run made no request."""
    homes = set()
    for m in run.glob("_harness/segment_*.meta"):
        homes |= set(re.findall(r"codex_home (\S+)", m.read_text()))
    model = re.search(r"model (\S+)", next(run.glob("_harness/segment_1.meta")).read_text()).group(1)
    short, long_, cut = PRICE[model]
    cost = out = n = 0
    for h in homes:
        for r in glob.glob(h + "/sessions/**/*.jsonl", recursive=True):
            prev = None
            for line in open(r, errors="ignore"):
                if '"token_count"' not in line:
                    continue
                try:
                    info = (json.loads(line).get("payload") or {}).get("info")
                except ValueError:
                    continue
                if not info or info["total_token_usage"] == prev:
                    continue
                prev = info["total_token_usage"]
                u = info["last_token_usage"]
                n += 1
                i, c, o = u["input_tokens"], u["cached_input_tokens"], u["output_tokens"]
                p = long_ if i > cut else short
                cost += ((i - c) * p[0] + c * p[1] + o * p[2]) / 1e6
                out += o
    return (cost, 0.0, out) if n else None  # no request: refused at the start, no token record


def wall(run):
    """Hours from start to end of each session segment, summed (a segment without an end line is left out)."""
    h = 0.0
    for m in run.glob("_harness/segment_*.meta"):
        t = m.read_text()
        a, b = re.search(r"^start (\S+)", t, re.M), re.search(r"^end (\S+)", t, re.M)
        if a and b:
            h += (datetime.fromisoformat(b.group(1)) - datetime.fromisoformat(a.group(1))).total_seconds() / 3600
    return h


rows = []
for t in TARGETS:
    run, src = canonical(t)
    if run is None:
        continue
    u = (claude if AGENT == "claude" else codex)(run)
    h, h100 = gpu(run)
    rows.append(
        dict(
            target=t,
            run=run.name,
            src=src,
            cost_usd=round(u[0], 3) if u else "",
            fallback_cost_usd=round(u[1], 3) if u else "",
            tok_output=int(u[2]) if u else "",
            gpu_h=round(h, 3),
            gpu_h100eq_h=round(h100, 3),
            wall_h=round(wall(run), 3),
        )
    )
with open(C / "scores/usage.tsv", "w") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
print(len(rows), "targets ->", C / "scores/usage.tsv")
