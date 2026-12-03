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

"""Score every arm of a blind set and compare them.

  python blind_eval/summarize.py SET score [--nshard 4]
      list the top 5 of every arm and target not yet scored (the relaxed copy when the arm relaxed, else the raw
      structure; a failed relax falls back to the raw one and is counted), then submit `benchmark/scoring score batch`
      as an LSF array and a dependent job that runs `report`
  python blind_eval/summarize.py SET report [--baseline fleet] [--agentic NAME=CAMPAIGN_DIR ...]
      SET/report/per_target.tsv and SET/report/summary.md: per arm and target best-of-5 and top-1 TM, best-of-5 lDDT
      (benchmark/scoring: TM = tm, lDDT = OST stereochecked lddt_ost, vs the target's reference); per arm the mean and
      median over the targets every arm has; paired differences against the baseline arm. An agentic benchmark
      campaign run on this set (new_campaign.sh --inputs SET/inputs) joins as an arm from its scores/summary.tsv.
Targets staged without an MSA or templates are flagged (their inputs' MANIFEST.tsv)."""

import argparse, csv, gzip, json, os, statistics as st, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "benchmark"))  # scoring.score: the score-row check shared with `score batch`


def targets(S):
    return {r["target"]: r for r in csv.DictReader(open(S / "inputs/targets.tsv"), delimiter="\t")}


def num(x):
    """A score cell as a float; the scorer writes a failed metric as "" (contract.to_row), never as a zero."""
    return float(x) if x not in (None, "", "None") else None


def picks(S):
    """(arm, target, rank, path, relax_fallback) for every arm's top 5. A relax that failed still writes a .refined.cif
    (the RNA-stripped raw structure); its refinement_stats.json status says so and it counts as a fallback."""
    out = []
    for A in sorted((S / "arms").iterdir()):
        env = dict(l.strip().split("=", 1) for l in open(A / "arm.env") if "=" in l)
        for T in targets(S):
            m = A / T / T / "fleet_top_5_by_plddt/manifest.tsv"
            if not m.exists():
                continue
            for r in csv.DictReader(open(m), delimiter="\t"):
                raw = Path(r["cif"])
                ref = raw.parent / "refined" / f"{raw.stem}.refined.cif"
                relaxed = env.get("POSTPROCESS") == "openmm"
                st = raw.parent / "refined" / f"{raw.stem}.refinement_stats.json"
                ok = relaxed and ref.exists() and (not st.exists() or json.load(open(st)).get("status", "ok") == "ok")
                use, fb = (ref, False) if ok or (relaxed and ref.exists()) else (raw, relaxed)
                fb = fb or (relaxed and not ok)
                out.append((A.name, T, int(r["rank"]), str(use), fb))
    return out


def scored(sc):
    """id -> its score rows, in file and line order (a re-score appends)."""
    out = {}
    for f in sorted(sc.glob("scores_*.jsonl")):
        for l in open(f):
            r = json.loads(l)
            out.setdefault(r["id"], []).append(r)
    return out


def blank_mmseqs(S, T):
    """True when target T has no templates_user/ and every CSV in its templates_mmseqs/ is header-only (the search
    found nothing that passed; fleet_predict.py then runs every member template-free)."""
    D = S / "inputs" / T
    if (D / "templates_user").is_dir() or not (D / "templates_mmseqs").is_dir():
        return False
    csvs = sorted((D / "templates_mmseqs").glob("*.templates.csv*"))

    def n_rows(p):
        with (gzip.open(p, "rt") if p.suffix == ".gz" else open(p)) as f:
            return sum(1 for line in f if line.strip()) - 1

    return bool(csvs) and all(n_rows(p) <= 0 for p in csvs)


def pick_row(rows, model, reference):
    """The row to use for one pick: the last score of these exact files (paths and sha256 of model and reference,
    benchmark/scoring/score.py row_current), else the last error row for these paths, else none (a stale score of
    another model or reference, by path or content, is no score)."""
    from scoring.score import file_sha256, row_current

    ms, rs = file_sha256(model), file_sha256(reference)
    rows = rows or []
    for r in reversed(rows):
        if row_current(r, model, reference, ms, rs):
            return r
    for r in reversed(rows):
        if r.get("error") and r.get("model_path") == str(model) and r.get("reference_path") == str(reference):
            return r
    return {}


def score(S, a):
    """`score`: list the top-5 structures not yet scored and submit their scoring as an LSF array, followed by
    `report`."""
    sc = S / "report/scores"
    sc.mkdir(parents=True, exist_ok=True)
    tg, rows, cur = targets(S), [], scored(sc)
    for arm, T, k, p, _ in picks(S):
        i = f"{arm}/{T}/rank_{k:02d}"
        r = pick_row(cur.get(i), p, tg[T]["reference"])
        if not r or r.get("error"):
            rows.append(dict(id=i, model=p, reference=tg[T]["reference"]))
    with open(sc / "list.tsv", "w") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "model", "reference"], delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "structures to score")
    if not rows:
        return report(S, a)
    # -q / -P from $NUCLEO_CPU_QUEUE / $NUCLEO_LSF_PROJECT when set; the jobs inherit this shell's NUCLEO_* variables
    site = []
    for flag, var in (("-q", "NUCLEO_CPU_QUEUE"), ("-P", "NUCLEO_LSF_PROJECT")):
        if os.environ.get(var):
            site += [flag, os.environ[var]]
    n, py = a.nshard, sys.executable
    env = f"cd {REPO} && export OMP_NUM_THREADS=1 PYTHONPATH={REPO} && "
    tag = "bls_" + S.name
    subprocess.run(
        [
            "bsub",
            *site,
            "-n",
            "1",
            "-W",
            "6:00",
            "-J",
            f"{tag}[1-{n}]",
            "-o",
            str(sc / "shard.%J.%I.out"),
            "bash",
            "-c",
            env + f"cd benchmark && {py} -m scoring.score batch --list {sc}/list.tsv --out {sc} --nshard {n}",
        ],
        check=True,
    )
    extra = f" --baseline {a.baseline}" + "".join(f" --agentic {x}" for x in a.agentic)
    subprocess.run(
        [
            "bsub",
            *site,
            "-n",
            "1",
            "-W",
            "0:30",
            "-J",
            tag + "_report",
            "-w",
            f"ended({tag})",
            "-o",
            str(S / "report/report.%J.out"),
            "bash",
            "-c",
            env + f"{py} blind_eval/summarize.py {S} report{extra}",
        ],
        check=True,
    )
    print("report lands in", S / "report/summary.md")


def report(S, a):
    """`report`: write SET/report/per_target.tsv and summary.md from the scored structures."""
    tg = targets(S)
    sc = scored(S / "report/scores")
    pk = {(arm, T, k): (p, x) for arm, T, k, p, x in picks(S)}
    fb = {key: v[1] for key, v in pk.items()}
    rows = []
    for arm in sorted({k[0] for k in fb}):
        for T in tg:
            ks = sorted(k for (x, t, k) in fb if x == arm and t == T)
            if not ks:
                continue
            rs = [pick_row(sc.get(f"{arm}/{T}/rank_{k:02d}"), pk[(arm, T, k)][0], tg[T]["reference"]) for k in ks]
            tm = [num(r.get("tm")) for r in rs]
            ld = [num(r.get("lddt_ost")) for r in rs]
            ok = [v for v in tm if v is not None]
            okl = [v for v in ld if v is not None]
            rows.append(
                dict(
                    target=T,
                    arm=arm,
                    n_picks=len(ks),
                    n_tm=len(ok),
                    complete=len(ks) == 5 and len(ok) == 5 and len(okl) == 5,
                    best5_tm=max(ok) if ok else None,
                    top1_tm=tm[0],
                    best5_lddt=max(okl) if okl else None,
                    relax_fallback=sum(fb[(arm, T, k)] for k in ks),
                    errors="; ".join(sorted({r.get("error", "") for r in rs if r.get("error")})),
                    flags=tg[T].get("notes", ""),
                )
            )
    for spec in a.agentic:
        name, cdir = spec.split("=", 1)
        for r in csv.DictReader(open(Path(cdir) / "scores/summary.tsv"), delimiter="\t"):
            if r["target"] in tg:
                f = lambda x: float(x) if x not in ("", "None") else None
                rows.append(
                    dict(
                        target=r["target"],
                        arm=name,
                        n_picks=5 if r["src"] != "fleet" else 0,
                        n_tm=None,
                        complete=r["src"] != "fleet",
                        best5_tm=f(r["agent_tm"]) if r["src"] != "fleet" else None,
                        top1_tm=None,
                        best5_lddt=f(r["agent_lddt"]) if r["src"] != "fleet" else None,
                        relax_fallback=None,
                        errors="" if r["src"] != "fleet" else "agent shipped no bundle",
                        flags=r["src"],
                    )
                )
    if not rows:
        raise SystemExit("no arm has a top 5 yet: nothing to report")
    out = S / "report"
    out.mkdir(exist_ok=True)
    with open(out / "per_target.tsv", "w") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    arms = sorted({r["arm"] for r in rows}, key=lambda x: (x != a.baseline, x))
    val = {(r["arm"], r["target"]): r for r in rows}
    # every mean over the same targets: those with a complete top 5 (5 picks, all scored) in every arm
    common = [
        T
        for T in tg
        if all(
            val.get((x, T), {}).get("complete")
            and val[(x, T)].get("best5_tm") is not None
            and val[(x, T)].get("best5_lddt") is not None
            for x in arms
        )
    ]
    L = [
        f"# Blind set {S.name}: {len(tg)} targets, {len(common)} scored in every arm\n",
        "Best-of-5 per target (the arm's top 5 by its ranker, relaxed), then the mean / median over those targets. "
        "TM = benchmark/scoring `tm`, lDDT = OST stereochecked `lddt_ost`, both against each target's reference.\n",
        "| arm | mean best-of-5 TM | median | mean top-1 TM | mean best-of-5 lDDT | relax fallbacks |",
        "|---|---|---|---|---|---|",
    ]
    for x in arms:
        b = [val[(x, T)]["best5_tm"] for T in common]
        t1 = [val[(x, T)]["top1_tm"] for T in common if val[(x, T)]["top1_tm"] is not None]
        lv = [val[(x, T)]["best5_lddt"] for T in common if val[(x, T)]["best5_lddt"] is not None]
        fbn = sum(val[(x, T)]["relax_fallback"] or 0 for T in common)
        m = lambda v, f=st.mean: f"{f(v):.3f}" if v else "n/a"  # an agentic arm has no top-1 / relax record
        L.append(f"| {x} | {m(b)} | {m(b, st.median)} | {m(t1)} | {m(lv)} | {fbn} |")
    if a.baseline in arms and len(arms) > 1:
        L += ["", f"Paired against `{a.baseline}` (best-of-5 TM; targets differing by 0.05 or more listed):", ""]
        for x in arms[1:]:
            d = sorted(((val[(x, T)]["best5_tm"] - val[(a.baseline, T)]["best5_tm"], T) for T in common))
            if d:
                L.append(
                    f"- `{x}`: mean {st.mean(v for v, _ in d):+.3f}, median {st.median(v for v, _ in d):+.3f}, better on "
                    f"{sum(v > 0.02 for v, _ in d)}, worse on {sum(v < -0.02 for v, _ in d)} (|d| > 0.02) of {len(d)}; "
                    + ", ".join(f"{T} {v:+.2f}" for v, T in d if abs(v) >= 0.05)
                )
    miss = [T for T in tg if T not in common]
    short = [
        f"{x}/{T} ({val[(x, T)]['n_picks']} picks, {val[(x, T)]['n_tm']} scored)"
        for (x, T) in val
        if not val[(x, T)].get("complete") and val[(x, T)].get("n_tm") is not None
    ]
    flagged = [f"{T}: {tg[T]['notes']}" for T in tg if tg[T].get("notes")]
    flagged += [f"{T}: the MMseqs2 search staged no template (arms on templates_mmseqs/ ran template-free)"
                for T in tg if blank_mmseqs(S, T)]
    L += [
        "",
        f"Not in every arm, or incomplete in one (left out of the means): {', '.join(miss) or 'none'}.",
        f"Incomplete top 5 (a failed member, relax or score): {'; '.join(short) or 'none'}.",
        f"Staging notes (no MSA / no templates, or no template found): {'; '.join(flagged) or 'none'}.",
        "",
        "A small set is noisy: two runs of the same arm differ by up to a few hundredths of TM per target, so read a "
        "mean difference of about 0.01 as no difference, and look at the per-target table before concluding.",
    ]
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("set_dir")
    ap.add_argument("cmd", choices=["score", "report"])
    ap.add_argument("--nshard", type=int, default=4)
    ap.add_argument("--baseline", default="fleet")
    ap.add_argument("--agentic", action="append", default=[], help="NAME=CAMPAIGN_DIR (repeatable)")
    a = ap.parse_args()
    S = Path(a.set_dir).resolve()
    sys.exit((score if a.cmd == "score" else report)(S, a) or 0)
