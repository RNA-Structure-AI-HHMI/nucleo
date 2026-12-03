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

"""Score a campaign's shipped bundles against the evaluation references, next to the Nucleo CASP fleet.
  list     scores/list.tsv: bundle/{expert,base}/rank_0[1-5].pdb of every ended run without a usable score row (or
           without an OST lDDT), with the target's reference: the evals' public target tables
           (checkout/evals/structure_{internal,external}/targets.tsv: target, deposit, reference, reference_sha256; the
           one-copy targets 9G4Q, 9HRD, 9M6C and 9M6D are scored as monomers, rows <id>mono); a row with a blank
           reference resolves through the private reference manifest $NUCLEO_INTERNAL_EVAL_DIR/references.tsv
           (target, file, sha256). A blind set staged by blind_eval/stage.py: each target's `reference` column of
           inputs/targets.tsv instead (blind_eval/summarize.py report --agentic compares the campaign with the set's
           own arms).
  summary  scores/summary.tsv: per target the scored run (canonical(): the latest rep with a full EXPERT bundle, else
           the latest with a full BASE bundle, else the latest; an EXPERT bundle under a do-not-ship marker,
           bundle/DO_NOT_SHIP.md, does not count), src (expert / base / fleet: every rep ended and none left a full
           bundle, scored by the fleet's prediction / pending: no rep started yet, a rep still running or a resume
           queued, left out of every mean), best-of-5 TM and OST lDDT (agent_lddt_n: how many of the 5 have an lDDT;
           agent_lddt stays empty, and out of the lDDT means, until all 5 have one), and the published best-of-5 of the
           Nucleo CASP fleet (fleet_*) and of Nucleo post-CASP (postcasp_*) from the evals' paper results
           (PAPER_PER_TARGET); prints agent minus each. Exits 1 while a target is pending or a bundle is not fully
           scored, so a partial summary is never read as final.
A score row is valid for its model file's sha256, its reference file's sha256 and the scorer's identity (score_files.py
scorer_identity(), the code of the checkout's benchmark/scoring, or of $BENCH when set: set it for the whole score.sh);
the next `list` scores a model again when its row's model or reference has changed since (a resume that rewrote the
bundle), a different scorer wrote the row, the row has no TM, or its OST lDDT failed (its TM still counts meanwhile).
Every reference is checked against its pinned sha256 (reference_sha256); a missing or changed reference stops `list`.
The scoring itself: score_files.py on LSF (score.sh).
Usage: python harness/score.py list|summary"""

import csv, hashlib, json, os, re, subprocess, sys
from pathlib import Path

C = Path(__file__).resolve().parent.parent
CHECKOUT = C / "checkout"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_files import cache_key, file_sha256, num, scorer_identity  # noqa: E402

RUNS, OUT = C / "runs", C / "scores"
TARGETS = [r["target"] for r in csv.DictReader(open(C / "inputs/targets.tsv"), delimiter="\t")]
# The published per-target table the summary compares with, and the model key of each comparison label.
PAPER_PER_TARGET = CHECKOUT / "evals/paper_results/per_target.tsv"
PAPER_MODELS = {"fleet": "nucleo_casp_fleet", "postcasp": "nucleo_post_casp"}


def resolve(ref):
    """A reference path: ${VARS} expanded, a relative path read against the campaign checkout."""
    p = Path(os.path.expandvars(ref))
    return p if p.is_absolute() else CHECKOUT / p


def private_refs():
    """{target: (path, sha256)} from $NUCLEO_INTERNAL_EVAL_DIR/references.tsv, the references that do not ship."""
    d = os.environ.get("NUCLEO_INTERNAL_EVAL_DIR")
    f = Path(d) / "references.tsv" if d else None
    if not f or not f.exists():
        return {}
    return {
        r["target"].lower(): (str(Path(d) / r["file"]), r["sha256"]) for r in csv.DictReader(open(f), delimiter="\t")
    }


def refs(check=False):
    """{target: (eval, reference path)}; with check, every reference a campaign target needs must exist and match its
    pinned sha256."""
    d, pins, priv = {}, [], private_refs()
    for ev in ("structure_internal", "structure_external"):
        for r in csv.DictReader(open(CHECKOUT / f"evals/{ev}/targets.tsv"), delimiter="\t"):
            t = r["target"].lower()
            p = str(resolve(r["reference"])) if r.get("reference") else priv.get(t, ("", None))[0]
            d[t] = (ev.split("_")[1], p)
            pins.append((t, p, r.get("reference_sha256")))
    for r in csv.DictReader(open(C / "inputs/targets.tsv"), delimiter="\t"):  # a blind set (blind_eval/stage.py)
        if r.get("reference"):
            d[r["target"].lower()] = (r.get("part") or "blind", str(resolve(r["reference"])))
    if check:
        want, bad = {t.lower() for t in TARGETS}, []
        for t in sorted(want - set(d)):
            bad.append(f"{t}: no reference row")
        for t, p, h in pins:
            if t not in want or d[t][1] != p:
                continue
            if not p:
                bad.append(f"{t}: reference not available (set NUCLEO_INTERNAL_EVAL_DIR for the private references)")
            elif not Path(p).exists():
                bad.append(f"{t}: missing {p}")
            elif h and hashlib.sha256(Path(p).read_bytes()).hexdigest() != h:
                bad.append(f"{t}: sha256 differs from the pinned one: {p}")
        if bad:
            sys.exit("reference check failed:\n  " + "\n  ".join(bad))
    return d


ACTIVE = ("PEND", "RUN", "PSUSP", "USUSP", "SSUSP")


def job_state(job):
    return subprocess.run(["bjobs", "-noheader", "-o", "stat", job], capture_output=True, text=True).stdout.strip()


def ended(run):
    """The run's latest segment ended: its meta has an end line (run_agent.sh writes one on exit, kill included), or
    its LSF job is gone (a node loss leaves no line; it then counts as ended, as killed). A resume submitted by
    resume.sh (segment_<n>.queued, removed by run_agent.sh when it starts) whose job is still in LSF keeps it open."""
    for q in run.glob("_harness/segment_*.queued"):
        job = re.search(r"^job (\d+)", q.read_text())
        if job and job_state(job.group(1)) in ACTIVE:
            return False
    metas = sorted(run.glob("_harness/segment_*.meta"), key=lambda p: int(p.stem.split("_")[1]))
    if not metas:
        return False
    t = metas[-1].read_text()
    if "\nend " in t:
        return True
    job = re.search(r" job (\d+) ", t)
    return (job_state(job.group(1)) if job else "") not in ACTIVE


def withheld(run):
    """The run's workflow decided not to ship its EXPERT bundle (skill step 14: bundle/DO_NOT_SHIP.md)."""
    return (run / "bundle" / "DO_NOT_SHIP.md").exists()


def canonical(t):
    """The run of a target that is scored and what is scored: the latest ended rep with five expert
    structures, else five base structures, else the fleet; "pending" while a rep is still running."""
    allreps = list((RUNS / t).glob("rep*"))
    reps = sorted((r for r in allreps if ended(r)), key=lambda r: int(r.name[3:]))
    if len(reps) < len(allreps):  # a rep still running: its result is not known yet
        return max(allreps, key=lambda r: int(r.name[3:])), "pending"
    for b in ("expert", "base"):
        full = [
            r
            for r in reps
            if len(list((r / "bundle" / b).glob("rank_0[1-5].pdb"))) == 5 and not (b == "expert" and withheld(r))
        ]
        if full:
            return full[-1], b
    # no rep at all: never started (a fleet fallback needs an attempt that ended without a bundle)
    return (reps[-1], "fleet") if reps else (None, "pending")


_sha = {}


def sha256(p):
    if p not in _sha:
        _sha[p] = file_sha256(p)
    return _sha[p]


def scored(rf):
    """(id -> its usable score row, id -> why it has no usable row or no lDDT). A row counts only for the model file as
    it is now, the target's current reference (rf) and this scorer (cache_key: model, reference and scorer sha256);
    scored() ignores every other row (a rewritten model, a changed reference or scorer).
    Usable: no error and a TM. Its lDDT comes from any counted row of the model with an OST lDDT, so a failed lDDT is
    retried (list) without withholding the TM; an error, MISSING_REFERENCE or a withheld TM is scored again."""
    scorer, out, why, lddt = scorer_identity(), {}, {}, {}
    for f in sorted(OUT.glob("scores_*.jsonl")):  # shard files are not in time order: a usable row always wins
        for l in open(f):
            r = json.loads(l)
            t = r["id"].split("/")[0].lower()
            want = (r["id"], sha256(r["model_path"]), sha256(rf[t][1]) if t in rf else None, scorer)
            if None in want or cache_key(r) != want:
                why.setdefault(r["id"], "scored by another scorer, against another reference or before a rewrite")
                continue
            if num(r.get("lddt_ost")) is not None and not r.get("error"):
                lddt[r["id"]] = r["lddt_ost"]
            if r.get("error") or num(r.get("tm")) is None:
                why[r["id"]] = r.get("error") or f"tm {r.get('tm__status')}"
                continue
            if r["id"] not in out or num(out[r["id"]].get("lddt_ost")) is None:
                out[r["id"]] = r
    for i, r in out.items():
        if num(r.get("lddt_ost")) is None:
            if i in lddt:
                out[i] = dict(r, lddt_ost=lddt[i])
            else:
                why[i] = f"lddt_ost {r.get('lddt_ost__status')}"
    return out, why


def best5(sc, run, b):
    """(best-of-5 TM, best-of-5 lDDT, number of the 5 with an lDDT); TM None unless all 5 have one."""
    rows = [sc.get(f"{run.parent.name}/{run.name}/{b}/rank_{k:02d}") for k in range(1, 6)]
    if not all(rows):
        return None, None, 0
    ld = [num(r["lddt_ost"]) for r in rows if num(r.get("lddt_ost")) is not None]
    return round(max(num(r["tm"]) for r in rows), 4), round(max(ld), 4) if ld else None, len(ld)


def main(mode):
    if mode == "list":
        rf = refs(check=True)
        (sc, _), rows = scored(rf), []
        for t in TARGETS:
            for run in sorted((RUNS / t).glob("rep*")):
                if not ended(run):
                    continue
                for b in ("base",) if withheld(run) else ("expert", "base"):
                    for k in range(1, 6):
                        p, i = run / "bundle" / b / f"rank_{k:02d}.pdb", f"{t}/{run.name}/{b}/rank_{k:02d}"
                        if p.exists() and (i not in sc or num(sc[i].get("lddt_ost")) is None):
                            rows.append(dict(id=i, model=str(p), reference=rf[t.lower()][1]))
        with open(OUT / "list.tsv", "w") as fh:
            w = csv.DictWriter(fh, fieldnames=["id", "model", "reference"], delimiter="\t", lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(len(rows), "models to score")
    elif mode == "summary":
        rf = refs()
        (sc, why), base = scored(rf), {k: {} for k in PAPER_MODELS}
        if PAPER_PER_TARGET.exists():
            for r in csv.DictReader(open(PAPER_PER_TARGET), delimiter="\t"):
                for k, m in PAPER_MODELS.items():
                    if r.get("model") == m:
                        base[k][r["target"].upper()] = (num(r.get("best5_tm")), num(r.get("best5_lddt")))
        else:
            print(f"no {PAPER_PER_TARGET}: fleet_* and postcasp_* left empty")
        fleet, post = base["fleet"], base["postcasp"]
        out, problems, partial = [], [], []
        for t in TARGETS:
            run, src = canonical(t)
            fl, po = fleet.get(t.upper(), (None, None)), post.get(t.upper(), (None, None))
            tm, ld, nld = (
                (None, None, 0) if src == "pending" else best5(sc, run, src) if src != "fleet" else (*fl, None)
            )
            if src == "pending":
                problems.append(f"{t}: {run.name} still running or a resume queued" if run else f"{t}: never started")
            elif src != "fleet" and tm is None:
                miss = [
                    f"rank_{k:02d} " + why.get(i, "not scored")
                    for k in range(1, 6)
                    if (i := f"{t}/{run.name}/{src}/rank_{k:02d}") not in sc
                ]
                problems.append(f"{t}: {run.name} {src} bundle not fully scored ({'; '.join(miss)})")
            elif src != "fleet" and nld < 5:
                partial.append(f"{t} {nld}/5")
                ld = None  # a best-of-5 over fewer than 5 models is not a best-of-5: no agent_lddt until all 5 are scored
            out.append(
                dict(
                    target=t,
                    eval=rf[t.lower()][0],
                    run=run.name if run else "",
                    src=src,
                    agent_tm=tm,
                    agent_lddt=ld,
                    agent_lddt_n=nld,
                    fleet_tm=fl[0],
                    fleet_lddt=fl[1],
                    postcasp_tm=po[0],
                    postcasp_lddt=po[1],
                )
            )
        with open(OUT / "summary.tsv", "w") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out[0]), delimiter="\t", lineterminator="\n")
            w.writeheader()
            w.writerows(out)
        print("src:", {k: sum(o["src"] == k for o in out) for k in ("expert", "base", "fleet", "pending")})
        if partial:
            print(
                "agent_lddt left empty and excluded from the lDDT means, fewer than 5 models have an OST lDDT (the next "
                "score.sh retries them):",
                ", ".join(partial),
            )
        label = {"fleet": "Nucleo CASP fleet, published", "postcasp": "Nucleo post-CASP, published"}
        for ref in ("fleet", "postcasp"):
            if all(o[f"{ref}_tm"] is None for o in out):
                continue
            print(f"agent - {ref}: {label[ref]}")
            for ev in ("internal", "external", "all"):
                n_ev = sum(1 for o in out if ev == "all" or o["eval"] == ev)
                for m in ("tm", "lddt"):
                    d = [
                        o[f"agent_{m}"] - o[f"{ref}_{m}"]
                        for o in out
                        if (ev == "all" or o["eval"] == ev)
                        and o[f"agent_{m}"] is not None
                        and o[f"{ref}_{m}"] is not None
                    ]
                    if d:
                        d.sort()
                        print(
                            f"agent - {ref:6s} {m:4s} {ev:8s} n {len(d):2d} / {n_ev} mean {sum(d) / len(d):+.3f} "
                            f"median {d[len(d) // 2]:+.3f}"
                        )
        if problems:
            sys.exit("summary is PARTIAL (not final; rerun score.sh when these are done):\n  " + "\n  ".join(problems))


if __name__ == "__main__":
    main(sys.argv[1])
