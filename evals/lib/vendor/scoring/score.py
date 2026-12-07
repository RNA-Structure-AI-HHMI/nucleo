# Copied from benchmark/scoring/score.py by evals/lib/vendor/sync.py. Do not edit here: re-copy. Never run its main().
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

"""score_pair(): one model, one reference, one typed record.

Stage order matters and is documented in README.md (this directory, 'Pipeline'). The short version:
load -> select RNA -> strip reference sentinels -> precheck -> correspond ->
write on-register copy -> USalign -> OST on the ORIGINAL numbering -> RMSD.
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from . import align as _align
from . import prep as _prep
from . import tools as _tools
from .contract import MetricValue, Provenance, ScoreRecord, Status

# The coverage floor guards against a wrong correspondence. The pairs we keep are chemically exact by construction,
# so low coverage means "incomplete", not "wrong": a reference that resolves scattered fragments of a long construct
# can pair 86% of its residues and still be scored. Seq_ID == 1.000 and IDENTITY_FLOOR remain the real guards.
COVERAGE_FLOOR = 0.85
# `_align_pair` already drops every chemically non-identical pair, so the pairs we score are identical by
# construction and Seq_ID is 1.000 regardless. This floor only asks "is this the same molecule at all"; a stricter
# floor rejects targets over a two-residue gap-versus-mismatch wobble around an unresolved run. On a reference of
# scattered fragments the aligner could still place a fragment against the wrong copy of a similar stretch: such a
# target carries COVERAGE_INCOMPLETE, and its TM-score is indicative rather than exact.
IDENTITY_FLOOR = 0.85
SHORT_TARGET_N = 54


def _kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    """RMSD after optimal superposition, with the reflection case excluded.

    Without the det correction a mirrored model scores as well as the real one.
    """
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    U, _, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return float(np.sqrt(((Pc @ R.T - Qc) ** 2).sum() / len(P)))


def _paired_coords(corr: _align.Correspondence, ref: _prep.Structure, atom: str | None):
    """(model, reference) coordinate arrays over the established pairs."""
    ridx = {(c.cid, r.seqid.num): r for c in ref.chains for r in c.residues}
    M, Q = [], []
    for p in corr.pairings:
        for rnum, mres in p.pairs:
            rres = ridx.get((p.ref_cid, rnum))
            if rres is None:
                continue
            if atom:
                a, b = mres.find_atom(atom, "*"), rres.find_atom(atom, "*")
                if a and b:
                    M.append([a.pos.x, a.pos.y, a.pos.z])
                    Q.append([b.pos.x, b.pos.y, b.pos.z])
            else:
                names = {x.name for x in mres} & {x.name for x in rres}
                for nm in sorted(names):
                    a, b = mres.find_atom(nm, "*"), rres.find_atom(nm, "*")
                    if a and b:
                        M.append([a.pos.x, a.pos.y, a.pos.z])
                        Q.append([b.pos.x, b.pos.y, b.pos.z])
    return np.asarray(M, float), np.asarray(Q, float)


def score_pair(
    model: str | Path,
    reference: str | Path,
    *,
    target_key: str = "",
    method: str = "",
    condition: str = "",
    rank: int | None = None,
    test_set: str = "",
    gt_source: str = "",
    keep_workdir: Path | None = None,
    stereo_channel: str = "lazy",
    tm_only: bool = False,
) -> ScoreRecord:
    """stereo_channel: "lazy" (default), "always" or "never".

    tm_only: stop after `tm` (same load, precheck, correspondence, floors and on-register USalign), skipping the
    sequence-independent diagnostic, OST and RMSD; only `tm` / `tm_tmscore6` / `tm_tmscore2` / `tm_seqid` and the
    correspondence fields are filled. Used by the training loop's tmscore_casp (score_tm below).

    The no-stereochecks lDDT is a second full OST run and costs as much as the
    first. Its one decision is the guard that tells a stereo-destroyed model
    (report its real 0.0) from a broken correspondence (withhold); "lazy" runs it
    only in that case. It also feeds the STEREO_DOMINATED flag. Pass "always" to
    report the channel for every row, as the CASP16 assessment does.
    """
    rec = ScoreRecord(target_key=target_key, method=method, condition=condition, rank=rank, test_set=test_set)
    ua_ver, ost_ver = (_tools.assert_usalign(), "") if tm_only else _tools.assert_environment()
    rec.provenance = Provenance(
        usalign_path=_tools.USALIGN,
        usalign_version=ua_ver,
        ost_env=_tools.OST_ENV,
        ost_version=ost_ver,
        usalign_flags=("-atom", " C1'", "-mol", "RNA", "-TMscore", "6|2"),
        ost_flags=tuple(_tools.OST_BASE_FLAGS),
        aligner=_align.ALIGNER_DESC,
        scored_at_utc=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        gt_source=gt_source,
        gt_path=str(reference),
        model_path=str(model),
    )

    try:
        mdl = _prep.load(Path(model), is_reference=False)
        ref = _prep.load(Path(reference), is_reference=True)
        mdl_flags = _prep.precheck(mdl, is_reference=False)
        _prep.precheck(ref, is_reference=True)
    except _prep.PrepError as e:
        return rec.fail_all(e.status, e.detail)

    rec.provenance = dataclass_replace(
        rec.provenance, n_origin_atoms_stripped=ref.n_origin_stripped, stripped_composition=ref.stripped
    )
    rec.flags.extend(mdl_flags)
    for who, st in (("MODEL", mdl), ("REFERENCE", ref)):
        if st.dropped_short_chains:
            rec.flags.append(
                f"SHORT_CHAINS_DROPPED_{who}:"
                + "/".join(f"{k}={v}" for k, v in sorted(st.dropped_short_chains.items()))
            )
    for who, st in (("MODEL", mdl), ("REFERENCE", ref)):
        if st.n_states_dropped:
            rec.flags.append(f"EXTRA_STATES_DROPPED_{who}:{st.n_states_dropped}")
    if mdl.n_origin_stripped:
        rec.flags.append(f"MODEL_ORIGIN_ATOMS_DROPPED:{mdl.n_origin_stripped}")
    rec.n_model_chains, rec.n_ref_chains = len(mdl.chains), len(ref.chains)
    rec.n_model_res, rec.n_ref_res = mdl.n_res, ref.n_res

    try:
        corr = _align.correspond(mdl, ref)
    except _prep.PrepError as e:
        return rec.fail_all(e.status, e.detail)

    rec.chain_map = corr.chain_map()
    rec.chain_map_source = corr.chain_map_source
    rec.n_matched, rec.coverage, rec.identity = corr.n_matched, corr.coverage, corr.identity
    rec.flags.extend(corr.flags)
    if rec.coverage < 1.0:
        rec.flags.append("COVERAGE_INCOMPLETE")
    if rec.n_ref_res <= SHORT_TARGET_N:
        rec.flags.append("SHORT_TARGET")
    if rec.coverage < COVERAGE_FLOOR:
        return rec.fail_all(Status.COVERAGE_BELOW_THRESHOLD, f"coverage {rec.coverage:.3f} < {COVERAGE_FLOOR}")
    if rec.identity < IDENTITY_FLOOR:
        return rec.fail_all(Status.IDENTITY_BELOW_THRESHOLD, f"identity {rec.identity:.3f} < {IDENTITY_FLOOR}")

    ctx = tempfile.TemporaryDirectory()
    work = Path(keep_workdir) if keep_workdir else Path(ctx.name)
    work.mkdir(parents=True, exist_ok=True)
    try:
        # --- TM: on-register copy, canonical base names so Seq_ID==1 is exact
        m_onreg, r_canon = work / "model_onreg.cif", work / "ref_canon.cif"
        rmap = _align.renumber_map(ref)
        _prep.write_cif(_align.apply_renumber(_align.onregister_chains(corr), rmap), m_onreg, canonical_names=True)
        _prep.write_cif(_align.apply_renumber(_align.reference_chains(ref), rmap), r_canon, canonical_names=True)
        for k, v in _tools.usalign_onregister(m_onreg, r_canon, n_matched=corr.n_matched, n_ref=corr.n_ref).items():
            if k == "__flags":
                rec.flags.extend(dict.fromkeys(v))
            else:
                setattr(rec, k, v)
        if tm_only:
            return rec
        rec.tm_mm_seqindep = _tools.usalign_seqindep(m_onreg, r_canon)

        # --- OST: original numbering and original residue names, no renumbering
        m_raw, r_raw = work / "model_rna.cif", work / "ref_rna.cif"
        _prep.write_cif(
            [(c.cid, [(r.seqid.num, r) for r in c.residues]) for c in mdl.chains], m_raw, canonical_names=False
        )
        _prep.write_cif(_align.reference_chains(ref), r_raw, canonical_names=False)
        tm_ost = None
        passes = [(False, "lddt_ost")]
        if stereo_channel == "always":
            passes.append((True, "lddt_ost_nostereo"))
        else:
            # Say so, rather than leaving the default. An unset MetricValue
            # serialises as an empty cell beside status OK: a withheld metric
            # with a success status, which the contract forbids.
            rec.lddt_ost_nostereo = MetricValue.fail(Status.NOT_APPLICABLE, f"stereo_channel={stereo_channel}")
        for nostereo, attr in passes:
            try:
                parsed = _tools.parse_ost(
                    _tools.run_ost(m_raw, r_raw, work, nostereo=nostereo), n_ref_chains=rec.n_ref_chains
                )
            except _tools.ToolError as e:
                setattr(rec, attr, MetricValue.fail(e.status, e.detail))
                continue
            if "__fail" in parsed:
                setattr(rec, attr, parsed["__fail"])
                if not nostereo:
                    for f in ("ilddt_ost", "dockq", "irmsd", "lrmsd", "fnat", "rmsd_ost", "gdtts_ost"):
                        setattr(rec, f, parsed["__fail"])
                continue
            if nostereo:
                rec.lddt_ost_nostereo = parsed["lddt_ost"]
            else:
                for k, v in parsed.items():
                    if k.startswith("__"):
                        continue
                    setattr(rec, k, v)
                rec.flags.extend(parsed.get("__flags") or [])
                rec.ost_chain_mapping = parsed.get("__chain_mapping")
                rec.ost_status = parsed.get("__status", "")
                tm_ost = parsed.get("__tm_ost")
        if (
            stereo_channel == "lazy"
            and rec.lddt_ost.is_ok
            and float(rec.lddt_ost.value) == 0.0
            and tm_ost is not None
            and tm_ost > 0.3
        ):
            try:
                p2 = _tools.parse_ost(_tools.run_ost(m_raw, r_raw, work, nostereo=True), n_ref_chains=rec.n_ref_chains)
                if "__fail" not in p2:
                    rec.lddt_ost_nostereo = p2["lddt_ost"]
            except _tools.ToolError as e:
                rec.lddt_ost_nostereo = MetricValue.fail(e.status, e.detail)

        # A 0.0 lDDT next to a high TM has two causes and they need opposite
        # treatment. If the no-stereochecks channel is ALSO ~0, nothing was
        # matched and the correspondence is broken: withhold. If it is high,
        # the fold is fine and the covalent geometry is destroyed, so the 0.0 is
        # a real score: CASP16 publishes such rows and counts them in the
        # ranking, so score_pair reports it.
        if rec.lddt_ost.is_ok and float(rec.lddt_ost.value) == 0.0 and tm_ost is not None and tm_ost > 0.3:
            ns = rec.lddt_ost_nostereo
            if ns.is_ok and float(ns.value) > 0.1:
                rec.flags.append("STEREO_DESTROYED")
            else:
                rec.lddt_ost = MetricValue.fail(
                    Status.LDDT_ZERO_WITH_HIGH_TM,
                    f"lddt 0.0 and no-stereocheck lddt "
                    f"{ns.value if ns.is_ok else ns.status.value} with OST TM {tm_ost:.3f}",
                )
        if (
            rec.lddt_ost.is_ok
            and rec.lddt_ost_nostereo.is_ok
            and float(rec.lddt_ost_nostereo.value) - float(rec.lddt_ost.value) > 0.15
        ):
            rec.flags.append("STEREO_DOMINATED")

        # A collapsed model can score a BETTER DockQ than a real one, so the
        # interface channels are the ones a collapse flatters.
        if any(f.startswith("DEGENERATE_MODEL_GEOMETRY") for f in rec.flags):
            why = MetricValue.fail(Status.DEGENERATE_GEOMETRY, "collapsed model flatters interface metrics")
            for f in ("dockq", "irmsd", "lrmsd", "fnat", "ilddt_ost"):
                if getattr(rec, f).is_ok:
                    setattr(rec, f, why)

        # --- RMSD over our own correspondence, independent of both tools
        for attr, atom in (("rmsd_c1p_kabsch", "C1'"), ("rmsd_allatom_kabsch", None)):
            P, Q = _paired_coords(corr, ref, atom)
            if len(P) < 4:
                setattr(rec, attr, MetricValue.fail(Status.INPUT_TOO_SHORT, f"{len(P)} paired atoms"))
            else:
                setattr(rec, attr, MetricValue.ok(round(_kabsch_rmsd(P, Q), 4)))
        P, Q = _paired_coords(corr, ref, "C1'")
        if len(P) >= 4:
            Pc, Qc = P - P.mean(0), Q - Q.mean(0)
            U, _, Vt = np.linalg.svd(Pc.T @ Qc)
            d = np.sign(np.linalg.det(Vt.T @ U.T))
            dev = np.linalg.norm(Pc @ (Vt.T @ np.diag([1, 1, d]) @ U.T).T - Qc, axis=1)
            rec.frac_within_2A = MetricValue.ok(round(float((dev < 2).mean()), 4))
            rec.frac_within_4A = MetricValue.ok(round(float((dev < 4).mean()), 4))
    finally:
        if not keep_workdir:
            ctx.cleanup()
    return rec


def score_tm(model: str | Path, reference: str | Path) -> MetricValue:
    """The benchmark's `tm` for one model vs one reference, without OST: score_pair(tm_only=True).tm."""
    return score_pair(model, reference, tm_only=True).tm


def dataclass_replace(p: Provenance, **kw) -> Provenance:
    import dataclasses

    return dataclasses.replace(p, **kw)


def file_sha256(path) -> str | None:
    """sha256 of a file's bytes; None when it cannot be read (the row then always counts as stale)."""
    import hashlib

    try:
        with open(path, "rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    except OSError:
        return None


def row_current(row, model, reference, model_sha=None, reference_sha=None) -> bool:
    """True when a score row is a non-error score of these exact files: same model and reference paths and the
    same sha256 of both (a row without the hashes, from an older scorer, is stale)."""
    if not row or row.get("error"):
        return False
    if row.get("model_path") != str(model) or row.get("reference_path") != str(reference):
        return False
    ms = model_sha if model_sha is not None else file_sha256(model)
    rs = reference_sha if reference_sha is not None else file_sha256(reference)
    return ms is not None and rs is not None and row.get("model_sha256") == ms and row.get("reference_sha256") == rs


def batch(list_tsv, out_dir, shard=None, nshard=1) -> int:
    """Score every row of LIST_TSV (id, model, reference) whose index % nshard == shard and that has no current score
    in OUT_DIR/scores_*.jsonl (a non-error row of the id for the same model and reference paths and sha256s, see
    row_current; anything else is scored again); append one JSON row per model (to_row() + id, model_path,
    reference_path, model_sha256, reference_sha256) to OUT_DIR/scores_<shard>.jsonl. A failure is an error row, never a zero. Shard
    default: LSB_JOBINDEX - 1 (an LSF array), else 0. Exit status 1 when any row this call wrote is an error row."""
    import os

    if shard is None:  # an LSF array index (1-based); a plain job has LSB_JOBINDEX 0 or none
        idx = int(os.environ.get("LSB_JOBINDEX") or 0)
        shard = idx - 1 if idx > 0 else 0
    if not 0 <= shard < nshard:
        raise SystemExit(f"shard {shard} out of range for --nshard {nshard}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(list_tsv), delimiter="\t"))
    prior = {}  # id -> its rows (a re-score appends)
    for f in sorted(out.glob("scores_*.jsonl")):
        for l in open(f):
            r = json.loads(l)
            prior.setdefault(r["id"], []).append(r)
    n = n_err = 0
    with open(out / f"scores_{shard:03d}.jsonl", "a") as fh:
        for i, r in enumerate(rows):
            if i % nshard != shard:
                continue
            ms, rs = file_sha256(r["model"]), file_sha256(r["reference"])
            if any(row_current(x, r["model"], r["reference"], ms, rs) for x in prior.get(r["id"], ())):
                continue
            try:
                row = score_pair(r["model"], r["reference"], stereo_channel="lazy").to_row()
            except Exception as e:  # recorded, never a zero
                row = {"error": f"{type(e).__name__}: {e}"}
            row.update(id=r["id"], model_path=r["model"], reference_path=r["reference"], model_sha256=ms,
                       reference_sha256=rs)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            n += 1
            n_err += bool(row.get("error"))
    print(f"scored {n} models ({n_err} errors) -> {out}/scores_{shard:03d}.jsonl")
    return 1 if n_err else 0


def main(argv=None) -> int:
    """Command line: `pair` (one model against one reference), `batch` (a TSV of pairs, one shard) and `selftest`.
    Returns the exit status."""
    ap = argparse.ArgumentParser(prog="benchmark.scoring")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pair", help="score one (model, reference) pair")
    p.add_argument("--model", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--json", action="store_true")
    p.add_argument("--keep-workdir")
    sp = sub.add_parser("selftest", help="run the validation suite")
    sp.add_argument("--hermetic-only", action="store_true")
    bp = sub.add_parser("batch", help="score a TSV of (id, model, reference) rows into OUT/scores_<shard>.jsonl")
    bp.add_argument("--list", required=True, help="TSV with columns id, model, reference")
    bp.add_argument("--out", required=True, help="directory; ids already scored there are skipped")
    bp.add_argument("--shard", type=int, default=None, help="0-based (default: $LSB_JOBINDEX - 1, else 0)")
    bp.add_argument("--nshard", type=int, default=1)

    a = ap.parse_args(argv)
    if a.cmd == "batch":
        return batch(a.list, a.out, a.shard, a.nshard)
    if a.cmd == "selftest":
        from .selftest import run_data, run_hermetic

        ok = run_hermetic()
        if not a.hermetic_only:
            ok = run_data() and ok
        return 0 if ok else 1

    rec = score_pair(a.model, a.reference, keep_workdir=Path(a.keep_workdir) if a.keep_workdir else None)
    if a.json:
        print(json.dumps(rec.to_row(), indent=1))
    else:
        print(f"{'metric':22s} {'value':>10s}  status")
        for name, mv in rec.metric_items():
            val = f"{mv.value:.4f}" if isinstance(mv.value, float) else ("" if mv.value is None else str(mv.value))
            print(f"{name:22s} {val:>10s}  {mv.status.value}" + (f"  ({mv.detail})" if mv.detail else ""))
        print(
            f"\ncoverage {rec.coverage:.3f}  identity {rec.identity:.3f}  "
            f"matched {rec.n_matched}/{rec.n_ref_res}  chains {rec.chain_map}"
        )
        if rec.flags:
            print("flags:", ", ".join(rec.flags))
    return 0


if __name__ == "__main__":
    sys.exit(main())
