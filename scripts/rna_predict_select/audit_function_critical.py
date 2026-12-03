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

"""Audit a SHIPPED bundle against the brief's `function_critical` requirements.

A requirement encoded in scorer_spec.json can still be missing from every shipped model: an aggregate
`threshold` gate can pass without it, and a `flag` never blocks a pick. This check therefore runs on the
OUTPUT, not on the spec, regardless of how the author classified the clause. It asks one question per requirement: does the bundle about
to ship contain this?

It is the biological counterpart of `casp_format_check.py` (format) and the OST/Phenix step (physics): a bundle
can pass both and still hold a complex that, by the biochemistry, would not bind.

Usage:
    audit_function_critical.py --spec scorer_spec.json --bundle final/shipped [--glob '*.pdb']

A target with no such constraint sets `"function_critical": []` and says why in
`"function_critical_reason"`; the audit prints the reason and exits 0.

Exit code 0 = every requirement met (or an explicit [] with a reason), 1 = at least one unmet,
2 = no models, a malformed spec, a missing / unexplained function_critical, or a detector that failed to run
(e.g. DSSR missing or producing no output): a broken tool is not read as an unmet requirement.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import gemmi
import numpy as np

RNA = {"A", "U", "G", "C"}
# a base atom is the ring + exocyclic substituents: NOT sugar (primes) and NOT phosphate.
# The base/backbone distinction matters when the mutational evidence is about base CHEMISTRY: a model
# touching only the backbone does not satisfy it.
NON_BASE = {"P", "OP1", "OP2", "OP3"}


def _is_base_atom(name: str) -> bool:
    return not name.endswith("'") and name not in NON_BASE and not name.startswith("H")


class ProtAtoms(np.ndarray):
    """Flat (N,3) array of partner heavy atoms that ALSO remembers which residue each came from.

    Subclassing ndarray keeps every `len(prot)` / `prot[:, None, :]` call working while making
    `partner_residues` expressible: a check can say WHICH residue may do the reading.
    """

    def __new__(cls, pts, labels):
        o = np.asarray(pts if len(pts) else np.zeros((0, 3)), dtype=float).view(cls)
        o.labels = labels
        return o

    def __array_finalize__(self, obj):
        if obj is not None:
            self.labels = getattr(obj, "labels", [])


def load(path: Path):
    """(nucleotides keyed by (chain, residue number) with their heavy-atom coordinates, the other heavy atoms)."""
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    st.remove_hydrogens()
    res, prot, labels = {}, [], []
    for ch in st[0]:
        for r in ch:
            nm = r.name.strip()
            if nm in RNA:
                res[(ch.name, r.seqid.num)] = {
                    "name": nm,
                    "atoms": {a.name: np.array([a.pos.x, a.pos.y, a.pos.z]) for a in r},
                }
            else:
                for a in r:
                    prot.append(np.array([a.pos.x, a.pos.y, a.pos.z]))
                    labels.append((ch.name, r.seqid.num, nm))
    return res, ProtAtoms(prot, labels)


def check_atom_pairs(res, prot, c, path=None) -> tuple[bool, str, float]:
    """named atom pairs within max_distance, e.g. the two Hoogsteen H-bonds of a base triple"""
    lim = float(c.get("max_distance", 3.5))
    need_all = c.get("require", "all") == "all"
    hits, detail, dists = [], [], []
    for ch1, r1, a1, ch2, r2, a2 in c["pairs"]:
        try:
            d = float(np.linalg.norm(res[(ch1, r1)]["atoms"][a1] - res[(ch2, r2)]["atoms"][a2]))
            hits.append(d <= lim)
            dists.append(d)
            detail.append(f"{ch1}{r1}:{a1}-{ch2}{r2}:{a2}={d:.2f}")
        except KeyError:
            hits.append(False)
            dists.append(None)
            detail.append(f"{ch1}{r1}:{a1}-{ch2}{r2}:{a2}=ABSENT")
    ok = all(hits) if need_all else any(hits)
    # margin = how far this model is from satisfying the check, in A. For `all`, the binding
    # constraint is the WORST pair; for `any`, the best. 0.0 when satisfied.
    ds = [d for d in dists if d is not None]
    if not ds:
        margin = float("inf")
    else:
        worst = max(ds) if need_all else min(ds)
        margin = max(0.0, worst - lim) if len(ds) == len(c["pairs"]) or not need_all else float("inf")
    return ok, f"[{'all' if need_all else 'any'}<={lim}] " + " ".join(detail), margin


def check_partner_contact(res, prot, c, path=None) -> tuple[bool, str, float]:
    """a partner (protein) must approach the named residues; `atom_scope` base|any is load-bearing.

    `partner_residues` (optional): whitelist of partner residues allowed to satisfy this, as
    [[chain, resnum], ...] or [resnum, ...]. Without a whitelist, contacts from any partner residue can
    satisfy the check, a disordered insert included. If the brief names a face, name it here.
    """
    lim = float(c.get("max_distance", 4.0))
    scope = c.get("atom_scope", "base")
    need = int(c.get("min_residues", 1))
    if len(prot) == 0:
        return False, "no partner chain in the model", float("inf")
    wl = c.get("partner_residues")
    labels = list(getattr(prot, "labels", []))
    if wl:
        allow = set()
        for e in wl:
            allow.add((e[0], int(e[1])) if isinstance(e, (list, tuple)) else (None, int(e)))
        keep = [i for i, (ch, rn, _) in enumerate(labels) if (ch, rn) in allow or (None, rn) in allow]
        if not keep:
            return False, f"no whitelisted partner residue present (of {len(wl)})", float("inf")
        prot = prot[keep]
        labels = [labels[i] for i in keep]
    touched, closest = [], float("inf")
    for ch, rid in c["residues"]:
        r = res.get((ch, rid))
        if r is None:
            continue
        pts = [v for n, v in r["atoms"].items() if scope == "any" or _is_base_atom(n)]
        if not pts:
            continue
        D = np.linalg.norm(np.asarray(prot)[:, None, :] - np.array(pts)[None, :, :], axis=2)
        dmin = float(D.min())
        closest = min(closest, dmin)
        if dmin <= lim:
            j = int(np.unravel_index(D.argmin(), D.shape)[0])
            by = f"{labels[j][2]}{labels[j][1]}" if labels else "?"
            touched.append(f"{ch}{rid}<-{by}")
    ok = len(touched) >= need
    margin = 0.0 if ok else max(0.0, closest - lim)
    tag = f"[{scope} atoms <={lim}, need {need}"
    tag += f", whitelist {len(wl)} res]" if wl else "]"
    return (
        ok,
        (tag + f" touched {len(touched)}" + (": " + ",".join(touched) if touched else f", closest {closest:.2f} A")),
        margin,
    )


def check_dssr_pair(res, prot, c, path=None) -> tuple[bool, str, float]:
    """DSSR must ANNOTATE the named pair, with the right Leontis-Westhof family and the right partner.

    An output audit must not measure a quantity a restraint was told to satisfy: a relax that restrains the
    atom pairs `atom_pairs` checks undermines the independence of that distance-only check, which then tends to
    separate relaxed from unrelaxed rather than correct from incorrect. DSSR's annotation is not a distance and no restraint
    enforces it, so it keeps its discriminating power after minimisation.

    It also expresses what a distance cannot:
      - `lw_contains`  the pair must be of the right Leontis-Westhof family (e.g. "H" for Hoogsteen)
      - `forbid_partners`  the named residue must NOT be paired to an impostor one layer away
      - `require_multiplet`  all listed residues must appear in ONE DSSR multiplet, i.e. the triple
        must EXIST rather than merely having one of its two layers present

    Spec:
      {"type": "dssr_pair", "nt1": ["B",12], "nt2": ["C",37], "lw_contains": "H",
       "forbid_partners": [["C",38]], "require_multiplet": [["B",12],["C",8],["C",37]]}
    """
    import json as _json, re as _re, shutil as _shutil, subprocess as _sp, tempfile as _tf

    if path is None:
        return False, "dssr_pair needs the model path (internal error)", float("inf")
    dssr = os.environ.get("DSSR_BIN") or _shutil.which("x3dna-dssr") or "x3dna-dssr"
    tmp = Path(_tf.mkdtemp(prefix="afc_dssr_"))
    try:
        jf = tmp / "o.json"
        r = _sp.run(
            [dssr, f"--input={Path(path).resolve()}", f"--output={jf}", "--json"],
            cwd=tmp,
            capture_output=True,
            text=True,
            timeout=600,
        )
        if not jf.exists() or jf.stat().st_size == 0:
            # a failed detector must RAISE, never read as a clean negative
            raise RuntimeError(
                f"DSSR produced no output (rc={r.returncode}) for {Path(path).name}; stderr={r.stderr[-300:]}"
            )
        d = _json.loads(jf.read_text())
    finally:
        _shutil.rmtree(tmp, ignore_errors=True)

    def _nt(x):
        parts = str(x).split(".")
        ch = parts[0] if len(parts) > 1 else "?"
        m = _re.match(r"([A-Za-z]+)(-?\d+)", parts[-1])
        return (ch, int(m.group(2))) if m else (ch, -(10**6))

    pairs = {}
    for pr in d.get("pairs", []) or []:
        pairs[tuple(sorted([_nt(pr.get("nt1", "")), _nt(pr.get("nt2", ""))]))] = (
            pr.get("LW", "?"),
            pr.get("name", "?"),
        )
    mults = []
    for m in d.get("multiplets", []) or []:
        nts = (m.get("nts_long") or m.get("nts_short") or "").split(",")
        mults.append(frozenset(_nt(x.strip()) for x in nts if x.strip()))

    a1, a2 = tuple(c["nt1"]), tuple(c["nt2"])
    a1 = (a1[0], int(a1[1]))
    a2 = (a2[0], int(a2[1]))
    key = tuple(sorted([a1, a2]))
    det, ok = [], True
    if key in pairs:
        lw, nm = pairs[key]
        det.append(f"{a1[0]}{a1[1]}-{a2[0]}{a2[1]}={lw}/{nm}")
        want = c.get("lw_contains")
        if want and want.upper() not in lw.upper()[1:]:
            ok = False
            det.append(f"LW lacks {want!r}")
    else:
        ok = False
        det.append(f"{a1[0]}{a1[1]}-{a2[0]}{a2[1]}=NOT PAIRED")
    for f in c.get("forbid_partners", []) or []:
        fk = tuple(sorted([a1, (f[0], int(f[1]))]))
        if fk in pairs:
            ok = False
            det.append(f"IMPOSTOR pair to {f[0]}{f[1]} ({pairs[fk][0]})")
    req = c.get("require_multiplet")
    if req:
        want = frozenset((x[0], int(x[1])) for x in req)
        if want in set(mults):
            det.append("multiplet OK")
        else:
            ok = False
            det.append("NO multiplet " + "+".join(f"{x[0]}{x[1]}" for x in want))
    # DSSR annotation is categorical, so margin is binary: 0.0 satisfied, inf not.
    return ok, "[dssr] " + " ".join(det), (0.0 if ok else float("inf"))


CHECKS = {"atom_pairs": check_atom_pairs, "partner_contact": check_partner_contact, "dssr_pair": check_dssr_pair}
# keys each check type reads without a default
CHECK_KEYS = {"atom_pairs": ("pairs",), "partner_contact": ("residues",), "dssr_pair": ("nt1", "nt2")}


def spec_problems(reqs) -> list[str]:
    """Every missing key or unknown check type in the function_critical list, as messages."""
    out = []
    if not isinstance(reqs, list):
        return [f"function_critical must be a list, got {type(reqs).__name__}"]
    for i, req in enumerate(reqs):
        tag = f"function_critical[{i}]"
        if not isinstance(req, dict):
            out.append(f"{tag} is not an object")
            continue
        tag += f" ({req['id']})" if "id" in req else ""
        out += [f"{tag}: missing `{k}`" for k in ("id", "requirement", "check") if k not in req]
        c = req.get("check")
        if c is None:
            continue
        if not isinstance(c, dict) or "type" not in c:
            out.append(f"{tag}: `check` needs a `type` (one of {sorted(CHECKS)})")
            continue
        if c["type"] not in CHECKS:
            out.append(f"{tag}: unknown check type {c['type']!r} (known: {sorted(CHECKS)})")
            continue
        out += [f"{tag}: check type {c['type']!r} needs `{k}`" for k in CHECK_KEYS[c["type"]] if k not in c]
    return out


def _triage(best_margin: float) -> str:
    """Classify a failure by how close the CLOSEST model came. Whether a hard gate empties the pool
    is target-dependent, so the useful output is not 'failed' but 'failed, and here is which kind'."""
    if best_margin == float("inf"):
        return (
            "=> SPEC SUSPECT: required atoms/residues absent in every model. Verify residue "
            "numbering, chain ids and atom names against the target BEFORE spending GPU."
        )
    if best_margin <= 0.5:
        return (
            f"=> NEAR MISS: closest model is {best_margin:.2f} A outside the cutoff. Check the "
            "cutoff is right, and whether relax/re-selection recovers it before escalating."
        )
    if best_margin <= 2.0:
        return (
            f"=> ABSENT BUT REACHABLE: closest model {best_margin:.2f} A out. Escalate "
            "(contacts -> atom-level template -> ITT); the pool is in the right region."
        )
    return (
        f"=> GENUINELY ABSENT: closest model {best_margin:.2f} A out. Escalation will likely "
        "need ITT or a template; do not soften the requirement to make this pass."
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", type=Path, required=True)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--glob", default="*.pdb")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    spec = json.loads(a.spec.read_text())
    reqs = spec.get("function_critical")
    models = sorted(a.bundle.glob(a.glob))
    if not models:
        print(f"FATAL: no models matched {a.bundle}/{a.glob}", file=sys.stderr)
        return 2
    if reqs is None:
        # Silence here would be the same failure this script exists to prevent.
        print("FATAL: spec has no `function_critical` key.", file=sys.stderr)
        print(
            "  If the target genuinely has no mutational/functional constraint, set it to [] and give", file=sys.stderr
        )
        print("  `function_critical_reason`, to record that the question was asked.", file=sys.stderr)
        return 2
    problems = spec_problems(reqs)
    if problems:
        print("FATAL: malformed `function_critical`:", file=sys.stderr)
        for p in problems:
            print(f"  {p}", file=sys.stderr)
        return 2
    if not reqs:
        reason = str(spec.get("function_critical_reason") or "").strip()
        if not reason:
            print(
                "FATAL: `function_critical` is [] but `function_critical_reason` is missing or empty.", file=sys.stderr
            )
            print("  Say why the target has no function-critical interaction.", file=sys.stderr)
            return 2
        print(f"function_critical audit — none declared ({len(models)} model(s) not audited).")
        print(f"  reason: {reason}")
        return 0

    parsed = {m.name: load(m) for m in models}
    failed = 0
    print(f"function_critical audit — {len(reqs)} requirement(s) x {len(models)} model(s)\n")
    for req in reqs:
        c = req["check"]
        fn = CHECKS[c["type"]]
        need = int(req.get("min_models", len(models)))
        results = {}
        for m in models:
            res, prot = parsed[m.name]
            try:
                results[m.name] = fn(res, prot, c, m)
            except (RuntimeError, OSError, subprocess.SubprocessError) as e:
                print(f"FATAL: detector {c['type']} failed on {m.name} ({req['id']}): {e}", file=sys.stderr)
                return 2
        n_ok = sum(1 for ok, _, _ in results.values() if ok)
        verdict = "PASS" if n_ok >= need else "FAIL"
        if verdict == "FAIL":
            failed += 1
        print(f"[{verdict}] {req['id']}: {n_ok}/{len(models)} models (need >= {need})")
        print(f"        requirement: {req['requirement']}")
        print(f"        evidence   : {req.get('evidence', '(none given)')}")
        if not a.quiet or verdict == "FAIL":
            for m in models:
                ok, det, _ = results[m.name]
                print(f"          {'ok ' if ok else 'MISS'} {m.name:14s} {det}")
        if verdict == "FAIL":
            print("        " + _triage(min(mg for _, _, mg in results.values())))
        print()
    if failed:
        print(f"AUDIT FAILED — {failed} of {len(reqs)} requirement(s) unmet.")
        print("A model lacking a function-critical interaction is not a lower-scoring model;")
        print("by the cited evidence it is a model of something that does not function.\n")
        print("DO NOT resolve this by softening the requirement. Demoting it to a `rank` clause")
        print("   is exactly the failure this audit exists to catch. In order:")
        print("     1. AUDIT THE REQUIREMENT (free). Wrong residue numbering, chain ids or atom")
        print("        names produce ABSENT/inf margins that look like a modelling failure.")
        print("     2. ESCALATE to get qualifying models — conditioning ladder (contacts ->")
        print("        atom-level template -> ITT), or re-select a wider pool. An empty gate is a")
        print("        signal to go get the models, not to stop asking for them.")
        print("     3. If escalation fails, SHIP WITH THE FAILURE DISCLOSED — state in METHOD/")
        print("        PROVENANCE which requirement is unmet and what that implies. A visible")
        print("        unmet requirement is a far better artifact than a silently relaxed one.")
        return 1
    print("AUDIT PASSED — every function-critical requirement met.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
