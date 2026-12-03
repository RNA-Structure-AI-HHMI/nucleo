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

"""select: the two selection authorities, shared by the skill and the benchmark.

Two authorities over ONE scored pool:

  BASE (frozen)   one slot per fleet member, ranked by pLDDT (max_per_ckpt=1, top_n=5). This
                  reproduces runner/rank_predictions.py::fleet_rank_and_symlink, so the baseline is
                  reproducible from any pool (fleet_predict.py's fleet_top_5_by_plddt is identical; use that
                  when present).

  EXPERT (deployable) = open_top5 (the open policy). After the assembly gate: the 3 best
                  per-member pLDDT picks, then the 2 templated-arm structures most obedient to the
                  TRUSTed chain templates (chain-length-weighted C1' TM to each chain's slot-1
                  template). With no TRUSTed templated chain it is the one-per-member pLDDT top 5.
                  The composite funnel below (expert_top5: CONSTRAINT gate -> composite RANK -> pLDDT, then
                  validity as tiebreaks -> TM-diversity hedge) is an older policy the skills do not use; it
                  serves gate diagnostics only, not selection.

A "row" is a dict with at least: pdb_path, member, msa, plddt (float). EXPERT rows additionally
carry: valid (bool, from rna_detectors.validity), gate_pass (bool, hard clauses), composite (float,
weighted rank clauses).
"""

from __future__ import annotations
import subprocess, re, json, os, shutil

# USalign binary: override with the NUCLEO_USALIGN env var.
# Absent binary → chain_obedience_tm/pairwise_tm return None (TRUST-arm obedience coerces to 0.0, diversity hedge off).
USALIGN = os.environ.get("NUCLEO_USALIGN") or shutil.which("USalign") or "USalign"
DIVERSITY_TM = 0.85  # two picks with USalign C1' TM >= this are "the same fold" -> hedge

# Fleet cell -> confidence field used as the per-cell ranker (the BASE/EXPERT free picks). Cells are the member ids
# of the shipped specs (fleet_specs/): the Nucleo CASP fleet (PDB-1 ... Distilled-3) and the specialist arms.
RANKBY = {
    "PDB-1": "plddt",
    "PDB-2": "ptm",
    "ITT_3dtoken": "plddt",
    "ITT_contact": "gpde",  # de novo contact-conditioned arm: ranks by gpde (LOWER better)
    "latest_contact": "gpde",
}  # latest_contact: the Nucleo post-CASP contact spec (fleet_specs/nucleo_post_casp_contact.yaml), one reserved
# slot, ranked by gPDE
NOTPL_CELLS = ("PDB-1",)  # free pool: the template-free fleet member
TPLARM_CELLS = ("PDB-2", "ITT_3dtoken")  # template arm
CONDITIONED_CELLS = ("ITT_contact", "latest_contact")  # contact-conditioned arms (reserve-1 slot, gpde)
LOWER_BETTER = {"gpde", "interface_pde"}  # every other ranker field is higher-better
# The template-fed Distilled members of the Nucleo CASP fleet (fleet_specs/nucleo_casp_fleet.yaml).
DISTILLED_TPL_MEMBERS = ("Distilled-3", "Distilled-2", "Distilled-1")
OPEN_TPL_MEMBERS = TPLARM_CELLS + DISTILLED_TPL_MEMBERS
# Cells are matched by exact id, but a fleet spec may spell one differently (the contact arm's spec id is
# itt_contact): canonical_member maps a case-insensitive match onto the spelling above.
_CANON_CELLS = {c.lower(): c for c in (*RANKBY, *NOTPL_CELLS, *TPLARM_CELLS, *CONDITIONED_CELLS)}


def canonical_member(member):
    """The selector's spelling of a member id, any _msa(on|off) suffix kept: itt_contact -> ITT_contact."""
    m = re.match(r"^(.*?)(_msa(?:on|off))?$", member)
    return _CANON_CELLS.get(m.group(1).lower(), m.group(1)) + (m.group(2) or "")


# Assembly gate (open policy): on a MULTI-CHAIN target every submitted structure must hold its chains together: each
# chain within CONTACT_A of at least one other, heavy atom to heavy atom. It needs no reference, so it runs at
# prediction time as in the benchmark. A no-harm rule, not a lever.
CONTACT_A = 5.0


def chains_in_contact(pdb_path, cutoff=CONTACT_A):
    """True if every chain touches another; True for a single-chain structure (nothing to hold together).

    Nucleic residues only (those carrying a C1'), hydrogens and unresolved-atom sentinels at the origin
    skipped: two chains that each carry a sentinel would otherwise read 0 A apart.
    """
    import numpy as np

    keep, coords = set(), {}
    for pas in (1, 2):
        with open(pdb_path) as fh:
            for ln in fh:
                if not ln.startswith(("ATOM", "HETATM")):
                    continue
                key = (ln[21], ln[22:27])
                name = ln[12:16].strip()
                if pas == 1:
                    if name in ("C1'", "C1*"):
                        keep.add(key)
                    continue
                if key not in keep or (ln[76:78].strip() or name[:1]) == "H":
                    continue
                x, y, z = float(ln[30:38]), float(ln[38:46]), float(ln[46:54])
                if abs(x) < 1e-6 and abs(y) < 1e-6 and abs(z) < 1e-6:
                    continue
                coords.setdefault(ln[21], []).append((x, y, z))
    ch = [np.asarray(v, float) for v in coords.values() if v]
    if len(ch) < 2:
        return True
    touch = [False] * len(ch)
    for i in range(len(ch)):
        for j in range(i + 1, len(ch)):
            lo = min(
                float(np.linalg.norm(ch[i][k : k + 128, None, :] - ch[j][None, :, :], axis=-1).min())
                for k in range(0, len(ch[i]), 128)
            )
            if lo <= cutoff:
                touch[i] = touch[j] = True
    return all(touch)


def assembly_gate(rows, cutoff=CONTACT_A):
    """(rows that hold their chains together, n_dropped, n_unreadable).

    A structure whose file cannot be read is KEPT (the gate has nothing to judge it on) and counted, so a
    pool of unreadable paths shows up as such instead of silently gating nothing. Falls back to the whole pool
    rather than leaving a target with nothing to submit.
    """
    kept, dropped, unreadable = [], 0, 0
    for r in rows:
        try:
            ok = chains_in_contact(r["pdb_path"], cutoff)
        except OSError:
            ok, unreadable = True, unreadable + 1
        kept.append(r) if ok else None
        dropped += not ok
    return (kept, dropped, unreadable) if kept else (rows, 0, unreadable)


def _f(x, default=-1.0):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


# ----------------------------- BASE policy ------------------------------------
def base_policy_top5(rows, rank_by="plddt", max_per_ckpt=1, top_n=5, want_max=True):
    """Reproduce the frozen BASE policy: per (member) keep its best `max_per_ckpt` by `rank_by`,
    then pool and take the global top `top_n`. `rows` need 'member' + the rank_by field.

    NB: gpde ranks ASCENDING (lower better); plddt/ptm/ranking_score DESCENDING. Pass want_max
    accordingly (default True for plddt).
    """
    sign = -1.0 if want_max else 1.0
    by_member = {}
    for r in rows:
        by_member.setdefault(r["member"], []).append(r)
    pre = []
    for m, rs in by_member.items():
        rs2 = sorted(rs, key=lambda r: sign * _f(r.get(rank_by)))
        pre.extend(rs2[:max_per_ckpt])
    pre.sort(key=lambda r: sign * _f(r.get(rank_by)))
    return pre[:top_n]


# ----------------------------- EXPERT funnel ----------------------------------
def pairwise_tm(pdb_a, pdb_b, timeout=300):
    """USalign C1' TM (min of the two normalizations) between two RNA PDBs; None on failure."""
    try:
        r = subprocess.run(
            [USALIGN, pdb_a, pdb_b, "-atom", " C1'", "-mol", "RNA"], capture_output=True, text=True, timeout=timeout
        )
        tms = re.findall(r"TM-score=\s+([\d.]+)", r.stdout)
        return min(float(tms[0]), float(tms[1])) if len(tms) >= 2 else None
    except Exception:
        return None


def expert_top5(rows, top_n=5, diversity_tm=DIVERSITY_TM, one_per_cell=True, require_gate=True):
    """The dynamic EXPERT selection funnel.

    rows: scored pool dicts with keys pdb_path, member, msa, plddt, valid(bool), gate_pass(bool),
          composite(float).
    Funnel:
      1. VALIDITY (broken backbone / failed physics) drops no model: it is the last tiebreak of step 3.
      2. CONSTRAINT gate: drop gate_pass==False (hard clauses) IF require_gate and >=top_n survive;
         else relax (rank everything) so we always return 5 (a hard gate that empties the pool is a
         brief/scorer error, not a reason to ship nothing; log it).
      3. RANK by composite desc, then pLDDT, then valid.
      4. TM-DIVERSITY hedge: greedily accept; skip a candidate whose USalign C1' TM to an already
         accepted pick >= diversity_tm (same fold), and (if one_per_cell) cap one pick per
         (member,msa). Backfill from the skipped pool if <top_n after the diverse pass.
    Returns (picks, meta) where meta records gate/diversity decisions for the rationale log.
    """
    meta = {"n_in": len(rows)}
    meta["n_valid"] = sum(1 for r in rows if r.get("valid", True))
    # Validity is a TIEBREAK, not a filter: chain-break validity barely tracks accuracy within a target, and
    # a hard gate on it drops good models. So we never DROP a model for being "invalid"; we only prefer
    # valid ones among otherwise-equal candidates (see the rank key below).
    gated = [r for r in rows if r.get("gate_pass", True)]
    if require_gate and len(gated) >= top_n:
        pool = gated
        meta["gate"] = f"applied ({len(gated)} pass constraint gate)"
    else:
        pool = rows
        meta["gate"] = f"relaxed (only {len(gated)} pass hard gate; ranking all)" if require_gate else "off"

    # rank: composite (mechanism) -> plddt (strong confidence prior) -> valid (weak tiebreak)
    pool = sorted(pool, key=lambda r: (-_f(r.get("composite")), -_f(r.get("plddt")), -int(bool(r.get("valid", True)))))

    picks, cells = [], set()
    for r in pool:
        if len(picks) >= top_n:
            break
        cell = (r.get("member"), r.get("msa"))
        if one_per_cell and cell in cells:
            continue
        too_similar = False
        if diversity_tm < 1.0:  # diversity off (>=1.0) -> skip the USalign calls entirely
            for p in picks:
                tm = pairwise_tm(r["pdb_path"], p["pdb_path"])
                if tm is not None and tm >= diversity_tm:
                    too_similar = True
                    break
        if too_similar:
            continue
        picks.append(r)
        cells.add(cell)
    # backfill (relax diversity/cell) to reach top_n
    for r in pool:
        if len(picks) >= top_n:
            break
        if r not in picks:
            picks.append(r)
    meta["n_picks"] = len(picks)
    meta["picks"] = [
        {
            "pdb_path": p["pdb_path"],
            "member": p.get("member"),
            "msa": p.get("msa"),
            "composite": p.get("composite"),
            "plddt": p.get("plddt"),
            "gate_pass": p.get("gate_pass"),
        }
        for p in picks
    ]
    return picks[:top_n], meta


def _cellbase(pdb_path):
    """Fleet cell from the pool path, with the _msa(on|off) suffix stripped."""
    c = re.sub(r".*/pool/", "", pdb_path).split("/")[0]
    return re.sub(r"_msa(on|off)$", "", c)


def _cell_of(row):
    """Cell of a pool row, robust to both layouts: prefer the explicit `member` column (the skill's
    ingest_pool naming; msa is a separate column) and fall back to the benchmark pool path (cell encoded
    as pool/<cell>_msa{on,off}/). Always strips a trailing _msa(on|off)."""
    m = row.get("member") if isinstance(row, dict) else None
    if m:
        return re.sub(r"_msa(on|off)$", "", m)
    return _cellbase(row["pdb_path"])


def _conf(pdb_path, fld, row=None):
    """Read a confidence field from the pred's own summary_confidence JSON; fall back to the row's column if
    the JSON is absent. -1 on a total miss so it sorts last."""
    j = pdb_path.replace("_sample_", "_summary_confidence_sample_").replace(".pdb", ".json")
    try:
        v = json.load(open(j)).get(fld, None)
        if v is not None:
            return v
    except Exception:
        pass
    if row is not None and row.get(fld) not in (None, ""):
        return row.get(fld)
    return -1


def _open_csv(path):
    """Open a template CSV for reading as text, gzipped (*.gz, as mmseqs_one / mmseqs_templates write) or not."""
    import gzip

    return gzip.open(path, "rt") if str(path).endswith(".gz") else open(path)


def _rank_key(row, fld):
    """Sort key, best first: missing values (a negative read, the -1 miss sentinel) last, then `fld` in its own
    direction (LOWER_BETTER ascending, the rest descending), then pLDDT."""
    v = _f(_conf(row["pdb_path"], fld, row))
    return (v < 0, v if fld in LOWER_BETTER else -v, -_f(_conf(row["pdb_path"], "plddt", row)))


def missing_conf(rows, fld):
    """Rows whose `fld` is in neither the summary JSON beside pdb_path nor the row's own column."""
    return [r for r in rows if _conf(r["pdb_path"], fld, r) in (-1, None, "")]


def backfill_to_n(picks, rows, n=5, rank_by=None):
    """Pad a DEPLOY bundle to n models when the selector returned fewer (a <5-model CASP bundle). Adds the
    next-best distinct preds round-robin across cells, each cell ranked within itself (no cross-cell scale mixing) by `rank_by`, or
    by its own RANKBY field when None, in that field's direction, pLDDT breaking ties. Candidates pass the
    assembly gate first. This is DEPLOY-LAYER ONLY: the selectors' own output is untouched.
    Returns (picks, n_gated_out)."""
    have = {p["pdb_path"] for p in picks}
    rows, n_gated, _ = assembly_gate(rows)
    by_cell = {}
    for r in rows:
        by_cell.setdefault(_cell_of(r), []).append(r)
    for c, rs in by_cell.items():
        fld = rank_by or RANKBY.get(c, "plddt")
        rs.sort(key=lambda r: _rank_key(r, fld))
    cells = [c for c in dict.fromkeys([_cell_of(p) for p in picks] + list(by_cell)) if c in by_cell]
    out, ptr = list(picks), {c: 0 for c in by_cell}
    added = True
    while len(out) < n and added:
        added = False
        for c in cells:
            rs = by_cell.get(c, [])
            while ptr[c] < len(rs):
                r = rs[ptr[c]]
                ptr[c] += 1
                if r["pdb_path"] not in have:
                    out.append(r)
                    have.add(r["pdb_path"])
                    added = True
                    break
            if len(out) >= n:
                break
    return out[:n], n_gated


# ------------------ OPEN: the deployable selection ------------------
#   3 confidence slots: one pick per member by pLDDT, ANY member (template-fed or not), top 3
#   2 obedience slots: the most template-obedient structures from template-fed members, skipping picks already
#     taken (NOT one per member). Obedience = chain-length-weighted mean over the TRUST-gated templated chains.
# Without a TRUST-gated templated chain it is one-per-member pLDDT top-5.


def _template_c1_pdb(templates_csv):
    """Slot-1 template of one chain as a C1'-only PDB. Returns (path, n_residues_with_coords)."""
    import csv, tempfile

    fh = tempfile.NamedTemporaryFile("w", suffix=".pdb", delete=False)
    n = 0
    for r in csv.DictReader(_open_csv(templates_csv)):
        try:
            x, y, z = float(r["x_1"]), float(r["y_1"]), float(r["z_1"])
        except (TypeError, ValueError, KeyError):
            continue
        if x != x:
            continue
        n += 1
        fh.write(
            f"ATOM  {n:5d}  C1' {r['resname']:>3} A{int(r['resid']):4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C\n"
        )
    fh.write("END\n")
    fh.close()
    return fh.name, n


def chain_obedience_tm(pred_pdb, chain, templates_csv, timeout=120):
    """TM(one predicted chain -> that chain's fed template), template-normalized. The chain is extracted first
    because USalign's default -ter scores only the FIRST chain of a multi-chain file. None when undefined
    (blank template, chain absent, USalign failure)."""
    import tempfile

    tpl, n_tpl = _template_c1_pdb(templates_csv)
    ch = tempfile.NamedTemporaryFile("w", suffix=".pdb", delete=False)
    n_pred = 0
    for l in open(pred_pdb):
        if l.startswith(("ATOM", "HETATM")) and l[21] == chain:
            ch.write(l)
            n_pred += l[12:16].strip() == "C1'"
    ch.write("END\n")
    ch.close()
    try:
        if n_tpl == 0 or n_pred == 0:
            return None
        r = subprocess.run(
            [USALIGN, ch.name, tpl, "-atom", " C1'", "-mol", "RNA"], capture_output=True, text=True, timeout=timeout
        )
        tms = re.findall(r"TM-score=\s+([\d.]+)", r.stdout)
        return float(tms[1]) if len(tms) >= 2 else None
    except Exception:
        return None
    finally:
        os.remove(tpl)
        os.remove(ch.name)


def structure_obedience_tm(pred_pdb, chain_templates):
    """Chain-length-weighted mean obedience over {chain: templates_csv} (TRUST-gated templated chains only).
    Chain length = template CSV row count. Chains with no defined obedience are skipped; None if none remain."""
    import csv

    num = den = 0.0
    for chain, csv_path in sorted(chain_templates.items()):
        tm = chain_obedience_tm(pred_pdb, chain, csv_path)
        if tm is None:
            continue
        n = sum(1 for _ in csv.DictReader(_open_csv(csv_path)))
        num += tm * n
        den += n
    return num / den if den else None


def open_top5(rows, chain_templates=None, top_n=5, n_conf=3, obedience=None, tpl_members=OPEN_TPL_MEMBERS):
    """The open policy. `chain_templates` = {chain: templates_csv} for the chains the template check TRUSTED and
    templated (empty/None => no obedience slots). `obedience` may be a precomputed {pdb_path: tm}. Every member ranks by
    pLDDT, as in the benchmark. Multi-chain structures pass the assembly gate first. Returns (picks, meta)."""
    rows, n_dropped, n_unreadable = assembly_gate(rows)
    by_member = {}
    for r in rows:
        by_member.setdefault(_cell_of(r), []).append(r)
    plddt = lambda r: _f(_conf(r["pdb_path"], "plddt", r))
    best = sorted((max(rs, key=plddt) for rs in by_member.values()), key=lambda r: -plddt(r))
    if not chain_templates:
        picks = best[:top_n]
        mode = "one-per-member pLDDT top-5 (no TRUST-gated templated chain)"
    else:
        conf = best[:n_conf]
        seen = {r["pdb_path"] for r in conf}
        tarm = [r for r in rows if _cell_of(r) in tpl_members]
        if obedience is None:
            obedience = {r["pdb_path"]: structure_obedience_tm(r["pdb_path"], chain_templates) for r in tarm}
        obey = [
            r for r in sorted(tarm, key=lambda r: -_f(obedience.get(r["pdb_path"]), 0.0)) if r["pdb_path"] not in seen
        ][: top_n - n_conf]
        picks = conf + obey
        mode = f"open ({len(conf)} any-member pLDDT + {len(obey)} tpl-obedience)"
    meta = {
        "mode": mode,
        "chains": sorted(chain_templates or {}),
        "assembly_gate": {"dropped": n_dropped, "unreadable": n_unreadable},
        "picks": [
            {"pdb_path": p["pdb_path"], "cell": _cell_of(p), "obedience": (obedience or {}).get(p["pdb_path"])}
            for p in picks
        ],
    }
    return picks[:top_n], meta


# ------------------ Interface PDE (SEL-06): protein-RNA complexes ------------------
# Global pLDDT is dominated by protein tokens on these targets, so within each member the pick is the structure with
# the lowest interface PDE, chain_pair_gpde[protein][rna]. Interface PDE is compared only within one member; members
# are ordered as the open policy orders them (best pLDDT first). A short pool is filled round-robin with each member's
# next best.


def chain_index(letter):
    """Asym index of a chain letter: A..Z -> 0..25, chain_<n> -> n (REFERENCE section 2)."""
    if letter.startswith("chain_") and letter[6:].isdigit():
        return int(letter[6:])
    if len(letter) == 1 and "A" <= letter <= "Z":
        return ord(letter) - ord("A")
    raise ValueError(f"not a chain letter: {letter!r}")


def interface_pde(row, protein_chains, rna_chains):
    """Mean chain_pair_gpde[p][r] over the protein x RNA chain pairs (lower is better). The matrix comes from the
    summary JSON, else from the row's column (a JSON string). None when it is absent or lacks a chain."""
    pairs = [(chain_index(p), chain_index(r)) for p in protein_chains for r in rna_chains]
    m = _conf(row["pdb_path"], "chain_pair_gpde", row)
    if isinstance(m, str):
        try:
            m = json.loads(m)
        except ValueError:
            return None
    if not isinstance(m, list) or not pairs:
        return None
    try:
        vals = [float(m[i][j]) for i, j in pairs]
    except (IndexError, TypeError, ValueError):
        return None
    return sum(vals) / len(vals)


def interface_top5(rows, protein_chains, rna_chains, top_n=5):
    """SEL-06 selector. Assembly gate first; rows without an interface PDE are left out and counted. Returns
    (picks, meta)."""
    rows, n_dropped, n_unreadable = assembly_gate(rows)
    ipde = {r["pdb_path"]: interface_pde(r, protein_chains, rna_chains) for r in rows}
    plddt = lambda r: _f(_conf(r["pdb_path"], "plddt", r))
    by_member = {}
    for r in rows:
        if ipde[r["pdb_path"]] is not None:
            by_member.setdefault(_cell_of(r), []).append(r)
    order = sorted(by_member, key=lambda c: -max(plddt(r) for r in by_member[c]))
    for c in order:
        by_member[c].sort(key=lambda r: (ipde[r["pdb_path"]], -plddt(r)))
    picks, depth = [], 0
    while len(picks) < top_n and any(depth < len(by_member[c]) for c in order):
        for c in order:
            if depth < len(by_member[c]) and len(picks) < top_n:
                picks.append(by_member[c][depth])
        depth += 1
    n_first = min(len(order), top_n)
    meta = {
        "mode": f"interface-PDE ({n_first} one-per-member + {len(picks) - n_first} next-best round-robin; "
        f"protein {','.join(protein_chains)} x RNA {','.join(rna_chains)})",
        "no_interface_pde": sum(v is None for v in ipde.values()),
        "assembly_gate": {"dropped": n_dropped, "unreadable": n_unreadable},
        "picks": [
            {"pdb_path": p["pdb_path"], "cell": _cell_of(p), "interface_pde": ipde[p["pdb_path"]]} for p in picks
        ],
    }
    return picks, meta


def denovo_reserve_top5(rows, reserve=1, top_n=5, normal_rank_by="plddt"):
    """De novo contact arm DEPLOY selector: global-confidence normal top-(top_n - reserve) by `normal_rank_by`
    (default pLDDT) over the rows outside CONDITIONED_CELLS + `reserve` gpde-best preds of CONDITIONED_CELLS
    (ITT_contact, latest_contact). The de novo target is SUSPECT (no template), so the normal picks are a global
    top-N, NOT one per cell. gpde ranks ASCENDING (lower=better); conditioned preds with a
    missing/corrupt gpde are DROPPED so the -1 miss sentinel can't float to rank 1. Multi-chain structures
    pass the assembly gate first. Returns (picks, meta)."""
    rows, n_dropped, n_unreadable = assembly_gate(rows)
    normal = [r for r in rows if _cell_of(r) not in CONDITIONED_CELLS]
    cond = [
        r for r in rows if _cell_of(r) in CONDITIONED_CELLS and _f(_conf(r["pdb_path"], "gpde", r)) >= 0
    ]  # drop missing/corrupt gpde
    normal_top = sorted(normal, key=lambda r: -_f(_conf(r["pdb_path"], normal_rank_by, r)))[: top_n - reserve]
    cond_top = sorted(cond, key=lambda r: _f(_conf(r["pdb_path"], "gpde", r)))[:reserve]
    seen, picks = set(), []
    for r in normal_top + cond_top:
        if r["pdb_path"] in seen:
            continue
        seen.add(r["pdb_path"])
        picks.append(r)
    meta = {
        "mode": f"de-novo reserve-{len(cond_top)}(gpde) + {len(normal_top)} normal({normal_rank_by})",
        "n_conditioned_scored": len(cond),
        "reserved": len(cond_top),
        "assembly_gate": {"dropped": n_dropped, "unreadable": n_unreadable},
        "picks": [{"pdb_path": p["pdb_path"], "cell": _cell_of(p)} for p in picks],
    }
    return picks[:top_n], meta
