#!/usr/bin/env python3
"""select — the two selection authorities + best-of-N, shared by the skill and the benchmark.

Two authorities over ONE scored pool (docs/CASP/04_prediction_selection.md):

  BASE (frozen)   one slot per fleet member, ranked by pLDDT (max_per_ckpt=1, top_n=5). This
                  reproduces runner/rank_predictions.py::fleet_rank_and_symlink so the benchmark's
                  baseline is reproducible from any pool. (For on-disk benchmark pools the
                  precomputed fleet_top_5_by_plddt is identical — use that when present.)

  EXPERT (deployable) = free_protected_top5 (3 free-conf + 2 template-obedience). The composite/diversity
                  funnel below (expert_top5: VALIDITY gate -> CONSTRAINT gate -> composite RANK -> pLDDT
                  tiebreak -> TM-diversity hedge) is DEPRECATED (~0 over BASE; diversity hedge retired at
                  -0.014) — kept only for GATE diagnostics, NOT the selection authority.

A "row" is a dict with at least: pdb_path, member, msa, plddt (float). EXPERT rows additionally
carry: valid (bool, from rna_detectors.validity), gate_pass (bool, hard clauses), composite (float,
weighted rank clauses). best_of() consumes a scored-vs-GT TSV row with the metric column.
"""
from __future__ import annotations
import subprocess, re, json, os

# USalign binary: override with USALIGN_BIN env var (see bundle README "Running the engine").
# Absent binary → obedience_tm/pairwise_tm return None (TRUST-arm obedience coerces to 0.0, diversity hedge off).
USALIGN = os.environ.get("USALIGN_BIN", "$MAMBA_ROOT_PREFIX/envs/nucleo/bin/USalign")
DIVERSITY_TM = 0.85   # two picks with USalign C1' TM >= this are "the same fold" -> hedge

# Fleet-cell -> confidence field used as the per-cell ranker (the BASE/EXPERT free picks).
# Matches benchmark_full_v343/score_picks_all.py::RB exactly.
RANKBY = {"A1_complex_no_tpl": "plddt", "A2_complex_tpl": "plddt", "A3_rnaonly_no_tpl": "ptm",
          "A3_rnaonly_no_tpl_wildcard": "ranking_score", "A4_rnaonly_tpl": "ptm", "ITT_3dtoken": "plddt",
          "ITT_contact": "gpde",   # de-novo contact-conditioned arm — ranks by gpde (LOWER better)
          "A1_complex_no_tpl_re0512": "plddt", "A2_complex_tpl_re0512": "plddt"}   # re0512 fine-tune complex cells
NOTPL_CELLS = ("A1_complex_no_tpl", "A3_rnaonly_no_tpl", "A3_rnaonly_no_tpl_wildcard",
               "A1_complex_no_tpl_re0512")   # free pool (+ re0512 complex free cell)
TPLARM_CELLS = ("A2_complex_tpl", "A4_rnaonly_tpl", "ITT_3dtoken",
                "A2_complex_tpl_re0512")     # template arm (+ re0512 complex tpl cell)
CONDITIONED_CELLS = ("ITT_contact",)   # Stage-5 de-novo RNet-PK contact-conditioned arm (reserve-1 slot, gpde)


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
        r = subprocess.run([USALIGN, pdb_a, pdb_b, "-atom", " C1'", "-mol", "RNA"],
                           capture_output=True, text=True, timeout=timeout)
        tms = re.findall(r"TM-score=\s+([\d.]+)", r.stdout)
        return min(float(tms[0]), float(tms[1])) if len(tms) >= 2 else None
    except Exception:
        return None


def expert_top5(rows, top_n=5, diversity_tm=DIVERSITY_TM, one_per_cell=True,
                require_gate=True):
    """The dynamic EXPERT selection funnel.

    rows: scored pool dicts with keys pdb_path, member, msa, plddt, valid(bool), gate_pass(bool),
          composite(float).
    Funnel:
      1. VALIDITY gate  — drop valid==False (broken backbone / failed physics).
      2. CONSTRAINT gate — drop gate_pass==False (hard clauses) IF require_gate and >=top_n survive;
         else relax (rank everything) so we always return 5 (a hard gate that empties the pool is a
         brief/scorer error, not a reason to ship nothing — log it).
      3. RANK by composite desc, pLDDT tiebreak.
      4. TM-DIVERSITY hedge: greedily accept; skip a candidate whose USalign C1' TM to an already
         accepted pick >= diversity_tm (same fold), and (if one_per_cell) cap one pick per
         (member,msa). Backfill from the skipped pool if <top_n after the diverse pass.
    Returns (picks, meta) where meta records gate/diversity decisions for the rationale log.
    """
    meta = {"n_in": len(rows)}
    meta["n_valid"] = sum(1 for r in rows if r.get("valid", True))
    # Validity is a TIEBREAK, not a filter: in our evaluation runs, chain-break validity had ~0 within-target
    # correlation with GT quality, and hard-gating on it threw away near-oracle models in pilots
    # (tpr1e 0.538 vs 0.579). So we never DROP a model for being "invalid"; we only prefer valid
    # ones among otherwise-equal candidates (see the rank key below).
    gated = [r for r in rows if r.get("gate_pass", True)]
    if require_gate and len(gated) >= top_n:
        pool = gated
        meta["gate"] = f"applied ({len(gated)} pass constraint gate)"
    else:
        pool = rows
        meta["gate"] = (f"relaxed (only {len(gated)} pass hard gate; ranking all)"
                        if require_gate else "off")

    # rank: composite (mechanism) -> plddt (strong confidence prior) -> valid (weak tiebreak)
    pool = sorted(pool, key=lambda r: (-_f(r.get("composite")), -_f(r.get("plddt")),
                                       -int(bool(r.get("valid", True)))))

    picks, cells = [], set()
    skipped = []
    for r in pool:
        if len(picks) >= top_n:
            break
        cell = (r.get("member"), r.get("msa"))
        if one_per_cell and cell in cells:
            skipped.append(r); continue
        too_similar = False
        if diversity_tm < 1.0:   # diversity off (>=1.0) -> skip the USalign calls entirely
            for p in picks:
                tm = pairwise_tm(r["pdb_path"], p["pdb_path"])
                if tm is not None and tm >= diversity_tm:
                    too_similar = True; break
        if too_similar:
            skipped.append(r); continue
        picks.append(r); cells.add(cell)
    # backfill (relax diversity/cell) to reach top_n
    for r in pool:
        if len(picks) >= top_n:
            break
        if r not in picks:
            picks.append(r)
    meta["n_picks"] = len(picks)
    meta["picks"] = [{"pdb_path": p["pdb_path"], "member": p.get("member"), "msa": p.get("msa"),
                      "composite": p.get("composite"), "plddt": p.get("plddt"),
                      "gate_pass": p.get("gate_pass")} for p in picks]
    return picks[:top_n], meta


# ------------------ FREE-PROTECTED EXPERT (the deployable) --------------------
# This is the validated deployable EXPERT selection (in our evaluation runs it raised mean TM over BASE, with no
# per-target harm). It reproduces
# benchmark_full_v343/score_picks_all.py byte-for-byte:
#   free pool (no-tpl A1/A3/A3wild) confidence-top-3 (per-cell RANKBY)
#   + (TRUST-gated, template fed) template-arm (A2/A4/ITT) obedience-top-2
#   where obedience = USalign C1' TM(pred -> the FED template), normalized by the template.
# The free picks protect BASE quality on well-folded targets; the obedience picks capture the
# poor-fold niche. Distinct from the (deprecated, ~0) composite-rank+diversity expert_top5 above.

def _cellbase(pdb_path):
    """Fleet cell from the pool path, with the _msa(on|off) suffix stripped (matches score_stageC)."""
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
    """Read a confidence field from the pred's own summary_confidence JSON (self-contained, matches
    score_picks_all.py::conf); fall back to the row's column if the JSON is absent. -1 on a total miss
    so it sorts last."""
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


def obedience_tm(pred_pdb, template_pdb, timeout=120):
    """How well a prediction OBEYS the fed template: USalign C1' TM(pred -> template) normalized by
    the TEMPLATE length (the 2nd TM-score). None on failure. (NB this is the 2nd normalization, NOT
    the min used by pairwise_tm — matches score_picks_all.py::tmf for obedience ranking.)"""
    try:
        r = subprocess.run([USALIGN, pred_pdb, template_pdb, "-atom", " C1'", "-mol", "RNA"],
                           capture_output=True, text=True, timeout=timeout)
        tms = re.findall(r"TM-score=\s+([\d.]+)", r.stdout)
        return float(tms[1]) if len(tms) >= 2 else None
    except Exception:
        return None


def slot1_template_pdb(templates_csv):
    """Write the slot-1 fed template as a C1'-only PDB from a Stage-2 A.templates.csv (cols resname,
    resid, x_1/y_1/z_1) — the structure obedience is measured against. Returns a temp path or None.
    Self-contained mirror of benchmark_full_v343/score_stageC.slot1_pdb."""
    import csv, tempfile
    if not templates_csv or not __import__("os").path.exists(templates_csv):
        return None
    rows = list(csv.DictReader(open(templates_csv)))
    tmp = tempfile.mktemp(suffix=".pdb")
    wrote = 0
    with open(tmp, "w") as o:
        for i, r in enumerate(rows, 1):
            x, y, z = r.get("x_1", ""), r.get("y_1", ""), r.get("z_1", "")
            if x and y and z:
                o.write(f"ATOM  {i:>5d}  C1' {r['resname']:>3s} A{int(r['resid']):>4d}    "
                        f"{float(x):8.3f}{float(y):8.3f}{float(z):8.3f}  1.00 50.00           C\n")
                wrote += 1
        o.write("END\n")
    return tmp if wrote else None


def _pick_by(rows, keyfn, n):
    """sorted(rows, keyfn) then keep one per cell, up to n (matches score_picks_all.py::topk)."""
    out, seen = [], set()
    for r in sorted(rows, key=keyfn):
        c = _cell_of(r)
        if c in seen:
            continue
        out.append(r); seen.add(c);
        if len(out) >= n:
            break
    return out


def backfill_to_n(picks, rows, n=5):
    """Pad a DEPLOY bundle to n models when the selector returned fewer — free_protected_top5 at gate=SUSPECT
    yields only 3 (one per NOTPL cellbase), which would ship a <5-model CASP bundle. Adds the next-best distinct
    preds round-robin across cells (each cell ranked by its own RANKBY, so no cross-cell scale mixing). This is
    DEPLOY-LAYER ONLY — the selectors' own output is untouched, so the benchmark reproduction (which calls
    free_protected_top5 directly) is unaffected."""
    have = {p["pdb_path"] for p in picks}
    by_cell = {}
    for r in rows:
        by_cell.setdefault(_cell_of(r), []).append(r)
    for c, rs in by_cell.items():
        fld = RANKBY.get(c, "plddt")
        rs.sort(key=lambda r: -_f(_conf(r["pdb_path"], fld, r)))
    cells = list(dict.fromkeys([_cell_of(p) for p in picks] + list(by_cell)))
    out, ptr = list(picks), {c: 0 for c in by_cell}
    added = True
    while len(out) < n and added:
        added = False
        for c in cells:
            rs = by_cell.get(c, [])
            while ptr[c] < len(rs):
                r = rs[ptr[c]]; ptr[c] += 1
                if r["pdb_path"] not in have:
                    out.append(r); have.add(r["pdb_path"]); added = True; break
            if len(out) >= n:
                break
    return out[:n]


def free_protected_top5(rows, template_pdb=None, gate="SUSPECT", top_n=5, obedience=None):
    """The deployable EXPERT selection. `rows` need only `pdb_path` (confidence + cell are read from
    the pred's own files). `template_pdb` = the slot-1 fed template (e.g. score_stageC.slot1_pdb);
    `gate` = the Stage-2 trust verdict ('TRUST' to use the template arm). `obedience` may be a
    precomputed {pdb_path: tm} map (else computed via USalign). Returns (picks, meta).

    gate==TRUST + template: 3 free-conf (no-tpl) + 2 template-obedience (A2/A4/ITT) picks, deduped,
    best-of-5. Otherwise: free-conf top-5 (== BASE, since the no-tpl arm has 3 cellbases)."""
    free = [r for r in rows if _cell_of(r) in NOTPL_CELLS]
    tarm = [r for r in rows if _cell_of(r) in TPLARM_CELLS]

    def conf_key(r):
        fld = RANKBY.get(_cell_of(r), "plddt")
        return -_f(_conf(r["pdb_path"], fld, r))

    if gate == "TRUST" and template_pdb:
        if obedience is None:
            obedience = {r["pdb_path"]: obedience_tm(r["pdb_path"], template_pdb) for r in tarm}
        free3 = _pick_by(free, conf_key, 3)
        tarm2 = _pick_by(tarm, lambda r: -_f(obedience.get(r["pdb_path"]), 0.0), 2)
        picks, seen = [], set()
        for r in free3 + tarm2:               # dict.fromkeys-style order-preserving dedup, cap top_n
            if r["pdb_path"] in seen:
                continue
            seen.add(r["pdb_path"]); picks.append(r)
            if len(picks) >= top_n:
                break
        mode = f"free-protected ({len(free3)} free-conf + {len(tarm2)} tpl-obedience)"
    else:
        picks = _pick_by(free, conf_key, top_n)
        mode = "free-conf top-5 (= BASE: no template / not TRUST-gated)"
    meta = {"gate": gate, "mode": mode,
            "picks": [{"pdb_path": p["pdb_path"], "cell": _cell_of(p)} for p in picks]}
    return picks[:top_n], meta


ENS_SIGNALS = ["plddt", "ptm", "ranking_score", "gpde"]   # gpde is LOWER-better; the rest HIGHER-better
ENS_LOWER = {"gpde"}


def _ensemble_scores(rows):
    """Per-pred mean rank-percentile across the confidence signals (higher=better; gpde inverted). None if a
    pred has no available signal. This is the ensemble validated in reselect_test.py."""
    vals = {s: sorted(_f(_conf(r["pdb_path"], s, r)) for r in rows if _conf(r["pdb_path"], s, r) is not None)
            for s in ENS_SIGNALS}
    out = {}
    for r in rows:
        ps = []
        for s in ENS_SIGNALS:
            v = _conf(r["pdb_path"], s, r)
            if v is None or not vals[s]:
                continue
            v = _f(v); lo = s in ENS_LOWER
            ps.append(sum(1 for x in vals[s] if (x <= v) == (not lo)) / len(vals[s]))
        out[r["pdb_path"]] = sum(ps) / len(ps) if ps else None
    return out


def ensemble_top5(rows, top_n=5, protect_plddt=3):
    """Free-protected multi-signal ENSEMBLE re-selection (reselect_test.py: +0.032 mean over pLDDT-top-5, +0.040
    on NATURAL monomers; the driver is gpde, which the per-cell RANKBY never uses). Keeps pLDDT-top-`protect_plddt`
    + ensemble-top-(top_n-protect_plddt), best-of-`top_n`.
    Use on NATURAL targets only — on de-novo designs / aptamers gpde is miscalibrated (see denovo arm), so keep
    free_protected there. NET-positive PRIOR, not strict no-harm (glycine riboswitches regress ~-0.04)."""
    ens = _ensemble_scores(rows)
    have = [r for r in rows if ens.get(r["pdb_path"]) is not None]
    p_top = sorted(rows, key=lambda r: -_f(_conf(r["pdb_path"], "plddt", r)))[:protect_plddt]
    e_top = sorted(have, key=lambda r: -ens[r["pdb_path"]])[:top_n - protect_plddt]
    seen, picks = set(), []
    for r in p_top + e_top:
        if r["pdb_path"] in seen:
            continue
        seen.add(r["pdb_path"]); picks.append(r)
    meta = {"mode": f"free-protected ensemble (plddt{protect_plddt}+ens{top_n - protect_plddt})",
            "picks": [{"pdb_path": p["pdb_path"], "cell": _cell_of(p), "ens": round(ens.get(p["pdb_path"]) or 0, 3)}
                      for p in picks]}
    return picks[:top_n], meta


def denovo_reserve_top5(rows, reserve=1, top_n=5, normal_rank_by="plddt"):
    """Stage-5 de-novo arm DEPLOY selector (matches de_novo_contact_sim/score_sim.py exactly):
    global-confidence normal top-(top_n - reserve) + `reserve` gpde-best contact-conditioned (ITT_contact)
    preds. The de-novo target is SUSPECT (no template), so the normal picks = global pLDDT top-N (like the
    validated sim's `n_tm[:top_n-reserve]`), NOT free_protected's one-per-cellbase. gpde ranks ASCENDING
    (lower=better); preds with a missing/corrupt gpde are DROPPED so the -1 miss sentinel can't float to
    rank-1 (red-team denovo_break#4). Returns (picks, meta)."""
    normal = [r for r in rows if _cell_of(r) not in CONDITIONED_CELLS]
    cond = [r for r in rows if _cell_of(r) in CONDITIONED_CELLS
            and _f(_conf(r["pdb_path"], "gpde", r)) >= 0]          # drop missing/corrupt gpde
    normal_top = sorted(normal, key=lambda r: -_f(_conf(r["pdb_path"], normal_rank_by, r)))[:top_n - reserve]
    cond_top = sorted(cond, key=lambda r: _f(_conf(r["pdb_path"], "gpde", r)))[:reserve]
    seen, picks = set(), []
    for r in normal_top + cond_top:
        if r["pdb_path"] in seen:
            continue
        seen.add(r["pdb_path"]); picks.append(r)
    meta = {"mode": f"de-novo reserve-{len(cond_top)}(gpde) + {len(normal_top)} normal({normal_rank_by})",
            "n_conditioned_scored": len(cond), "reserved": len(cond_top),
            "picks": [{"pdb_path": p["pdb_path"], "cell": _cell_of(p)} for p in picks]}
    return picks[:top_n], meta


# ----------------------------- best-of-N --------------------------------------
def best_of(scored_rows, metric="lddt_ost", want_max=True):
    """Best-of-N over a set of scored-vs-GT rows (CASP best-of-5). Returns (best_value, best_row)."""
    vals = [(_f(r.get(metric)), r) for r in scored_rows if r.get(metric) not in ("", "None", None)]
    if not vals:
        return None, None
    return (max if want_max else min)(vals, key=lambda x: x[0])
