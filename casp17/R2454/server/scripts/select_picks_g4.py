#!/usr/bin/env python3
"""Select BASE and EXPERT top-5 for R2453 / R2454 from the scored pool.

BASE  - the frozen automated policy, NOT forked: one slot per fleet member (cell),
        best by that member's rank_by (pLDDT for these fleets), cross-cell top-5,
        drawn from the single canonical run (calibrated_20260424_re0512_msa_both on
        the target's primary register arm). Reported as-is, including whether it
        passes the G4 gate - that comparison is the point of keeping it honest.

EXPERT - free-protected, with a physical-admissibility gate applied FIRST:
        1. valid (no detector error)
        2. THREE complete G-tetrads with the full 24-bond Hoogsteen network
        3. zero inverted riboses
        4. no sibling-register contamination (tetrads using G11, forbidden by 11A)
        then free-protected top-5 = 3 confidence picks from the template-FREE cells
        + 2 obedience picks from the template-fed cells, best-of-5.

        For R2453 the tract-3 register is genuinely contested, so ONE slot is
        reserved for the bulged (register C) family when a gate-passing bulged model
        exists. That is a named fold_uncertainty_axis hedge, not a blanket diversity
        hedge (which is retired).

Gate rationale: "it is a 3-layer parallel G-quadruplex" is established EXPERIMENT
(CD, Tm ~60 C, three solved siblings), so it may gate. The specific tract-3 REGISTER
is a hypothesis about the answer, so it may only rank/hedge - never gate.
"""
from __future__ import annotations
import argparse, collections, csv, json, shutil, sys
from collections import defaultdict
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent

# CONFIDENCE CHANNEL — one channel for everything, and it must be pLDDT.
#
# An earlier version applied a per-checkpoint rank_by dict (A3/A4 -> ptm, wildcard ->
# ranking_score, rest -> plddt) and then SORTED THE RESULTS TOGETHER. Those channels live on
# incommensurate scales in this pool -- pLDDT 62-90, pTM 0.03-0.42, ranking_score 0.006-0.10 --
# so a single sort over the mixture partitions by CHANNEL, not by confidence: every pTM cell is
# forced below every pLDDT cell regardless of model quality. Measured in-spec inversion:
# A1_msaoff pLDDT 76.6 outranked A3_msaon pLDDT 82.5.
#
# It was also factually wrong for THIS fleet: calibrated_20260424_re0512_msa_both declares NO
# per-ckpt rank_by (its header comment claiming otherwise is false), and every row of the
# fleet's own emitted manifest reads local_rank_by = plddt.
CONF_FIELD = "plddt"
CANONICAL_SPEC = "calibrated_20260424_re0512_msa_both"

# ---------------------------------------------------------------------------------------
# BASE identity is FROZEN and is deliberately NOT derived from CANONICAL_SPEC.
#
# A guard written as `{picked specs} - {CANONICAL_SPEC}` is vacuous: it compares the picks
# against the very variable used to select them, so widening CANONICAL_SPEC to a later fleet
# defeats the filter AND the assertion at once. (Caught by a negative control on 2026-08-01 —
# the first version of this guard did not fire when exact_balanced was forced into BASE.)
# The frozen baseline's identity is therefore an independent literal, plus an explicit denylist
# of everything that postdates it or is bespoke to this target.
FROZEN_BASE_SPEC = "calibrated_20260424_re0512_msa_both"
BASE_FORBIDDEN_SPECS = (
    "exact_balanced_20260723",   # created LATER than calibrated_20260424; not the frozen policy
    "atomtpl",                   # bespoke per-target atom-template arm; EXPERT-only by construction
)


def is_template_fed(cell: str) -> bool:
    # the atom-template arm is a template cell by construction (its "cell" is the spec name)
    if cell.startswith("atomtpl"):
        return True
    return "_tpl" in cell and "no_tpl" not in cell and "notpl" not in cell


def base_ckpt(cell: str) -> str:
    for suf in ("_msaon", "_msaoff"):
        if cell.endswith(suf):
            return cell[: -len(suf)]
    return cell


def rank_value(row):
    """Confidence for ordering, higher = better. ONE channel for every cell (see CONF_FIELD)."""
    try:
        return float(row.get(CONF_FIELD))
    except (TypeError, ValueError):
        return -1e9


def add_within_spec_percentile(rows):
    """Confidence is NOT comparable across fleets, so rank each fleet on its own scale.

    Measured on this pool: `exact_balanced` reports the highest raw pLDDT of any fleet
    (max 93.4 vs calibrated's 90.2) while having the WORST 3'-outer tetrad area
    (47.43 vs 45.65 A^2 against a 42.25 +- 0.44 reference). Its confidence heads were
    re-trained on a frozen trunk, so its pLDDT scale differs. Ranking on raw cross-fleet
    pLDDT therefore promotes geometrically worse models -- the same class of error as
    comparing lddt/complex across rnaonly and complex checkpoints.

    Fix: order by percentile WITHIN each (spec), which is scale-free.
    """
    from collections import defaultdict
    by = defaultdict(list)
    for r in rows:
        by[r["spec"]].append(r)
    for spec, group in by.items():
        group.sort(key=rank_value)
        n = max(len(group) - 1, 1)
        for i, r in enumerate(group):
            r["_pct"] = i / n
    return rows


def pct_value(row):
    return row.get("_pct", 0.0)


def load(scored):
    rows = []
    for r in csv.DictReader(open(scored), delimiter="\t"):
        for k in ("plddt", "gpde", "ptm", "ranking_score"):
            try:
                r[k] = float(r[k])
            except (TypeError, ValueError, KeyError):
                r[k] = None
        for k in ("n_tetrads", "hoogsteen_total", "n_inverted_ribose", "n_syn", "n_pairs"):
            try:
                r[k] = int(r[k])
            except (TypeError, ValueError, KeyError):
                r[k] = None
        rows.append(r)
    return rows


def passes_gate(r):
    if r.get("detector_error"):
        return False, "detector_error"
    if r.get("n_tetrads") != 3:
        return False, f"n_tetrads={r.get('n_tetrads')}"
    if r.get("hoogsteen_total") != 24:
        return False, f"hoogsteen={r.get('hoogsteen_total')}"
    if r.get("n_inverted_ribose"):
        return False, f"inverted_ribose={r.get('inverted_ribose')}"
    if r.get("reg_sibling_9_11_hit") not in (None, "", "0", 0):
        return False, "sibling_register_contamination"
    # exact Phenix clashscore, when the shortlist has measured it. A heavy-atom vdW proxy is NOT
    # a substitute: Phenix is H-inclusive (Reduce protonates first) and a model can carry almost no
    # heavy-atom overlap yet score 72. Two picks slipped through on the proxy before this was added.
    ce = r.get("clashscore_exact")
    if ce not in (None, ""):
        try:
            if float(ce) > 2.0:
                return False, f"clashscore={float(ce):.2f}"
        except (TypeError, ValueError):
            pass
    return True, ""


_TRIO_CACHE = {}


def trio_flags(r):
    """Does this model carry the dissertation's conformation-2 signatures?

    Thesis abstract, second BCL2 G4 conformation: "one guanine in syn conformation, multiple
    guanines with C2'-endo sugar puckers, and an unconventional central tetrad element."
    Measured here on the TETRAD residues only (a syn or C2'-endo LOOP residue is unremarkable).

    Detector validated on the references: G11 is C2'-endo in 20/20 frames of all three
    depositions and no other core guanine is, exactly as Wang et al. 2025 report.
    """
    f = r["file"]
    if f in _TRIO_CACHE:
        return _TRIO_CACHE[f]
    out = {"syn": [], "c2endo": [], "trio": False}
    try:
        import gemmi
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from g4_metrics import g4_report, chi_and_pucker
        p = f.replace(".cif", ".pdb")
        rep = g4_report(p)
        st = gemmi.read_structure(p); st.setup_entities()
        ch = st[0][0]
        for rid in sorted({int(x) for t in rep["tetrads"] for x in t.split("+")}):
            chi, P = chi_and_pucker(ch[rid - 1])
            # GENUINE syn only: chi >= 0. The bare IUPAC window [-90,+90] misclassifies a
            # distorted/high-anti sugar sitting at chi ~ -87 as "syn", and 46 of the 49 pool
            # models this flagged were exactly that. It also made the flag unstable: relax moved
            # one from -87.6 to -91.0 -- a 3 deg shift, not a base flip -- which read as the
            # feature being "destroyed". A real syn purine in a G4 clusters near +30..+90; the
            # 60 reference frames give a median core chi of -163 deg (all anti, as published).
            # GLYCOSIDIC CONVENTION, stated once because it has been misapplied twice:
            #   syn  = chi in [-90, +90]   (base over the sugar)
            #   anti = chi in [ 90, 270]   i.e. [90,180] U [-180,-90]
            # 'Genuine' syn = [0, +90]: the (-90, 0) band is where distorted/high-anti
            # sugars pile up (46 of 49 pool hits sat there, and relax moved one across the
            # -90 line by 3 deg). An UNBOUNDED `chi >= 0` is WRONG -- it admits the whole
            # anti range [90,180] and flagged a chi=173.5 deg anti guanine as syn.
            if chi is not None and 0.0 <= chi <= 90.0:
                out["syn"].append(rid)
            if P is not None and 144 <= P <= 180:
                out["c2endo"].append(rid)
        out["trio"] = bool(out["syn"]) and len(out["c2endo"]) >= 2
    except Exception:
        pass                      # absence of evidence only; never promotes a model
    _TRIO_CACHE[f] = out
    return out


def register_of(r, target):
    if target == "R2454":
        return "A" if r.get("reg_R2454_A_exact") in ("1", 1) else "other"
    if r.get("reg_R2453_A_exact") in ("1", 1):
        return "A"
    if r.get("reg_R2453_C_bulge15_exact") in ("1", 1):
        return "C_bulge15"
    if r.get("reg_R2453_C_bulge14_exact") in ("1", 1):
        return "C_bulge14"
    if r.get("reg_R2453_B_exact") in ("1", 1):
        return "B"
    return "other"


def select_base(rows, target):
    """Frozen policy: best-by-rank_by per cell within the canonical run, top 5 cells.

    BASE MAY DRAW ONLY FROM `CANONICAL_SPEC`. It is the frozen automated baseline, and it
    is only a meaningful baseline if it is the policy as it stood — so it must not borrow
    from fleets that postdate it. `exact_balanced_20260723` was created LATER than
    `calibrated_20260424`, and the atom-template arm is a bespoke per-target construction;
    neither is part of the frozen policy and neither may enter BASE. Both are legitimate for
    EXPERT, which is explicitly dynamic.

    This is asserted rather than left to the filter, because a later edit that widened the
    candidate set would otherwise silently contaminate the baseline and quietly destroy the
    BASE-vs-EXPERT comparison that justifies EXPERT in the first place.
    """
    # READ the frozen policy's own output; do NOT reimplement it.
    # fleet_predict.py already applied the policy at run time (--top_n 5 --max_per_ckpt 1
    # --rank_by plddt) and wrote the result to fleet_top_5_by_plddt/manifest.tsv. Re-deriving it
    # here is how BASE drifted: a per-checkpoint rank_by dict mixed pLDDT/pTM/ranking_score into
    # one sort and changed MODEL 1 on BOTH targets (7.47 A / 15.54 A C1'-RMSD from the frozen
    # rank 1). A frozen baseline that we recompute is not frozen.
    man = (PROJ / "pool" / f"{CANONICAL_SPEC}__{target}_regA" / target
           / "fleet_top_5_by_plddt" / "manifest.tsv")
    # Match on the PREDICTION IDENTITY (cell, seed, sample), not the file path: the scored table
    # now carries the SHIPPED variant of each prediction (raw / relax100 / relax500), so its
    # `file` no longer equals the raw .cif the frozen manifest names. The frozen policy chooses
    # WHICH PREDICTIONS are BASE; the relax arbitration chooses which variant of each ships.
    # FILTER BY TARGET FIRST. (cell, seed, sample) is NOT unique across targets -- both targets
    # ran the same cells with the same seeds -- so building this map from the unfiltered table lets
    # R2453 rows overwrite R2454 rows. That shipped an R2453 model as R2454 BASE rank 1, caught only
    # by the CASP format check (a guanine at position 16, where R2454 has adenine).
    by_id = {(r["cell"], str(r["seed"]), str(r["sample"])): r
             for r in rows if r["target"] == target}
    ranked = []
    if man.exists():
        for m in csv.DictReader(open(man), delimiter="\t"):
            key = (m["ckpt_id"], str(m["seed"]), str(m["sample_idx"]))
            r = by_id.get(key)
            if r is None:
                raise SystemExit(f"BASE: frozen manifest row {m['rank']} names {key}, "
                                 f"which is absent from the scored table — pool/scoring out of sync.")
            ranked.append(r)
        if len(ranked) != 5:
            print(f"  [warn] frozen manifest for {target} has {len(ranked)} rows, expected 5")
    else:
        raise SystemExit(f"BASE: frozen manifest missing at {man}. It is written by "
                         f"fleet_predict.py at run time and IS the frozen policy; refusing to "
                         f"re-derive it.")

    # checked against the FROZEN literal, never against CANONICAL_SPEC
    for r in ranked:
        if r.get("target") != target:
            raise SystemExit(f"BASE: pick {r['file']} belongs to {r.get('target')}, not {target}.")
    intruders = sorted({r["spec"] for r in ranked} - {FROZEN_BASE_SPEC})
    if intruders:
        raise SystemExit(
            f"BASE CONTAMINATED for {target}: picks drawn from {intruders}. "
            f"BASE is the frozen policy and may draw ONLY from {FROZEN_BASE_SPEC!r}; "
            f"post-dating fleets {BASE_FORBIDDEN_SPECS} belong to EXPERT only.")
    for r in ranked:
        f = str(r["file"])
        if FROZEN_BASE_SPEC not in f:
            raise SystemExit(
                f"BASE CONTAMINATED for {target}: pick {f} is not under "
                f"pool/{FROZEN_BASE_SPEC}__* despite claiming spec={r['spec']!r}.")
        for bad in BASE_FORBIDDEN_SPECS:
            if bad in f or bad == r["spec"]:
                raise SystemExit(
                    f"BASE CONTAMINATED for {target}: pick {f} comes from {bad!r}, which "
                    f"postdates the frozen policy and is EXPERT-only.")
    if len(ranked) < 5:
        print(f"  [warn] BASE for {target} has only {len(ranked)} picks "
              f"(fewer than 5 cells available in the canonical run)")
    return ranked


def select_expert(rows, target, reserve_bulged=False):
    cand = [r for r in rows if r["target"] == target]
    ok = []
    for r in cand:
        p, why = passes_gate(r)
        r["_gate"] = "pass" if p else why
        if p:
            ok.append(r)
    add_within_spec_percentile(ok)
    free = [r for r in ok if not is_template_fed(r["cell"])]
    fed = [r for r in ok if is_template_fed(r["cell"])]
    free.sort(key=pct_value, reverse=True)
    fed.sort(key=pct_value, reverse=True)

    picks, seen, used_cells = [], set(), collections.Counter()
    used_specs = collections.Counter()
    MAX_PER_SPEC = 3          # no single fleet may own the bundle

    def add(r, why, enforce_cell=True, enforce_spec=True):
        """One slot per CELL, at most MAX_PER_SPEC per fleet.

        Cell cap: 3 near-identical samples from one checkpoint waste the bundle. BASE
        enforces this structurally; EXPERT must too, or the top-3 collapses onto
        whichever cell happens to be confident.
        Spec cap: cross-fleet confidence is not comparable (see add_within_spec_percentile),
        so an over-confident fleet must not be able to take all five slots.
        """
        if r is None or r["file"] in seen:
            return False
        if enforce_cell and used_cells[r["cell"]] >= 1:
            return False
        if enforce_spec and used_specs[r["spec"]] >= MAX_PER_SPEC:
            return False
        r["_why"] = why
        picks.append(r); seen.add(r["file"])
        used_cells[r["cell"]] += 1; used_specs[r["spec"]] += 1
        return True

    # ---- R2453 register hedge.
    # The tract-3 register is a genuinely contested DISCRETE fork (A ~60 / C ~22 / B ~18),
    # not a continuous shape uncertainty, so this is a named-fold-uncertainty-axis hedge,
    # not the retired blanket geometric diversity hedge. Shipping 5 register-A models and
    # being wrong scores ~0 on all five; 3/1/1 guarantees one credible model either way.
    # Slots are RESERVED here (so they cannot be squeezed out) but the picks are appended
    # at the END, because CASP treats model 1 specially and rank 1 must carry the PRIMARY
    # hypothesis, not an 18 % alternative.
    hedges = []
    if reserve_bulged:
        for tag, why in (("B", "hedge: clean register B (tract3 = G14-G15-G16, G13 spare)"),
                         ("C_", "hedge: bulged register C (tract3 recruits G16, one G everted)")):
            alt = [r for r in ok if register_of(r, target).startswith(tag)]
            alt.sort(key=pct_value, reverse=True)
            if not alt:
                continue
            pick = alt[0]
            # ---- narrow, documented motif TIEBREAK, applied ONLY to the bulged hedge slot.
            # That slot exists precisely because a bulged guanine is the structural setting that
            # produces the dissertation's conformation-2 trio (one syn G + multiple C2'-endo +
            # an unconventional central tetrad). Filling it with a model that does NOT exhibit
            # the trio is internally incoherent. So among gate-passing bulged models within a
            # small confidence margin of the leader, prefer one that actually carries the trio.
            # This is a tiebreak, never a reordering: motif-aware selection is ~0 over confidence
            # in general, so it is confined to (a) this one hedge slot, (b) a research-named
            # class-defining feature, (c) a <=2 pLDDT-point margin.
            if tag == "C_":
                lead = float(pick.get("plddt") or 0)
                full = [r for r in alt
                        if trio_flags(r)["trio"] and float(r.get("plddt") or 0) >= lead - 2.0]
                if full and not trio_flags(pick)["trio"]:
                    full.sort(key=lambda r: float(r.get("plddt") or 0), reverse=True)
                    pick = full[0]
                    why += (" [motif tiebreak: carries the conformation-2 trio — one syn core "
                            "guanine AND >=2 C2'-endo core guanines — within 2 pLDDT of the "
                            "confidence leader, which does not]")
            hedges.append((pick, why))
        # the primary slots must exclude the minority registers, or a register-B model
        # could also win a "free-pool confidence" slot and over-weight the hedge
        primary = {"A"} if target == "R2453" else None
        if primary:
            free = [r for r in free if register_of(r, target) in primary]
            fed = [r for r in fed if register_of(r, target) in primary]

    # free-protected split over whatever slots the hedge left, in the validated 3:2 ratio
    remaining = 5 - len(hedges)
    n_free = max(1, round(remaining * 3 / 5)) if remaining else 0
    n_fed = remaining - n_free
    for r in free:
        if len([p for p in picks if p["_why"].startswith("free")]) >= n_free:
            break
        add(r, "free-pool confidence pick (template-free cell)")
    for r in fed:
        if len([p for p in picks if p["_why"].startswith("template-arm")]) >= n_fed:
            break
        add(r, "template-arm obedience pick")
    for r in free + fed:                      # backfill if a class was short
        if len(picks) >= remaining:
            break
        add(r, "backfill by confidence (new cell)")
    for r in free + fed:                      # relax the spec cap before the cell cap
        if len(picks) >= remaining:
            break
        add(r, "backfill by confidence (spec repeat)", enforce_spec=False)
    for r in free + fed:                      # last resort
        if len(picks) >= remaining:
            break
        add(r, "backfill by confidence (cell repeat)", enforce_cell=False, enforce_spec=False)

    picks = picks[:remaining]
    for r, why in hedges:                     # hedges LAST: rank 1 is the primary hypothesis
        if r["file"] not in seen:
            r["_why"] = why
            picks.append(r); seen.add(r["file"])
    return picks[:5], ok, cand


def write_bundle(picks, outdir: Path, label, target, extra=None):
    outdir.mkdir(parents=True, exist_ok=True)
    man = []
    for i, r in enumerate(picks, start=1):
        src = Path(r["file"])
        pdb = src.with_suffix(".pdb")
        dst = outdir / f"rank_{i:02d}.pdb"
        if pdb.exists():
            shutil.copy(pdb, dst)
        else:
            shutil.copy(src, outdir / f"rank_{i:02d}.cif")
        man.append(dict(rank=i, source=str(src), spec=r["spec"], arm=r["arm"], cell=r["cell"],
                        seed=r["seed"], sample=r["sample"],
                        plddt=r.get("plddt"), gpde=r.get("gpde"), ptm=r.get("ptm"),
                        n_tetrads=r.get("n_tetrads"), hoogsteen=r.get("hoogsteen_total"),
                        tetrads=r.get("tetrads"), register=register_of(r, target),
                        areas=r.get("area"), rises=r.get("rise"),
                        n_syn=r.get("n_syn"), syn=r.get("syn_residues"),
                        inverted_ribose=r.get("n_inverted_ribose"),
                        why=r.get("_why", label)))
    with open(outdir / "manifest.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(man[0].keys()), delimiter="\t")
        w.writeheader(); w.writerows(man)
    (outdir / "manifest.json").write_text(json.dumps(man, indent=2, default=str))
    return man


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rows = load(PROJ / a.scored)
    tgt = a.target
    out = PROJ / a.out

    base = select_base(rows, tgt)
    reserve = (tgt == "R2453")
    expert, ok, cand = select_expert(rows, tgt, reserve_bulged=reserve)

    print(f"\n===== {tgt} =====")
    print(f"pool: {len(cand)} predictions, {len(ok)} pass the G4 admissibility gate "
          f"({100*len(ok)/max(len(cand),1):.1f}%)")

    from collections import Counter
    print("  register distribution among gate-passers:",
          dict(Counter(register_of(r, tgt) for r in ok)))

    nb = sum(1 for r in base if passes_gate(r)[0])
    print(f"\nBASE (frozen policy, {CANONICAL_SPEC}/regA): {nb}/5 pass the G4 gate")
    for i, r in enumerate(base, 1):
        p, why = passes_gate(r)
        print(f"  {i}. {r['cell']:<34} plddt={r.get('plddt'):.1f} "
              f"tet={r.get('n_tetrads')} hb={r.get('hoogsteen_total')} "
              f"reg={register_of(r,tgt):<10} gate={'PASS' if p else why}")

    print(f"\nEXPERT (free-protected + gate{'+ bulged hedge' if reserve else ''}):")
    for i, r in enumerate(expert, 1):
        print(f"  {i}. {r['spec'][:12]}/{r['arm'][-4:]}/{r['cell']:<30} "
              f"plddt={r.get('plddt'):.1f} reg={register_of(r,tgt):<10} {r['_why']}")

    write_bundle(base, out / "base", "BASE frozen policy", tgt)
    write_bundle(expert, out / "expert", "EXPERT free-protected", tgt)

    # structural diversity of what we are actually shipping: 5 slots holding the same
    # conformer is 1 prediction, not 5. Loop-only RMSD is the informative number here
    # because the core is invariant across the whole gate-passing pool.
    for label, sel in (("BASE", base), ("EXPERT", expert)):
        d = pairwise_rmsd([Path(r["file"]) for r in sel], tgt)
        if d:
            print(f"  {label} pairwise heavy-atom RMSD (A): core {d['core_min']:.2f}-{d['core_max']:.2f}"
                  f" | loops {d['loop_min']:.2f}-{d['loop_max']:.2f}")
    print(f"\nwrote {out}/base and {out}/expert")


CORE_RES = {"R2454": [1, 2, 3, 8, 9, 10, 13, 14, 15, 20, 21, 22],
            "R2453": [1, 2, 3, 8, 9, 10, 13, 14, 15, 20, 21, 22]}


def pairwise_rmsd(files, target):
    """Min/max pairwise heavy-atom RMSD over the core and over the loops, after
    superposing on the core."""
    try:
        import numpy as np, gemmi
    except ImportError:
        return None
    core = set(CORE_RES[target])
    sets = []
    for f in files:
        p = Path(f).with_suffix(".pdb")
        p = p if p.exists() else Path(f)
        try:
            st = gemmi.read_structure(str(p)); st.setup_entities()
        except Exception:
            return None
        c, l = [], []
        for i, res in enumerate(st[0][0], start=1):
            for at in res:
                if at.element.name == "H":
                    continue
                (c if i in core else l).append([at.pos.x, at.pos.y, at.pos.z])
        sets.append((np.array(c), np.array(l)))
    if len(sets) < 2 or any(s[0].shape != sets[0][0].shape for s in sets):
        return None
    cm, lm = [], []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            A, B = sets[i][0], sets[j][0]
            ac, bc = A.mean(0), B.mean(0)
            U, _, Vt = np.linalg.svd((A - ac).T @ (B - bc))
            d = np.sign(np.linalg.det(U @ Vt))
            R = U @ np.diag([1, 1, d]) @ Vt
            At = (A - ac) @ R
            cm.append(float(np.sqrt(((At - (B - bc)) ** 2).sum(1).mean())))
            if sets[i][1].shape == sets[j][1].shape and len(sets[i][1]):
                Al = (sets[i][1] - ac) @ R
                lm.append(float(np.sqrt(((Al - (sets[j][1] - bc)) ** 2).sum(1).mean())))
    return dict(core_min=min(cm), core_max=max(cm),
                loop_min=min(lm) if lm else 0.0, loop_max=max(lm) if lm else 0.0)


if __name__ == "__main__":
    main()
