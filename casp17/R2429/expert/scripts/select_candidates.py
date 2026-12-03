#!/usr/bin/env python3
"""Select the 8-candidate AI_HHMI set for R2429 under the frozen CRITERIA contract.

Deliberately NOT select_base.py: that is the frozen BASE policy, it consumes
research/eligible_cells.json (a new pool dir has no key and is SILENTLY dropped at
select_base.py:90-93), and its --max-per-ckpt cap is shared across arms and ranks purely
by pLDDT -- which is blind to the G-site (the docked pool members ranked 23-43 of 45).

Slot design follows feedback criterion E10 (templates for models 1-3, none for two) plus the
two hedges the user accepted, and the measured read-out:
  * P1 template rows change nothing about P1 (forms 85-89/90 in every arm, t3 included);
  * the G-site is unlocked ONLY by t1 (linker 230-236 blanked): 15/90 vs 0/90 elsewhere;
  * CRIT-C (the P1 loop) is unreachable at any register (0/360) -> no slot chases it.

Diversity is greedy max-min on ROI(189-226) C1' RMSD in the 9KGG core frame -- the exact
between-model quantity the expert praised, not a centroid proxy.
"""
import argparse
import csv
import json
from pathlib import Path

import gemmi
import numpy as np

HERE = Path(__file__).resolve().parent.parent
CAMPAIGN = Path("$NUCLEO_REPO/projects/CAMPAIGN")
CORE_BLOCKS = [(22, 188, 101), (230, 322, 3)]
ROI = list(range(189, 227))


def core_pairs():
    return [(c_lo + i, k_lo + i) for c_lo, c_hi, k_lo in CORE_BLOCKS for i in range(c_hi - c_lo + 1)]


def c1p(path):
    st = gemmi.read_structure(str(path))
    st.remove_alternative_conformations(); st.remove_hydrogens()
    ch = max(st[0], key=lambda c: sum(1 for r in c if r.name.strip() in "ACGU"))
    out = {}
    for r in ch:
        if r.name.strip() not in "ACGU":
            continue
        a = r.find_atom("C1'", "*")
        if a:
            out[r.seqid.num] = np.array([a.pos.x, a.pos.y, a.pos.z])
    return out


def kabsch(P, Q):
    pc, qc = P.mean(0), Q.mean(0)
    U, S, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, qc - R @ pc


def roi_frame(path, ref, cp):
    m = c1p(path)
    have = [(c, k) for c, k in cp if c in m and k in ref]
    P = np.array([m[c] for c, k in have]); Q = np.array([ref[k] for c, k in have])
    R, t = kabsch(P, Q)
    return np.array([R @ m[c] + t for c in ROI if c in m])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="work/select/picks.json")
    a = ap.parse_args()

    ref = c1p(CAMPAIGN / "templates" / "cif" / "9KGG.cif")
    cp = core_pairs()

    rows = []
    for tag in ["t0", "t1", "t2", "t3"]:
        p = HERE / "research" / f"scores_{tag}.tsv"
        for r in csv.DictReader(p.open(), delimiter="\t"):
            r["arm"] = tag
            rows.append(r)
    fl = lambda r, k: float(r[k]) if r.get(k) not in ("", None) else np.nan
    for r in rows:
        r["_core"] = fl(r, "core_rmsd"); r["_orph"] = fl(r, "roi_orphan")
        r["_gs"] = r.get("gsite_exact") == "1"; r["_p1"] = r.get("p1_core_cww") == "3"
        r["_arm9"] = r.get("arm9") == "9"

    # hard gates applied to every candidate: P1 formed (CRIT-A), designed arm (CRIT-G), core (CRIT-H)
    pool = [r for r in rows if r["_p1"] and r["_arm9"] and r["_core"] <= 3.5]
    print(f"pool after CRIT-A/G/H gates: {len(pool)} of {len(rows)}")

    picks, why = [], []
    FRAMES = {}

    def frame(r):
        if r["file"] not in FRAMES:
            FRAMES[r["file"]] = roi_frame(r["file"], ref, cp)
        return FRAMES[r["file"]]

    def sep(r):
        """min ROI(189-226) RMSD, core frame, to everything already picked."""
        if not picks:
            return np.inf
        f = frame(r)
        return min(float(np.sqrt(np.mean(np.sum((f - frame(p)) ** 2, axis=1)))) for p in picks)

    # 🚨 No-duplicate rule. t2 and t3 at the SAME seed/sample come out 1.1 A apart in the ROI
    # (measured) -- the P1 template rows are immaterial, so two arms can hand back the same
    # structure and silently burn a slot. Best-of-5 gives a duplicate zero value.
    MIN_SEP = 8.0

    def take(cands, reason, key, min_sep=MIN_SEP):
        cands = [c for c in cands if c["file"] not in {p["file"] for p in picks}]
        if min_sep:
            kept = [c for c in cands if sep(c) >= min_sep]
            if kept:
                cands = kept
            elif cands:
                print(f"  (relaxing the {min_sep} A separation for: {reason})")
        if not cands:
            print(f"  !! nothing available for: {reason}")
            return None
        c = min(cands, key=key)
        s = sep(c)                       # measure BEFORE appending, else it is 0 to itself
        picks.append(c); why.append(reason)
        print(f"  slot {len(picks)}: {reason}\n           {c['arm']} core={c['_core']:.2f} "
              f"gsite={'Y' if c['_gs'] else 'n'} orphan={int(c['_orph'])} "
              f"ROIsep={s:.1f} {Path(c['file']).name}")
        return c

    # --- CRIT-D, the accepted hedge: 2 slots, from t1 only (the only arm that docks it),
    #     and ONLY from the members verified to survive relaxation.
    surv = json.loads((HERE / "work" / "gsite_relax" / "survivors.json").read_text())
    surv_files = set(surv["survivors"])
    gs = [r for r in pool if r["_gs"] and r["file"] in surv_files]
    print(f"\nCRIT-D relax-verified G-site candidates: {len(gs)}")
    take(gs, "omega-G G-site docked, relax-verified (CRIT-D)", lambda c: c["_core"])
    take(gs, "omega-G G-site docked, 2nd (CRIT-D)", lambda c: c["_core"])

    # --- CRIT-J, the accepted hedge: the engaged-ROI branch we have zero coverage of
    ej = [r for r in pool if r["_orph"] <= 22 and r["_core"] <= 3.0]
    print(f"\nCRIT-J engaged-ROI candidates (orphan<=22, core<=3.0): {len(ej)}")
    take(ej, "ROI engaged against the intron (CRIT-J)", lambda c: (c["_orph"], c["_core"]))

    # --- best core from a P1-templated arm (t1/t2): feedback criterion, models 1-3 use the P1 template
    for i in (1, 2):
        take([r for r in pool if r["arm"] in ("t1", "t2")],
             f"best core, P1-templated arm ({i} of 2)", lambda c: c["_core"])

    # --- feedback criterion, two models without the P1 template -> t0 (as submitted) and t3 (removal only)
    take([r for r in pool if r["arm"] == "t0"], "no P1 template, shipped register (t0)", lambda c: c["_core"])
    take([r for r in pool if r["arm"] == "t3"], "no P1 template, row-230 removed (t3)", lambda c: c["_core"])

    # --- final slot: maximise ROI diversity against everything already chosen
    best, bestd = None, -1
    for r in pool:
        if r["file"] in {p["file"] for p in picks} or r["_core"] > 3.0:
            continue
        d = sep(r)
        if d > bestd:
            best, bestd = r, d
    if best is not None:
        picks.append(best); why.append(f"maximum ROI diversity (min pairwise {bestd:.1f} A)")
        print(f"  slot {len(picks)}: {why[-1]}\n           {best['arm']} core={best['_core']:.2f} "
              f"orphan={int(best['_orph'])} {Path(best['file']).name}")

    # --- report the ROI diversity matrix actually achieved (CRIT-E)
    fs = [frame(p) for p in picks]
    n = len(fs)
    M = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            M[i, j] = M[j, i] = float(np.sqrt(np.mean(np.sum((fs[i] - fs[j]) ** 2, axis=1))))
    off = M[np.triu_indices(n, 1)]
    print(f"\nCRIT-E ROI(189-226) pairwise RMSD across the {n} candidates: "
          f"min {off.min():.1f}  median {np.median(off):.1f}  max {off.max():.1f} A")

    out = HERE / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    rec = [{"slot": i + 1, "reason": why[i], "arm": p["arm"], "file": p["file"],
            "core_rmsd": p["_core"], "gsite_exact": p["_gs"], "roi_orphan": int(p["_orph"]),
            "p1_core_cww": p["p1_core_cww"], "p1_4th_bp": p["p1_4th_bp"],
            "bp_230_237": p["bp_230_237"], "tert_n": p["tert_n"], "arm9": p["arm9"],
            "clamp19": p["clamp19"], "gsite_worst": p["gsite_worst"],
            "d_229_K3": p["d_229_K3"], "p1loop_rms": p["p1loop_rms"]}
           for i, p in enumerate(picks)]
    out.write_text(json.dumps({"picks": rec,
                               "roi_pairwise_min": float(off.min()),
                               "roi_pairwise_median": float(np.median(off))}, indent=2))
    print(f"\nwrote {out}  ({len(rec)} candidates)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
