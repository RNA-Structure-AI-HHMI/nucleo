#!/usr/bin/env python3
"""BASE arm (DASLAB_HHMI_BASE) ensemble selection — the FROZEN policy, generalized to the
10-100-model RNA ensemble gateway.

The frozen single-structure BASE policy is `fleet_predict --top_n 5 --rank_by plddt
--max_per_ckpt 1`, and runner/rank_predictions.py implements it in TWO stages (lines 263-332):

  Stage 1, per checkpoint: sort that checkpoint's predictions by ITS OWN ranker from the fleet spec
           (`rank_by:` on the checkpoint entry) and keep the top `max_per_ckpt`.
  Stage 2, across checkpoints: re-sort the survivors by the GLOBAL ranker (the --rank_by flag) "so
           cross-ckpt sort uses commensurate values", then walk accepting up to `top_n` under the
           per-checkpoint cap.

Both stages generalize to the ensemble gateway with only `top_n` changed:

  * per-checkpoint cap = N // n_ckpts   (the equal allocation that top_n = n_ckpts, cap = 1 gives)
  * Stage-1 ranker      = the frozen spec's per-checkpoint `rank_by` — for
    `calibrated_20260424_re0512` that is plddt for A1/A2, **ptm for A3 and A4_rnaonly_tpl**, rscore
    for A3_wildcard. Using the global pLDDT here instead would NOT be the frozen policy: it changes
    5 of the 25 picks this target's rnaonly checkpoint contributes.
  * Stage-2 order       = the global ranker (pLDDT), which also fixes the model numbering
  * confidence          = pLDDT / 100 — the model's own predicted confidence, on the same channel as
                          the Stage-2 global ranker, with no target-specific reweighting

Nothing target-specific enters: no scaffold-obedience gate, no guest-conformation clustering, no
population model, no confidence ceiling. That reasoning belongs to the AI_HHMI_SRV arm.

Two properties of this pool that the policy has to survive, both measured, neither an input to it:
  * The model's four calibrated confidence channels DISAGREE IN SIGN about which checkpoint is
    better, so no cross-checkpoint comparison can decide inclusion:
        plddt          A2 [82.321,82.881] vs A4 [71.513,73.443]  disjoint -> favours A2
        ptm            A2 [ 0.7768,0.7826] vs A4 [ 0.8021,0.8092] disjoint -> favours A4
        ranking_score  A2 [ 0.1554,0.1565] vs A4 [ 0.1604,0.1618] disjoint -> favours A4
        gpde (lower=better) A2 [0.4443,0.4546] vs A4 [0.4277,0.4536] overlapping -> favours A4
    Three of the four favour A4; only pLDDT — the channel BASE ranks on — favours A2, and it does so
    by a 9-point margin. That is what the per-checkpoint cap exists to neutralise: it keeps a
    sign-ambiguous cross-checkpoint comparison out of the INCLUSION decision. It cannot keep it out
    of the shipped confidence VALUES, which come from the Stage-2 global ranker, so the record
    discloses that the 0.83-vs-0.72 split reflects the minority channel rather than correcting it
    (a correction would not be the frozen policy).
    NB scaffold obedience (scaf_rmsd, median 1.81 A for A2 vs 1.78 A for A4) is NOT good evidence
    here and is not used as such: it is C1'-only agreement with the SAME template fed to both cells,
    scoring the 345 templated scaffold positions and none of the 105 untemplated guest residues where
    the ensemble degree of freedom actually lives, so its near-equality is close to tautological.
  * Within a checkpoint pLDDT is nearly flat (A2 sd 0.12 over a 0.56-point range) and uncorrelated
    with scaffold obedience, so N, not the ranker, decides what the bundle actually covers.

This arm is NOT an independent read of the target: it draws on the same 120-prediction pool as the
already-accepted AI_HHMI_SRV arm, so most of its picks are that arm's predictions re-selected under a
different policy. The overlap is measured and reported, not designed around.

Reads  pool/pool_ensemble.tsv   (from ensemble_ingest.py)
Writes <out-dir>/selected.tsv + <out-dir>/SELECTION_REPORT.md

Usage: select_base_ensemble.py [--n-models 50] [--rank-by plddt] [--fleet-spec <frozen spec.yaml>]
"""
import os, csv, argparse
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(PROJ))

# higher-is-better for every ranker except gpde (runner/rank_predictions.py::_RANK_DIRECTION)
DESCENDING = {"plddt": True, "ptm": True, "ranking_score": True, "gpde": False}
RSCORE_ALIASES = {"rscore": "ranking_score"}


def per_ckpt_rankers(spec_path, cells):
    """{cell: ranker} from the frozen fleet spec, matched on the checkpoint id.

    The per-cell specs this campaign split the fleet into (fleet_specs_a2445/*.yaml, written by
    split_fleet_spec.py) DROP the `rank_by:` field, so the frozen ranker has to come from the parent
    spec. Cell ids are the parent ckpt id plus an _msaon/_msaoff suffix.
    """
    out = {}
    if not os.path.exists(spec_path):
        return out
    cur = None
    for ln in open(spec_path):
        s = ln.strip()
        if s.startswith("- id:"):
            cur = s.split(":", 1)[1].strip()
        elif s.startswith("rank_by:") and cur:
            rb = s.split(":", 1)[1].strip()
            rb = RSCORE_ALIASES.get(rb, rb)
            for c in cells:
                if c == cur or c.startswith(cur + "_msa"):
                    out[c] = rb
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-models", type=int, default=50)
    ap.add_argument("--rank-by", default="plddt", choices=sorted(DESCENDING),
                    help="the GLOBAL (Stage-2) ranker; BASE convention is plddt")
    ap.add_argument("--fleet-spec", default=os.path.join(
        REPO, "fleet_specs", "calibrated_20260424_re0512.yaml"),
        help="frozen parent spec supplying the Stage-1 per-checkpoint rankers")
    ap.add_argument("--pool", default=os.path.join(PROJ, "pool", "pool_ensemble.tsv"))
    ap.add_argument("--out-dir", default=os.path.join(PROJ, "ensemble_base"))
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.pool), delimiter="\t"))
    cells = sorted({r["cell"] for r in rows})
    local = per_ckpt_rankers(args.fleet_spec, cells)
    missing = [c for c in cells if c not in local]
    if missing:
        raise SystemExit(f"no frozen rank_by for {missing} in {args.fleet_spec} — refusing to guess")
    cap = args.n_models // len(cells)
    print(f"pool {len(rows)} predictions from {len(cells)} checkpoints; N={args.n_models}, cap={cap}")
    print("  Stage-1 per-ckpt rankers (from the frozen spec): "
          + ", ".join(f"{c}={local[c]}" for c in cells))
    print(f"  Stage-2 global ranker: {args.rank_by}")

    # Stage 1: per checkpoint, top `cap` by that checkpoint's own ranker.
    survivors = []
    for c in cells:
        sub = [r for r in rows if r["cell"] == c]
        rb = local[c]
        sub.sort(key=lambda r: (-float(r[rb]) if DESCENDING[rb] else float(r[rb]), int(r["idx"])))
        if len(sub) < cap:
            print(f"  [warn] {c} has {len(sub)} predictions < cap {cap} — contributing all of them")
        for k, r in enumerate(sub[:cap], 1):
            r["_ckpt_rank"] = k
            r["_local_rb"] = rb
            survivors.append(r)

    # Stage 2: order the union by the global ranker (also the model numbering).
    grb, gdesc = args.rank_by, DESCENDING[args.rank_by]
    survivors.sort(key=lambda r: (-float(r[grb]) if gdesc else float(r[grb]), int(r["idx"])))
    taken = survivors[:args.n_models]
    per_cell = Counter(r["cell"] for r in taken)
    if len(taken) < args.n_models:
        # match fleet_predict, which logs and proceeds with a smaller bundle rather than failing
        print(f"  [warn] per-ckpt cap {cap} limits the bundle to {len(taken)} < N={args.n_models}")
    if len(taken) < 10:
        raise SystemExit(f"{len(taken)} models is below the ensemble gateway minimum of 10")
    print("  selected per checkpoint: " + ", ".join(f"{c}={per_cell[c]}" for c in cells))

    os.makedirs(args.out_dir, exist_ok=True)
    cols = ["rank", "idx", "ckpt_rank", "local_rank_by", "plddt", "ptm", "confidence", "cell", "path"]
    with open(os.path.join(args.out_dir, "selected.tsv"), "w") as f:
        f.write("\t".join(cols) + "\n")
        for i, r in enumerate(taken, 1):
            f.write("\t".join([str(i), r["idx"], str(r["_ckpt_rank"]), r["_local_rb"],
                               f"{float(r['plddt']):.2f}", f"{float(r['ptm']):.4f}",
                               f"{float(r['plddt'])/100:.2f}", r["cell"], r["path"]]) + "\n")
    print(f"  -> {os.path.join(args.out_dir, 'selected.tsv')}")

    confs = sorted({round(float(r["plddt"]) / 100, 2) for r in taken}, reverse=True)
    lines = [
        "# A2445 BASE ensemble selection (frozen policy)", "",
        f"- Pool: {len(rows)} predictions, {len(cells)} checkpoints ({', '.join(cells)}).",
        f"- Policy: the frozen two-stage fleet pooling with top_n={args.n_models} instead of 5 — "
        f"Stage 1 per checkpoint by its own spec ranker ("
        + ", ".join(f"`{c}`={local[c]}" for c in cells) + f") truncated at cap {cap}; "
        f"Stage 2 union ordered by the global ranker `{grb}`. confidence = pLDDT/100.",
        "- No validity gate, no clustering, no population model, no confidence ceiling.",
        f"- Selected per checkpoint: " + ", ".join(f"`{c}` = {per_cell[c]}" for c in cells) + ".",
        f"- pLDDT of the selected: {max(float(r['plddt']) for r in taken):.2f} (max) .. "
        f"{min(float(r['plddt']) for r in taken):.2f} (min).",
        f"- Distinct confidence values at 2 dp: {confs} — a pLDDT-only policy has this much "
        "resolution and no more; within-checkpoint pLDDT spread is noise.",
        "- This arm shares its pool with the accepted AI_HHMI_SRV arm, so it is not an independent "
        "read of the target; the overlap is reported in RESULT.md.", "",
        "| rank | pool idx | ckpt rank | checkpoint | Stage-1 ranker | pLDDT | pTM | confidence |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(taken, 1):
        if i <= 3 or i in (cap, cap + 1) or i > len(taken) - 2:
            lines.append(f"| {i} | {r['idx']} | {r['_ckpt_rank']} | {r['cell']} | {r['_local_rb']} | "
                         f"{float(r['plddt']):.2f} | {float(r['ptm']):.4f} | "
                         f"{float(r['plddt'])/100:.2f} |")
        elif i == 4:
            lines.append("| … | | | | | | | |")
    open(os.path.join(args.out_dir, "SELECTION_REPORT.md"), "w").write("\n".join(lines) + "\n")
    print(f"  -> {os.path.join(args.out_dir, 'SELECTION_REPORT.md')}")


if __name__ == "__main__":
    main()
