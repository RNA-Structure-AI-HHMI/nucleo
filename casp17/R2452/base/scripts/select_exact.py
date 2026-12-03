#!/usr/bin/env python3
"""R2452 bundle selection on EXACT metrics only (no geometric proxies).

Two modes:

  --stage   build the candidate SUPERSET from the pool. A candidate must satisfy every exact
            structural criterion on the RAW coordinates (DSSR cWW for P1/P2/P3/P1.1, DSSR tWW for
            the L3 reverse wobble, DSSR A-minor with the correct P3 partner pair for A44 and A45),
            ranked by the measured catalytic H-bond C42:N3...G1:O5'. Capped per fleet cell so the
            superset spans checkpoint x template-map, not one lucky cell.

  --pick    choose the final 5 from the RELAXED superset, re-measuring every criterion on the
            POST-RELAX coordinates (INV-65 / INV-72: relax changes the very properties selection
            ran on -- here it TIGHTENS the catalytic H-bond, e.g. 3.59 -> 2.78 A, so a raw-only
            selection is blind to it).

Selection rule for --pick, in order:
  1. keep only models that are physically valid (Phenix clashscore < 30, zero inverted ribose
     stereocentres) AND structurally complete by the exact metrics;
  2. one slot per (checkpoint family x template map) cell, taking that cell's smallest catalytic
     H-bond distance -- this preserves the bundle's hedge over the two template hypotheses;
  3. order the template slots by catalytic H-bond distance (the class-defining catalytic contact,
     2.67 / 2.83 A in the two wild-type reference products);
  4. rank_05 = the best template-free model, kept as a tail hedge against the HDV-homology premise
     itself being wrong, and ranked LAST because it does not form the family's defining pseudoknot.

Usage:
  select_exact.py --stage --pool pool.tsv --exact exact_metrics.tsv --out picks/_exact_superset
  select_exact.py --pick  --relaxed picks/_exact_superset_relaxed --stage-src <superset>/source.tsv \
                  --pool pool.tsv --template templates/multi_core.templates.csv --out picks/expert
"""
import argparse
import csv
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "$NUCLEO_REPO/scripts/rna_predict_select")
from exact_metrics import exact  # noqa: E402
import selection as S  # noqa: E402

for _sh in ("distill_c5", "crop768_m4", "shape_m2", "scgrid_complex", "scgrid_rna"):
    S.RANKBY[f"{_sh}_tpl"] = "plddt"
    S.RANKBY[f"{_sh}_notpl"] = "plddt"
    S.RANKBY[f"{_sh}_tpl_ext"] = "plddt"
S.RANKBY["A2_complex_tpl_ext"] = "plddt"
S.RANKBY["A4_rnaonly_tpl_ext"] = "ptm"


def I(x, d=0):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return d


def F(x, d=99.0):
    try:
        return float(x)
    except (TypeError, ValueError):
        return d


def family(member):
    if member.startswith("A4"):
        return "A4"
    if member.startswith("A2"):
        return "A2"
    if member.startswith("A1") or member.startswith("A3"):
        return "Afree"
    return member.split("_")[0]


def do_stage(a):
    po = {r["pred_id"]: r for r in csv.DictReader(open(a.pool), delimiter="\t")}
    ex = {r["pred_id"]: r for r in csv.DictReader(open(a.exact), delimiter="\t")}
    bad = [k for k, r in ex.items() if r.get("error")]
    if bad:
        sys.exit(f"{len(bad)} rows have detector errors; fix before selecting (e.g. {bad[0]})")

    cands = []
    for k, p in po.items():
        e = ex.get(k)
        if not e or not int(p["uses_template"]):
            continue
        if I(e["fold_complete"]) != 1:
            continue
        cands.append((F(e["cat_n3_o5p"]), k, p, e))
    cands.sort(key=lambda x: x[0])
    print(f"{len(cands)} template-arm predictions are structurally COMPLETE by the exact metrics "
          f"(P1 6/6 + P2 6/6 + P3 3/3 + P1.1 2/2 cWW, L3 tWW, A-minor 2/2 with correct partners)")

    per, kept = {}, []
    for c, k, p, e in cands:
        cell = (family(p["member"]), p["tplmap"])
        if per.get(cell, 0) >= a.per_cell:
            continue
        per[cell] = per.get(cell, 0) + 1
        kept.append((c, k, p, e))
        if len(kept) >= a.max_stage:
            break
    # Free-arm hedge candidates. Ranking these by confidence alone collapsed all three onto ONE
    # checkpoint, so the final pick came down to a 0.5-pLDDT coin flip. Stage the best few per
    # checkpoint by active-site geometry instead, and let --pick choose within the
    # confidence-equivalent band. They cannot satisfy the fold criteria by construction.
    by_cell = {}
    for k in po:
        if int(po[k]["uses_template"]) or not ex.get(k) or ex[k].get("error"):
            continue
        by_cell.setdefault(po[k]["member"], []).append((F(ex[k]["cat_n3_o5p"]),
                                                        -F(po[k]["plddt"], -1), k))
    free = []
    for m, v in by_cell.items():
        v.sort()
        free += [(c, k, po[k], ex[k]) for c, _, k in v[:a.free_per_cell]]
    free.sort(key=lambda x: x[0])
    kept_free = free[:a.n_free]

    shutil.rmtree(a.out, ignore_errors=True)
    os.makedirs(a.out)
    rows = []
    for i, (c, k, p, e) in enumerate(kept + kept_free, 1):
        shutil.copy(p["pdb_path"], os.path.join(a.out, f"rank_{i:02d}.pdb"))
        rows.append(dict(stage_rank=f"rank_{i:02d}", pred_id=k, member=p["member"], msa=p["msa"],
                         tplmap=p["tplmap"], fleet=p["fleet"], plddt=p["plddt"],
                         arm=("template" if int(p["uses_template"]) else "free"),
                         raw_cat_n3_o5p=e["cat_n3_o5p"], raw_fold_complete=e["fold_complete"],
                         pdb_path=p["pdb_path"]))
    with open(os.path.join(a.out, "source.tsv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"staged {len(rows)} candidates ({len(kept)} template + {len(kept_free)} free) -> {a.out}")
    for r in rows:
        print(f"   {r['stage_rank']}  {r['arm']:8s} {r['member']:22s} msa={r['msa']:3s} "
              f"map={r['tplmap']:4s} raw_catHB={r['raw_cat_n3_o5p']:>5s} plddt={float(r['plddt']):5.1f}")


def do_pick(a):
    src = {r["stage_rank"]: r for r in csv.DictReader(open(a.stage_src), delimiter="\t")}
    pv = {}
    pvp = os.path.join(a.relaxed, "physical_validity.tsv")
    if os.path.exists(pvp):
        pv = {r["model"]: r for r in csv.DictReader(open(pvp), delimiter="\t")}

    rows = []
    for k in sorted(src):
        f = os.path.join(a.relaxed, f"{k}.pdb")
        if not os.path.exists(f):
            print(f"  !! {k}: no relaxed model, dropped")
            continue
        m = exact(f, "r2452")           # RE-MEASURED on the post-relax coordinates
        q = pv.get(f"{k}.pdb", {})
        rows.append(dict(key=k, file=f, src=src[k], m=m,
                         clash=F(q.get("phenix_clashscore"), -1.0),
                         inverted=I(q.get("inverted_stereocentres"), 0),
                         variant=q.get("variant", "?")))
    print(f"re-measured {len(rows)} relaxed candidates on the SHIPPED coordinates\n")

    tpl_pdb = S.slot1_template_pdb(a.template) if a.template else None
    for r in rows:
        r["obed"] = S.obedience_tm(r["file"], tpl_pdb) if tpl_pdb else None

    def ok_phys(r):
        return r["inverted"] == 0 and (r["clash"] < 30 or r["clash"] < 0)

    tpl = [r for r in rows if r["src"]["arm"] == "template"
           and ok_phys(r) and r["m"]["fold_complete"] == 1 and r["m"]["cat_hbond"] == 1]
    print(f"{len(tpl)} template candidates pass physical validity AND every exact structural "
          f"criterion AND the catalytic H-bond, post-relax")

    # Within a cell, prefer a CLEAN relax over a marginally better catalytic distance. A candidate
    # whose relax failed back to raw coordinates (clashscore ~21) should not represent its cell when
    # a clash-free alternative is 0.07 A behind on the catalytic bond.
    CLEAN = 5.0
    best = {}
    for r in sorted(tpl, key=lambda r: (r["clash"] > CLEAN, r["m"]["cat_n3_o5p"])):
        cell = (family(r["src"]["member"]), r["src"]["tplmap"])
        if cell not in best:
            best[cell] = r
    dropped = [r for r in tpl if r["clash"] > CLEAN]
    if dropped:
        print("  (%d candidate(s) de-prioritised for clashscore > %.0f: %s)"
              % (len(dropped), CLEAN,
                 ", ".join("%s=%.1f" % (r["key"], r["clash"]) for r in dropped)))
    picks = sorted(best.values(), key=lambda r: r["m"]["cat_n3_o5p"])[:4]

    # ---- the free (template-free) hedge -------------------------------------------------
    # Ranking this slot by pLDDT ALONE was a mistake. The three staged candidates all came from
    # one checkpoint and the winner was decided by a 0.5-pLDDT margin (noise), which shipped a model
    # with the catalytic cytosine 17.05 A from the 5'-OH when a confidence-equivalent alternative sat
    # at 4.89 A with both A-minors formed.
    #
    # The slot exists to hedge the HDV-*homology* premise, and that is preserved by using no template
    # at all. It is NOT hedging the premise that the molecule is a self-cleaving ribozyme — that is
    # established by the exact sequence match to a published drz. So: take the confidence-equivalent
    # band (pLDDT within FREE_BAND of the best free candidate, which is noise on this pool) and break
    # the tie on the active site. No template is used either way.
    FREE_BAND = 3.0
    free = [r for r in rows if r["src"]["arm"] == "free" and ok_phys(r)]
    if free:
        top = max(F(r["src"]["plddt"], -1) for r in free)
        band = [r for r in free if F(r["src"]["plddt"], -1) >= top - FREE_BAND]
        band.sort(key=lambda r: (r["m"]["cat_n3_o5p"], -F(r["src"]["plddt"], -1)))
        chosen_free = band[0]
        if len(band) > 1:
            print("  free hedge: %d candidates within %.1f pLDDT of the best (%.1f); "
                  "tie broken on the active site -> %s at %.2f A (vs %.2f A for the "
                  "highest-pLDDT one)"
                  % (len(band), FREE_BAND, top, chosen_free["src"]["member"],
                     chosen_free["m"]["cat_n3_o5p"],
                     max(band, key=lambda r: F(r["src"]["plddt"], -1))["m"]["cat_n3_o5p"]))
        picks.append(chosen_free)

    os.makedirs(a.out, exist_ok=True)
    for f in os.listdir(a.out):
        if f.startswith("rank_") and f.endswith(".pdb"):
            os.remove(os.path.join(a.out, f))
    man = []
    print(f"\nFINAL BUNDLE -> {a.out}")
    print("%-4s %-8s %-22s %4s %5s %8s %6s %6s %6s %6s %7s %6s" % (
        "rk", "arm", "checkpoint", "msa", "map", "catHB", "P1.1", "tWW", "Amin", "plddt", "obed", "clash"))
    for i, r in enumerate(picks, 1):
        shutil.copy(r["file"], os.path.join(a.out, f"rank_{i:02d}.pdb"))
        m, s = r["m"], r["src"]
        man.append(dict(rank=i, arm=s["arm"], member=s["member"], msa=s["msa"], tplmap=s["tplmap"],
                        fleet=s["fleet"], plddt=s["plddt"],
                        cat_n3_o5p=m["cat_n3_o5p"], cat_hbond=m["cat_hbond"], cat_paired=m["cat_paired"],
                        p1_cww=f"{m['p1_cww']}/{m['p1_of']}", p2_cww=f"{m['p2_cww']}/{m['p2_of']}",
                        p3_cww=f"{m['p3_cww']}/{m['p3_of']}", p11_cww=f"{m['p11_cww']}/{m['p11_of']}",
                        tww_ok=m["tww_ok"], tww_cls=m["tww_cls"], aminor_ok=m["aminor_ok"],
                        aminor_detail=m["aminor_detail"], rg_ratio=m["rg_ratio"], n_helix=m["n_helix"],
                        fold_complete=m["fold_complete"],
                        obedience_tm=None if r["obed"] is None else round(r["obed"], 3),
                        phenix_clashscore=r["clash"], inverted_stereocentres=r["inverted"],
                        relax_variant=r["variant"], pred_id=s["pred_id"], src_pdb=r["file"]))
        print("%-4d %-8s %-22s %4s %5s %8.2f %6s %6d %6d %6.1f %7s %6.2f" % (
            i, s["arm"], s["member"], s["msa"], s["tplmap"], m["cat_n3_o5p"],
            f"{m['p11_cww']}/{m['p11_of']}", m["tww_ok"], m["aminor_ok"], float(s["plddt"]),
            "-" if r["obed"] is None else f"{r['obed']:.3f}", r["clash"]))
    with open(os.path.join(a.out, "manifest.tsv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(man[0]), delimiter="\t")
        w.writeheader()
        w.writerows(man)
    print(f"\nreference: catalytic H-bond 2.67 A (1DRZ) / 2.83 A (1CX0); P1.1 2/2; A-minor 2/2")


def do_base(a):
    """The FROZEN BASE policy — one slot per fleet checkpoint by that checkpoint's own RANKBY,
    then the global top-5 by pLDDT (max_per_ckpt=1, top_n=5, rank_by=plddt), reproducing
    runner/rank_predictions.py::fleet_rank_and_symlink.

    ELIGIBILITY: only the `calibrated_20260424_re0512` fleet, and only its canonical run.
    `exact_balanced_20260723` POSTDATES the policy freeze, so including it would make BASE not a
    frozen baseline at all (it previously contributed 3 of the 5 BASE slots). The `ext` arm, a
    second template map built in the agent session, is also excluded: it is the SAME five
    checkpoints re-run on that second template hypothesis, so counting `A4_rnaonly_tpl_ext` as a
    distinct "member" would double-count a checkpoint and let a target-specific input into the
    baseline. The re0512 fleet has
    exactly 5 checkpoints, so BASE ends up as one model from each.
    """
    po = [r for r in csv.DictReader(open(a.pool), delimiter="\t")
          if r["fleet"] == "re0512" and r["arm_tag"] == "core"]
    pre = {}
    for r in po:
        m = r["member"]
        v = F(S._conf(r["pdb_path"], S.RANKBY.get(m, "plddt"), r), -1.0)
        if m not in pre or v > pre[m][0]:
            pre[m] = (v, r)
    picks = sorted((r for _, r in pre.values()), key=lambda r: -F(r["plddt"], -1))[:5]
    shutil.rmtree(a.out, ignore_errors=True)
    os.makedirs(a.out)
    ex = {r["pred_id"]: r for r in csv.DictReader(open(a.exact), delimiter="\t")} if a.exact else {}
    man = []
    print(f"FROZEN BASE over the re0512 fleet ({len(po)} preds, {len(pre)} checkpoints) -> {a.out}")
    for i, r in enumerate(picks, 1):
        shutil.copy(r["pdb_path"], os.path.join(a.out, f"rank_{i:02d}.pdb"))
        e = ex.get(r["pred_id"], {})
        man.append(dict(rank=i, member=r["member"], msa=r["msa"], tplmap=r["tplmap"],
                        fleet=r["fleet"], plddt=r["plddt"], ptm=r.get("ptm"),
                        ranking_score=r.get("ranking_score"), pred_id=r["pred_id"],
                        raw_p11_cww=e.get("p11_cww"), raw_tww_ok=e.get("tww_ok"),
                        raw_aminor_ok=e.get("aminor_ok"), raw_cat_n3_o5p=e.get("cat_n3_o5p"),
                        src_pdb=r["pdb_path"]))
        print(f"  rank_{i:02d}  {r['member']:28s} msa={r['msa']:3s} map={r['tplmap']:4s} "
              f"plddt={F(r['plddt']):5.1f}  (raw: P1.1={e.get('p11_cww','?')}/2 "
              f"tWW={e.get('tww_ok','?')} Amin={e.get('aminor_ok','?')}/2 "
              f"catHB={e.get('cat_n3_o5p','?')})")
    with open(os.path.join(a.out, "manifest.tsv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(man[0]), delimiter="\t")
        w.writeheader()
        w.writerows(man)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", action="store_true")
    ap.add_argument("--pick", action="store_true")
    ap.add_argument("--base", action="store_true")
    ap.add_argument("--pool")
    ap.add_argument("--exact")
    ap.add_argument("--relaxed")
    ap.add_argument("--stage-src")
    ap.add_argument("--template")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-cell", type=int, default=3)
    ap.add_argument("--max-stage", type=int, default=24)
    ap.add_argument("--n-free", type=int, default=10)
    ap.add_argument("--free-per-cell", type=int, default=2)
    a = ap.parse_args()
    if a.stage:
        do_stage(a)
    elif a.pick:
        do_pick(a)
    elif a.base:
        do_base(a)
    else:
        ap.error("choose --stage, --pick or --base")


if __name__ == "__main__":
    main()
