#!/usr/bin/env python3
"""Per-model arbitration between the two OpenMM settings (and raw) for the BASE ensemble.

The frozen per-rank rule is "ship whichever of raw / openmm has the lower Phenix clashscore". An
ENSEMBLE target adds a second axis: the deliverable IS the conformation, so a relax that buys a lower
clashscore by rotating the SAMURI guest has damaged the thing being assessed. And a relax can silently
NO-OP (the worker fails, relax_ensemble falls back to copying the raw input), which a clashscore table
cannot see — on the accepted arm exactly one model did that, and it was the one dropped from the bundle.

Decision order, per model:
  1. DISQUALIFY a candidate with any OST stereochemistry violation (bad bonds / angles / clashes).
  2. DISQUALIFY a relaxed candidate whose C1' did not move (c1_rmsd < 0.005 A) - it was never relaxed.
  3. Among survivors, take the lowest Phenix clashscore.
  4. Ties (within --tie 0.05) go to the smaller guest_shift, i.e. the less conformational drift.
  5. If nothing survives, fall back to the lowest clashscore overall and FLAG the model.

Writes <out-dir>/model_NN.pdb (copies of the winners) + arbitration.tsv.

Usage: arbitrate_base_relax.py [--a ensemble_base] [--b ensemble_base_i100] [--out-dir ensemble_base/shipped]
"""
import os, csv, shutil, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)


def load(path, key="model", cols=None):
    if not os.path.exists(path):
        return {}
    out = {}
    for r in csv.DictReader(open(path), delimiter="\t"):
        out[r[key].replace(".pdb", "")] = r
    return out


def fnum(v, default=float("inf")):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default=os.path.join(PROJ, "ensemble_base"), help="variant A dir (iter=2000)")
    ap.add_argument("--b", default=os.path.join(PROJ, "ensemble_base_i100"), help="variant B dir (iter=100)")
    ap.add_argument("--a-label", default="openmm_i2000")
    ap.add_argument("--b-label", default="openmm_i100")
    ap.add_argument("--extra", action="append", default=[], metavar="LABEL:DIR",
                    help="additional candidate variant, repeatable (e.g. a restrained-relax rescue "
                         "dir that only holds the few models the unrestrained runs could not fix)")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--tie", type=float, default=0.05)
    args = ap.parse_args()
    out_dir = args.out_dir or os.path.join(args.a, "shipped")
    os.makedirs(out_dir, exist_ok=True)

    variants = [(args.a_label, args.a), (args.b_label, args.b)]
    for spec in args.extra:
        lab, _, d = spec.partition(":")
        variants.append((lab, d if os.path.isabs(d) else os.path.join(PROJ, d)))
    ost = {lab: load(os.path.join(d, "ost_qc.tsv")) for lab, d in variants}
    phx = {lab: load(os.path.join(d, "phenix_qc.tsv")) for lab, d in variants}
    drift = {lab: load(os.path.join(d, "relax_drift.tsv")) for lab, d in variants}
    raw_phx = load(os.path.join(args.a, "phenix_qc_raw.tsv"))

    models = sorted(set().union(*[set(p) for p in phx.values()]) or set())
    rows, flagged, wins = [], [], {}
    for m in models:
        cands = []
        for lab, d in variants:
            o, p, dr = ost[lab].get(m), phx[lab].get(m), drift[lab].get(m)
            if p is None:
                continue
            bad = (int(fnum(o["bad_bonds"], 1)) + int(fnum(o["bad_angles"], 1))
                   + int(fnum(o["clashes"], 1))) if o else 1
            cs = fnum(p["clashscore"])
            gs = fnum(dr["guest_shift"], float("nan")) if dr else float("nan")
            c1 = fnum(dr["c1_rmsd"], float("nan")) if dr else float("nan")
            noop = (c1 == c1) and c1 < 0.005
            cands.append(dict(label=lab, dir=d, ost_bad=bad, cs=cs, gs=gs, c1=c1, noop=noop,
                              dq=("OST" if bad else ("NOOP" if noop else ""))))
        raw_cs = fnum(raw_phx[m]["clashscore"]) if m in raw_phx else float("nan")
        ok = [c for c in cands if not c["dq"]]
        pool = ok or cands
        if not ok:
            flagged.append(m)
        best = min(pool, key=lambda c: c["cs"])
        near = [c for c in pool if c["cs"] <= best["cs"] + args.tie]
        if len(near) > 1:
            best = min(near, key=lambda c: (c["gs"] if c["gs"] == c["gs"] else float("inf")))
        wins[best["label"]] = wins.get(best["label"], 0) + 1
        shutil.copy(os.path.join(best["dir"], "final", m + ".pdb"), os.path.join(out_dir, m + ".pdb"))
        rows.append(dict(model=m, winner=best["label"], cs=best["cs"], gs=best["gs"], c1=best["c1"],
                         raw_cs=raw_cs, flagged=("YES" if not ok else ""),
                         detail="; ".join(f"{c['label']}: cs={c['cs']:.2f} gs={c['gs']:.2f} "
                                          f"ost_bad={c['ost_bad']}{'/'+c['dq'] if c['dq'] else ''}"
                                          for c in cands)))

    tsv = os.path.join(args.a, "arbitration.tsv")
    with open(tsv, "w") as f:
        f.write("model\twinner\tclashscore\tguest_shift\tc1_rmsd\traw_clashscore\tflagged\tdetail\n")
        for r in rows:
            f.write(f"{r['model']}\t{r['winner']}\t{r['cs']:.2f}\t{r['gs']:.2f}\t{r['c1']:.3f}\t"
                    f"{r['raw_cs']:.2f}\t{r['flagged']}\t{r['detail']}\n")

    cs = [r["cs"] for r in rows]
    gs = [r["gs"] for r in rows if r["gs"] == r["gs"]]
    print(f"{len(rows)} models arbitrated -> {out_dir}")
    print("  winners: " + ", ".join(f"{k}={v}" for k, v in sorted(wins.items())))
    if cs:
        print(f"  shipped clashscore: mean {sum(cs)/len(cs):.2f}  max {max(cs):.2f}")
    if gs:
        print(f"  shipped guest_shift: mean {sum(gs)/len(gs):.2f}  max {max(gs):.2f}")
    raws = [r["raw_cs"] for r in rows if r["raw_cs"] == r["raw_cs"]]
    if raws:
        print(f"  (raw, pre-relax, for reference: mean {sum(raws)/len(raws):.2f}  max {max(raws):.2f})")
    if flagged:
        print(f"  !! {len(flagged)} model(s) with NO qualifying candidate — REVIEW: {flagged}")
    print(f"  table -> {tsv}")


if __name__ == "__main__":
    main()
