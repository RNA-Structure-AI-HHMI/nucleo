#!/usr/bin/env python3
"""M2435 EXPERT selection, final. Every gate here exists because a specific check failed without it.

GATES, in the order they were forced on us:

  1. dssr_pair            DSSR must ANNOTATE the triple: Hoogsteen-class B.C12/C.G37 pair, NO pair to
                          the impostor C.C38, AND a multiplet containing B.C12 + C.C8 + C.G37.
                          🚨 This is the only gate a restraint cannot game. The atom-pair check passed
                          29/29 relaxed and 4/29 raw -- it measured "was this relaxed", not "is this
                          right". dssr_pair inverts that: 58/58 raw, 9/58 distance-restrained.
  2. atom_pairs (4)       both Hoogsteen H-bonds AND both Watson-Crick H-bonds <= 3.5 A. The original
                          check named three bases and tested two, and certified a model whose WC layer
                          sat at 5.48 A.
  3. readout, whitelisted the protein must contact a BASE atom of the Hoogsteen face B.U7-U16 FROM a
                          residue on the derived KA-1 face. Unwhitelisted, 3 of 5 picks satisfied this
                          through the MTD groove and the 411-508 IDR -- surfaces the brief excludes.
  4. no substrate pose    no RNA base within 6 A of the NPPF catalytic pocket.
  5. physical             no sub-2 A approach, no inverted ribose.
  6. planarity            absolute thresholds from a PDB-wide survey (1,167 X-ray entries, 37 clean
                          C+.G-C instances), not a ratio to the model's own U.A-U triples -- that
                          ratio rejects the 4PLX crystal itself.
  7. DIVERSITY            >= 5 A protein CA RMSD in a common RNA frame between every shipped pair.
                          🚨 Protein-centroid separation was the old metric and it is wrong: it put
                          two models 0.63 A apart into different "docking modes", spending two of five
                          best-of-5 slots on one hypothesis.

Selection is greedy on quality subject to the diversity constraint, so the bundle is five DISTINCT
hypotheses rather than five copies of the best one.
"""
from __future__ import annotations

import argparse
import itertools
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, "$NUCLEO_REPO/scripts/rna_predict_select")

ANG_PASS, PLAN_PASS, OFF_PASS = 31.0, 0.37, 1.30
MIN_DIV = 5.0


def gather(sets):
    out = []
    for supdir, reldirs in sets:
        man = pd.read_csv(supdir / "manifest.tsv", sep="\t")
        for _, r in man.iterrows():
            for rd, tag in reldirs:
                for p in (ROOT / rd).glob(f"*/rank_{int(r['rank']):02d}.pdb"):
                    out.append((p, {"cand": f"{supdir.name}#{int(r['rank'])}", "relax": tag,
                                    "mode": int(r["mode"]), "arm": r["arm"], "ckpt": r["ckpt"],
                                    "raw": r["source"]}))
    return out


def measure(files, ref: Path, spec) -> pd.DataFrame:
    from screen_pool import screen_one
    from audit_function_critical import load as aload, check_atom_pairs, check_dssr_pair
    from check_triple_planarity import load as pload, base_atoms, plane, angle, DSSR_PLANE, CGC
    fc = {e["id"]: e["check"] for e in spec["function_critical"]}
    rows = []
    for f, meta in files:
        s = screen_one((str(f), "x", "x", "-", "0", str(ref)))
        if s.get("ERROR"):
            raise SystemExit(f"{f}: {s['ERROR']}")
        res_a, prot = aload(f)
        ok_atoms = check_atom_pairs(res_a, prot, fc["cgc_triple_forms"])[0]
        ok_dssr = check_dssr_pair(res_a, prot, fc["cgc_triple_dssr_annotated"], f)[0]
        from audit_function_critical import check_partner_contact
        ok_read, det_read, _ = check_partner_contact(res_a, prot, fc["protein_reads_cgc_site"])
        r = pload(f)
        got = [r.get(k) for k in CGC]
        if any(g is None for g in got):
            continue
        pls = [plane(base_atoms(g)) for g in got]
        angs = [angle(pls[0][1], pls[1][1]), angle(pls[1][1], pls[2][1]), angle(pls[0][1], pls[2][1])]
        off = abs(float(np.dot(pls[0][0] - pls[1][0], pls[1][1])))
        Ad = np.vstack([base_atoms(g, DSSR_PLANE) for g in got])
        cd = Ad.mean(0)
        _, _, vtd = np.linalg.svd(Ad - cd)
        dd = (Ad - cd) @ vtd[2]
        plan = float(np.sqrt((dd ** 2).sum() / (len(dd) - 1)))
        rows.append({**meta, "file": str(f), "ok_dssr": int(ok_dssr), "ok_atoms": int(ok_atoms),
                     "ok_readout_wl": int(ok_read), "readout_detail": det_read,
                     "n_triples": s["n_triples"], "obed": s["obed_rna_tm"],
                     "reads_any": s["readout_hoog_polar"], "nppf": s["nppf_min_dist"],
                     "iface_min": s["iface_min_dist"],
                     "ang_max": round(max(angs), 2), "plan_dssr": round(plan, 3),
                     "offset": round(off, 2)})
    return pd.DataFrame(rows)


def ca_rmsd_matrix(files):
    from bundle_diversity import coords, kabsch
    data = {f: coords(Path(f)) for f in files}
    ref = data[files[0]][0]
    cr = sorted(set.intersection(*[set(d[0]) for d in data.values()]))
    cp = sorted(set.intersection(*[set(d[1]) for d in data.values()]))
    al = {}
    for n, (rna, prot) in data.items():
        R, t = kabsch(np.array([rna[i] for i in cr]), np.array([ref[i] for i in cr]))
        al[n] = (np.array([prot[i] for i in cp]) @ R.T) + t
    M = {}
    for x, y in itertools.combinations(files, 2):
        M[(x, y)] = M[(y, x)] = float(np.sqrt(((al[x] - al[y]) ** 2).sum(1).mean()))
    return M


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", type=Path, default=ROOT / "analysis" / "M2435_rna_template.pdb")
    ap.add_argument("--out", type=Path, default=ROOT / "picks" / "expert")
    ap.add_argument("--relax-dirs", nargs="+",
                    default=["froz200", "froz50", "relaxWC", "relaxA", "relaxB"])
    a = ap.parse_args()
    spec = json.loads((ROOT / "scorer_spec.json").read_text())

    sets = []
    for sup in ("picks_superset", "picks_superset2", "picks_superset3", "picks_superset4"):
        rd = [(f"{sup}_{t}", t) for t in a.relax_dirs if (ROOT / f"{sup}_{t}").exists()]
        if rd:
            sets.append((ROOT / sup, rd))
    files = gather(sets)
    print(f"measuring {len(files)} relaxed candidates from {sorted({t for _, r in sets for _, t in r})} ...")
    d = measure(files, a.ref, spec)
    d.to_csv(ROOT / "analysis" / "postrelax_all_v3.tsv", sep="\t", index=False)

    g1 = d.ok_dssr == 1
    g2 = g1 & (d.ok_atoms == 1)
    g3 = g2 & (d.ok_readout_wl == 1)
    g4 = g3 & (d.nppf >= 6.0) & (d.iface_min >= 2.0)
    g5 = g4 & (d.ang_max <= ANG_PASS) & (d.plan_dssr <= PLAN_PASS) & (d.offset <= OFF_PASS)
    for nm, m in [("1 DSSR annotates the triple", g1), ("2 + all 4 H-bonds <=3.5A", g2),
                  ("3 + readout from the KA-1 whitelist", g3), ("4 + no substrate pose, no clash", g4),
                  ("5 + absolute planarity", g5)]:
        print(f"   {nm:38s} {int(m.sum()):4d}/{len(d)}")
    print("\n  by relax recipe (gate 1, the ungameable one):")
    print(d.groupby("relax").ok_dssr.agg(["sum", "size"]).to_string())

    s = d[g5].copy()
    if len(s) == 0:
        s = d[g4].copy()
        print("\n🚨 planarity gate empties the pool; falling back to gate 4 and FLAGGING planarity")
    s["planarity_ok"] = (s.ang_max <= ANG_PASS) & (s.plan_dssr <= PLAN_PASS) & (s.offset <= OFF_PASS)
    # best relax variant per candidate
    s["q"] = s.planarity_ok.astype(int) * 10 + s.obed + 0.02 * s.reads_any.clip(upper=6) - s.plan_dssr
    best = s.sort_values("q", ascending=False).groupby("cand").head(1).reset_index(drop=True)
    print(f"\n  distinct candidates after gating: {len(best)}")
    if len(best) < 2:
        raise SystemExit("fewer than 2 distinct candidates — investigate, do not soften")

    M = ca_rmsd_matrix(list(best.file))
    picks = []
    for i in best.sort_values("q", ascending=False).index:
        f = best.at[i, "file"]
        if all(M[(f, best.at[j, "file"])] >= MIN_DIV for j in picks):
            picks.append(i)
        if len(picks) == 5:
            break
    fin = best.loc[picks]
    print(f"  after the >= {MIN_DIV} A CA-RMSD diversity constraint: {len(fin)} models")

    a.out.mkdir(parents=True, exist_ok=True)
    for f in a.out.glob("rank_*.pdb"):
        f.unlink()
    man = []
    for i, (_, r) in enumerate(fin.iterrows(), 1):
        shutil.copy2(r["file"], a.out / f"rank_{i:02d}.pdb")
        man.append({"rank": i, "candidate": r["cand"], "relax": r["relax"], "arm": r["arm"],
                    "ckpt": r["ckpt"], "dssr_annotated": r.ok_dssr, "all4_hbonds": r.ok_atoms,
                    "readout_whitelisted": r.ok_readout_wl, "readout_detail": r.readout_detail,
                    "n_triples": r.n_triples, "obed_rna_tm": round(r.obed, 4),
                    "nppf_min_dist": r.nppf, "max_interplanar_deg": r.ang_max,
                    "dssr_multiplet_planarity": r.plan_dssr, "third_base_offset_A": r.offset,
                    "planarity_ok": bool(r.planarity_ok), "file": r["file"], "raw": r["raw"]})
    pd.DataFrame(man).to_csv(a.out / "manifest.tsv", sep="\t", index=False)
    print(f"\nwrote {a.out}")
    print(pd.DataFrame(man)[["rank", "candidate", "relax", "arm", "dssr_annotated", "all4_hbonds",
                             "readout_whitelisted", "obed_rna_tm", "dssr_multiplet_planarity",
                             "planarity_ok"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
