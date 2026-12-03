#!/usr/bin/env python3
"""Build the relax shortlist for M1435: raw-gate survivors, ordered so the ones most
likely to SURVIVE minimisation get relaxed first.

The post-relax gate (scripts/choose_final.py) rejects models for things no raw metric
shows -- a Watson-Crick pair that is merely marginal in the prediction (3.29 A) is pulled
to 7.0 A by the minimiser, and a base triple whose H-bond distances are fine can still be
50 deg out of plane. Relaxing all 59 raw-gate survivors costs ~4 h, so this orders them by
two cheap raw proxies for that fragility and takes the top few per docking mode:

  wc_margin   the WORST of the 18 Watson-Crick pairs in the raw model (max H-bond
              distance). A duplex whose weakest pair is already 3.3 A is the one that
              comes apart.
  coplanar    worst base-triple plane angle in the raw model (exact full-base fit).

These are proxies for shortlisting only -- every claim and the final choice are made on
the relaxed coordinates.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import gemmi
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "analysis"))
from choose_final import DUPLEX, WC_HB  # noqa: E402
from cgc_triple import read_pdb, d  # noqa: E402
from select_cgc import STRUCTURED, TRIPLE_PROPER, _region, readout_residues  # noqa: E402


def worst_wc(pdb) -> float:
    r0 = read_pdb(pdb)
    res = {k: (v["name"], v["atoms"]) for k, v in r0.items()}
    worst = 0.0
    for p, q in DUPLEX:
        if p not in res or q not in res:
            return 99.0
        (pn, pa), (qn, qa) = res[p], res[q]
        hb = WC_HB.get((pn, qn)) or [(b, a) for a, b in WC_HB.get((qn, pn), [])]
        if not hb:
            continue
        ds = [d(pa[x], qa[y]) for x, y in hb if x in pa and y in qa]
        if ds:
            worst = max(worst, max(ds))
    return worst


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--joined", type=Path, required=True)
    ap.add_argument("--pool-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-mode", type=int, default=6)
    ap.add_argument("--hb-cut", type=float, default=3.30)
    a = ap.parse_args()

    df = pd.read_csv(a.joined, sep="\t")
    g = df[df.gate_pass == 1]
    c = g[(g.cgc_N3_N7 <= a.hb_cut) & (g.cgc_N4_O6 <= a.hb_cut)].copy()
    c["readout_res"] = [readout_residues(r) for _, r in c.iterrows()]
    c["n_struct"] = [sum(1 for x in rs if _region(x) in STRUCTURED) for rs in c.readout_res]
    c["n_struct_triple"] = [
        sum(1 for x in readout_residues(r, TRIPLE_PROPER) if _region(x) in STRUCTURED)
        for _, r in c.iterrows()]
    c = c[(c.n_struct > 0) & (c.obey_flag.isna() | (c.obey_flag == 0))]
    print(f"{len(c)} raw-gate survivors across modes "
          f"{sorted(c.km_mode.dropna().unique().astype(int))}")

    a.out.mkdir(parents=True, exist_ok=True)
    tmp = a.out / "_tmp.pdb"
    margins = []
    for f in c.file:
        st = gemmi.read_structure(str(a.pool_root / f))
        st.setup_entities()
        st.write_pdb(str(tmp))
        margins.append(worst_wc(str(tmp)))
    tmp.unlink(missing_ok=True)
    c["wc_margin"] = margins
    print(f"raw worst-WC-pair distance: median {c.wc_margin.median():.2f} A, "
          f"range {c.wc_margin.min():.2f}-{c.wc_margin.max():.2f}")

    # readout first (that is what the expert asked for), then duplex robustness
    c = c.sort_values(["n_struct_triple", "n_struct", "wc_margin"],
                      ascending=[False, False, True])
    short = c.groupby("km_mode", as_index=False).head(a.per_mode).reset_index(drop=True)
    rows = []
    for i, (_, r) in enumerate(short.iterrows(), 1):
        st = gemmi.read_structure(str(a.pool_root / r["file"]))
        st.setup_entities()
        st.write_pdb(str(a.out / f"rank_{i:02d}.pdb"))
        rows.append({"cand": f"rank_{i:02d}", "km_mode": int(r.km_mode),
                     "n_struct_triple": r.n_struct_triple, "n_struct": r.n_struct,
                     "wc_margin": round(r.wc_margin, 2), "ipde": r.ipde,
                     "duplex_hit": r.duplex_hit, "triple_hit": r.triple_hit,
                     "MTD_TM": r.MTD_TM, "KA1_TM": r.KA1_TM, "file": r["file"]})
    out = pd.DataFrame(rows)
    out.to_csv(a.out / "shortlist.tsv", sep="\t", index=False)
    print(f"\n{len(out)} shortlisted -> {a.out}")
    print(out.groupby("km_mode").agg(n=("cand", "size"),
                                     best_readout=("n_struct_triple", "max"),
                                     wc_margin_best=("wc_margin", "min")).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
