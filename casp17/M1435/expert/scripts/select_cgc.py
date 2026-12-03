#!/usr/bin/env python3
"""Re-select the M1435 expert top-5 under the C+*G-C readout criterion of the feedback.

[Record copy: the verbatim 2026-07-29 expert quote is removed here. In summary: binding
depends on the C+.G-C triple, and at least 4 models should have a protein contact to a
base atom of it.]

WHAT CHANGES vs scripts/select_diverse_v2.py: a new HARD GATE clause, plus a
within-mode tie-break. The diverse cover over docking modes is unchanged.

The gate has three parts, because measuring the delivered bundle showed the
requirement was failing in a way a visual check could not have caught:
  1. the C12(B)+ . G37(C) - C8(C) Hoogsteen is actually MADE -- both canonical H-bonds
     C:N3...G:N7 and C:N4...G:O6 <= 3.3 A. 0 of the 5 delivered models made it (best
     3.75/3.33 A). Note this is not a one-pair register shift -- C12's base stays
     nearest G37 by centroid in all 5 -- it is a BROKEN triple: C12 rotates so it
     presents O2 where N3(H+) is required, and DSSR then annotates a spurious
     pyrimidine-pyrimidine C12.C38 contact and reports the multiplet as
     B.C12/C.G7/C.C38, which is exactly the residue list named in the feedback.
  2. at least one POLAR protein atom (N/O) within 3.5 A of a polar NUCLEOBASE atom of
     the Mut3 site. The biology is a chemical readout of the site's identity -- an
     isosteric U*A-U swap abolishes binding (Brown et al. PNAS 2016, Mut3; below) -- so a vdW brush is not the thing being
     asked for; a specific polar contact is.
  3. that contact must come from a STRUCTURED RNA-binding region (RRR 382-390,
     VCR1 310-381, VCR2/KA-1 509-562). Isolated MTD 1-291 does not bind and full-length
     is required, so the C-terminal regions are the anchor; 407-508 is called disordered
     by every predictor we ran, so a "readout" made only by it is not a modelled
     interface.

RANKING. Confidence (interface PDE) is kept as the final tie-break -- the campaign's own
benchmark found motif-aware RANKING <= confidence -- but it does NOT order the modes,
because on the contact specialist ipde is confounded by obedience to whichever contacts
that arm imposed, so a model steered elsewhere that merely brushes the site would
outrank an on-hypothesis one. Modes are ordered by how fully they realize the requested
interaction: polar contacts to the triple proper first, then to the whole Mut3 site,
then ipde.

WHAT IS GIVEN UP, stated plainly: the two FREE-CORE slots. The unsteered core
checkpoints (calibrated 0424 / re0512) form the C+*G-C in 0 of 672 predictions -- their
third strand sits ~1 A wide at that one position (median N3...N7 3.71 A vs the
specialist's 2.94 A) -- so no free-core model can pass the new gate. The unsteered
hypothesis is still represented in our submissions by the BASE server bundle, which is
the frozen global-pLDDT policy over exactly that core.

Usage:
  python3 select_cgc.py --joined analysis/out/cgc_v2_joined.tsv \\
      --pool-root ../20260716_CASP17_M1435/pool_v2_all --out picks_cgc --n 4
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import gemmi
import pandas as pd

# METTL16 regions, from the campaign brief. The structured RNA-binding regions are the
# ones the mutagenesis implicates (dRRR weakens binding ~10x; isolated MTD 1-291 does
# not bind at all, so the C-terminal VCR/KA-1 is a required anchor). 407-508 is the
# insert every predictor calls disordered.
STRUCTURED = {"RRR", "VCR1", "VCR2"}


def _region(r: int) -> str:
    if r <= 291:
        return "MTD"
    if 310 <= r <= 381:
        return "VCR1"
    if 382 <= r <= 390:
        return "RRR"
    if 509 <= r:
        return "VCR2"
    return "insert"


# The experiment that licenses this whole requirement is Brown et al. PNAS 2016
# (113:14013) Fig 1D "Mut3": the C+*G-C/C-G interruption is swapped for U*A-U/A-U and
# competition is abolished, while the triplex itself is retained. Mut3 changes FIVE
# nucleotides -- the triple (B12, C37, C8) AND the adjacent reset doublet (C7, C38) --
# so the experiment does not resolve which of the five the protein actually reads.
# The faithful contact site is therefore all five. (It also reconciles the feedback's
# residue list, which named G7 and C38 (chain C) with C12 (chain B), with the DSSR/crystal
# assignment of the triple proper: the feedback named the doublet, which Mut3 does mutate.)
MUT3_SITE = ["B12", "C37", "C8", "C7", "C38"]
TRIPLE_PROPER = ["B12", "C37", "C8"]


def readout_residues(row, site=MUT3_SITE) -> list:
    """Protein residues making a POLAR contact to a nucleobase atom of the site."""
    out = set()
    for tag in site:
        v = row.get(f"whohb_{tag}")
        if isinstance(v, str) and v:
            out |= {int(x) for x in v.split(";")}
    return sorted(out)


def readout_regions(row, site=MUT3_SITE) -> set:
    return {_region(r) for r in readout_residues(row, site)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--joined", type=Path, required=True)
    ap.add_argument("--pool-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=4, help="1:1 slots (slot 5 is the 2:1 hedge)")
    ap.add_argument("--hb-cut", type=float, default=3.30,
                    help="max distance for BOTH canonical C+*G Hoogsteen H-bonds")
    args = ap.parse_args()

    df = pd.read_csv(args.joined, sep="\t")
    n0 = len(df)
    g = df[df.gate_pass == 1]
    c = g[(g.cgc_N3_N7 <= args.hb_cut) & (g.cgc_N4_O6 <= args.hb_cut)].copy()
    c["readout_res"] = [readout_residues(r) for _, r in c.iterrows()]
    c["readout"] = [readout_regions(r) for _, r in c.iterrows()]
    c["triple_res"] = [readout_residues(r, TRIPLE_PROPER) for _, r in c.iterrows()]
    # count only the STRUCTURED-region contacts: a raw contact count is inflated by
    # residues of the disordered insert and by MTD residues that the biochemistry says
    # cannot by themselves make an interface.
    c["n_struct"] = [sum(1 for x in rs if _region(x) in STRUCTURED) for rs in c.readout_res]
    c["n_struct_triple"] = [sum(1 for x in rs if _region(x) in STRUCTURED)
                            for rs in c.triple_res]
    n_no_readout = int((c.n_struct == 0).sum())
    c = c[c.n_struct > 0]
    # a docking hypothesis that only works by distorting a templated protein domain is
    # not a hypothesis about docking -- same rule as select_diverse_v2.py
    clean = c[c.obey_flag.isna() | (c.obey_flag == 0)]
    if len(clean) < args.n:
        print(f"!! only {len(clean)} obedience-clean candidates; falling back to all {len(c)}")
        clean = c
    print(f"pool {n0} -> gate_pass {len(g)} -> +C+*G-C Hoogsteen formed {len(c) + n_no_readout} "
          f"-> +structured readout of the Mut3 site {len(c)} (dropped {n_no_readout}) "
          f"-> obedience-clean {len(clean)}")
    print(f"   modes represented: {sorted(clean.km_mode.dropna().unique().astype(int))}")

    # Diverse cover over docking modes. Within a mode, the representative is the model
    # that realizes the requested readout interaction most fully (most polar readout
    # contacts to the triple), ties broken by the campaign's confidence channel.
    # ipde is NOT used to rank across modes: on the contact specialist it is confounded
    # by obedience to whichever contacts that arm imposed, so a model steered elsewhere
    # that merely brushes the triple would outrank an on-hypothesis one.
    order = ["n_struct_triple", "n_struct", "ipde"]
    asc = [False, False, True]
    clean = clean.sort_values(order, ascending=asc)
    reps = clean.groupby("km_mode", as_index=False).first().sort_values(order, ascending=asc)
    picks = reps.head(args.n).copy()
    dropped = reps.tail(max(0, len(reps) - args.n))
    if len(dropped):
        print(f"   modes dropped for lack of slots: {sorted(dropped.km_mode.astype(int))} "
              f"(weakest readout among mode representatives)")

    args.out.mkdir(parents=True, exist_ok=True)
    cols = ["km_mode", "cell", "seed", "ipde", "plddt", "MTD_TM", "KA1_TM", "RNA_TM",
            "duplex_hit", "triple_hit", "cgc_N3_N7", "cgc_N4_O6", "cgc_hbond",
            "cgc_touch40", "cgc_touch45", "n_struct", "n_struct_triple",
            "whohb_B12", "whohb_C37", "whohb_C8", "whohb_C7", "whohb_C38",
            "n_rrr", "n_ka1", "n_mtd", "file"]
    rows = []
    for i, (_, r) in enumerate(picks.iterrows(), 1):
        src = args.pool_root / r["file"]
        st = gemmi.read_structure(str(src))
        st.setup_entities()
        st.write_pdb(str(args.out / f"rank_{i:02d}.pdb"))
        shutil.copy(src, args.out / f"rank_{i:02d}.cif")
        rows.append({"rank": i, "role": "cgc-diverse",
                     "readout": "+".join(sorted(r["readout"])),
                     **{k: r.get(k) for k in cols}})
    out = pd.DataFrame(rows)
    out.to_csv(args.out / "manifest.tsv", sep="\t", index=False)
    print(out[["rank", "km_mode", "ipde", "MTD_TM", "KA1_TM", "triple_hit",
               "cgc_N3_N7", "cgc_N4_O6", "n_struct_triple", "n_struct", "readout"]].to_string(index=False))
    print(f"\nwrote {args.out}/rank_01..{len(rows):02d} + manifest.tsv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
