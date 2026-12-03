#!/usr/bin/env python3
"""Interface pLDDT (iPLDDT) -- the pLDDT analogue of ipTM.

Motivation: ipTM = pTM restricted to INTER-chain token pairs
(confirmed in nucleo/model/sample_confidence.py::calculate_iptm), and the PAE/pTM
head that produces it is poorly calibrated -- degenerate/quantized on the 0424 and
contactspec ckpts. pLDDT is a better-calibrated, per-atom head and is non-degenerate
on ALL ckpts. The existing `chain_pair_plddt` is NOT interface-restricted (its mask
is chainA UNION chainB -> dominated by the 562-aa protein), so it has the same
blindness as global pLDDT.

So compute the TRUE interface pLDDT: restrict the per-residue pLDDT (from the CIF
B-factor column) to the INTERFACE residues -- protein residues contacting the RNA and
RNA residues contacting the protein -- and average. Variants:
  iplddt_prot : mean pLDDT over protein interface residues  (docking uncertainty lives here;
                the RNA is templated so its pLDDT is high/flat)
  iplddt_rna  : mean over RNA interface residues
  iplddt_both : mean over all interface residues
Reported at two contact shells (5 A tight contacts, 8 A neighbourhood).

This is a per-residue LOCAL-confidence signal at the interface -- related to but not
identical to ipTM's relative-positioning signal. It is validated (non-degeneracy per
ckpt; correlation with ipTM where ipTM is trustworthy; variation across docking modes)
before any use in selection.

Usage:
  python3 compute_iplddt.py --scored research/v2_full/scored_obed.tsv --pool-root pool_v2_all \
      --out research/v2_full/iplddt.tsv [--jobs 24] [--gated-only]
"""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gemmi
import numpy as np

RNA_SET = {"A", "C", "G", "U"}


def _split(cif):
    st = gemmi.read_structure(cif); st.setup_entities()
    st.remove_alternative_conformations(); st.remove_hydrogens(); st.remove_waters()
    prot, rna = [], []          # lists of (resid, plddt, coords[n,3])
    for ch in st[0]:
        names = {r.name for r in ch}
        is_rna = names and names <= RNA_SET and len(names) <= 4
        for r in ch:
            xyz = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in r])
            pl = float(np.mean([a.b_iso for a in r]))   # per-residue pLDDT = mean atom B-factor
            (rna if is_rna else prot).append((r.seqid.num, pl, xyz))
    return prot, rna


def _iface(prot, rna, cut):
    """Return (protein interface plddts, rna interface plddts)."""
    if not prot or not rna:
        return [], []
    R = np.vstack([c for _, _, c in rna])
    P = np.vstack([c for _, _, c in prot])
    pi, ri = [], []
    for _, pl, c in prot:
        if np.linalg.norm(c[:, None, :] - R[None, :, :], axis=-1).min() <= cut:
            pi.append(pl)
    for _, pl, c in rna:
        if np.linalg.norm(c[:, None, :] - P[None, :, :], axis=-1).min() <= cut:
            ri.append(pl)
    return pi, ri


def one(args_tuple):
    rel, pool = args_tuple
    try:
        prot, rna = _split(f"{pool}/{rel}")
    except Exception:
        return None
    if not prot or not rna:
        return None
    out = {"file": rel}
    for cut, tag in ((5.0, "5"), (8.0, "8")):
        pi, ri = _iface(prot, rna, cut)
        both = pi + ri
        out[f"iplddt_prot_{tag}"] = round(float(np.mean(pi)), 3) if pi else None
        out[f"iplddt_rna_{tag}"] = round(float(np.mean(ri)), 3) if ri else None
        out[f"iplddt_both_{tag}"] = round(float(np.mean(both)), 3) if both else None
        out[f"n_iface_{tag}"] = len(both)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", type=Path, required=True)
    ap.add_argument("--pool-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--gated-only", action="store_true")
    args = ap.parse_args()

    rows = list(csv.DictReader(args.scored.open(), delimiter="\t"))
    files = [r["file"] for r in rows if (not args.gated_only or r["gate_pass"] == "1")]
    print(f"computing interface pLDDT for {len(files)} predictions ({args.jobs} workers) ...")
    work = [(f, str(args.pool_root)) for f in files]
    res = {}
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for i, r in enumerate(ex.map(one, work, chunksize=4)):
            if r:
                res[r["file"]] = r
            if (i + 1) % 400 == 0:
                print(f"  {i+1}/{len(files)} ...", flush=True)

    extra = ["iplddt_prot_5", "iplddt_rna_5", "iplddt_both_5", "n_iface_5",
             "iplddt_prot_8", "iplddt_rna_8", "iplddt_both_8", "n_iface_8"]
    cols = list(rows[0].keys()) + extra
    with args.out.open("w") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            o = res.get(r["file"], {})
            merged = dict(r)
            merged.update({k: o.get(k) for k in extra})
            f.write("\t".join("" if merged.get(c) is None else str(merged.get(c)) for c in cols) + "\n")
    print(f"wrote {args.out} ({len(res)} with interface pLDDT)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
