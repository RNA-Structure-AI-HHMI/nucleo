#!/usr/bin/env python3
"""Human METTL16 KA-1 RNA face by SPATIAL transfer from the pombe KA-1:RNA complexes.

Improves on the residue-alignment transfer (derive_ka1_rna_face.py), which failed:
the pombe RNA-contacting clusters (incl. the spRRR R339/R342/R343) had NO human
structural equivalent in 6M1U, because the corresponding human RRR (382-388) is
DISORDERED in that apo crystal. Two fixes:

  1. Use the AlphaFold model as the human KA-1 frame, not 6M1U. AF models the RRR
     (382-388) at pLDDT 74 and 389-410 at 66 -- moderate but present -- whereas
     6M1U has no coordinates there at all. AF's KA-1 fold is validated: TM 0.89 /
     RMSD 1.47 A vs 6M1U over the residues 6M1U does resolve.
  2. Transfer SPATIALLY, not through a residue map: superpose the human KA-1 onto
     the pombe KA-1, then ask which human residues land within a cutoff of the
     pombe-bound RNA. This is robust to alignment gaps.

The output is a docking HYPOTHESIS. It is scored against independent human
mutagenesis that was never used to build it.

Usage:
  python3 derive_ka1_rna_face_spatial.py --cif-dir templates/cif --out research/ka1_face
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import gemmi
import numpy as np

USALIGN = "$MAMBA_ROOT_PREFIX/envs/nucleo/bin/USalign"

# Human KA-1 = two sequence segments folding into one domain (see WORKING_LOG).
HUMAN_KA1_SEGMENTS = [(310, 410), (509, 562)]
POS_CONTROLS = {"RRR_382_388 (dRRR -> ~10x weaker binding)": list(range(382, 389))}
NEG_CONTROLS = {
    "K310A_R541A (no activity loss)": [310, 541],
    "W378A_H380A (no activity loss)": [378, 380],
    "R552A_R557A (no activity loss)": [552, 557],
}


def load(p: Path) -> gemmi.Structure:
    st = gemmi.read_structure(str(p))
    st.setup_entities()
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    st.remove_waters()
    return st


def dump_ca(st, chain, out: Path, segs=None) -> int:
    o = gemmi.Structure(); o.spacegroup_hm = "P 1"
    m = gemmi.Model("1"); c = gemmi.Chain("A"); n = 0
    for r in st[0][chain]:
        if segs and not any(a <= r.seqid.num <= b for a, b in segs):
            continue
        if r.find_atom("CA", "*"):
            c.add_residue(r); n += 1
    m.add_chain(c); o.add_model(m); o.setup_entities(); o.write_pdb(str(out))
    return n


def superpose_matrix(mob: Path, ref: Path, tmp: Path):
    """USalign mobile->ref; return (t, U) with x' = U @ x + t."""
    subprocess.run([USALIGN, str(mob), str(ref), "-m", str(tmp)],
                   capture_output=True, text=True, check=True)
    rows = []
    for line in tmp.read_text().splitlines():
        f = line.split()
        if len(f) == 5 and f[0] in ("0", "1", "2"):
            rows.append([float(x) for x in f[1:]])
    M = np.array(rows)
    return M[:, 0], M[:, 1:]


def rna_coords(st) -> np.ndarray:
    ok = {"A", "C", "G", "U", "GTP", "A23", "PSU", "5MC", "OMG", "OMC", "1MA"}
    pts = []
    for ch in st[0]:
        names = {r.name for r in ch}
        if names and names <= ok:
            for r in ch:
                for a in r:
                    if a.element != gemmi.Element("H"):
                        pts.append([a.pos.x, a.pos.y, a.pos.z])
    return np.array(pts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cif-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cutoff", type=float, default=8.0,
                    help="CA-to-RNA-heavy-atom cutoff (CA-based, so looser than an all-atom 4.5)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rep = {"cutoff_CA_to_RNA": args.cutoff}

    af = load(args.cif_dir / "AF-Q86W50-F1.cif")
    af_ka1 = args.out / "af_KA1_withRRR.pdb"
    n_af = dump_ca(af, "A", af_ka1, HUMAN_KA1_SEGMENTS)

    per_struct = {}
    votes: dict[int, int] = {}
    for pid, pchain in (("9M86", "A"), ("9M86", "C"), ("9U47", "A"), ("9U48", "A")):
        sp = load(args.cif_dir / f"{pid}.cif")
        sp_ka1 = args.out / f"{pid}_{pchain}_KA1.pdb"
        n_sp = dump_ca(sp, pchain, sp_ka1, [(270, 400)])
        t, U = superpose_matrix(af_ka1, sp_ka1, args.out / f"mtx_{pid}_{pchain}.txt")
        R = rna_coords(sp)
        hits = {}
        for r in af[0]["A"]:
            if not any(a <= r.seqid.num <= b for a, b in HUMAN_KA1_SEGMENTS):
                continue
            ca = r.find_atom("CA", "*")
            if not ca:
                continue
            p = U @ np.array([ca.pos.x, ca.pos.y, ca.pos.z]) + t
            d = float(np.linalg.norm(R - p, axis=1).min())
            if d <= args.cutoff:
                hits[r.seqid.num] = round(d, 2)
        per_struct[f"{pid}_{pchain}"] = hits
        for k in hits:
            votes[k] = votes.get(k, 0) + 1
        print(f"{pid} chain {pchain}: spKA-1 {n_sp} CA | human AF KA-1 {n_af} CA "
              f"-> {len(hits)} human residues within {args.cutoff} A of the bound RNA")

    consensus = sorted([r for r, n in votes.items() if n >= 3])
    print(f"\n=> PREDICTED HUMAN KA-1 RNA FACE (>=3 of 4 pombe complexes): {consensus}")
    rep["per_structure"] = {k: sorted(v) for k, v in per_struct.items()}
    rep["consensus_face"] = consensus

    print("\n--- BLIND VALIDATION vs human mutagenesis (never used to build this) ---")
    val = {}
    for nm, res in {**POS_CONTROLS, **NEG_CONTROLS}.items():
        on = [r for r in res if r in consensus]
        kind = "POSITIVE" if nm in POS_CONTROLS else "NEGATIVE"
        ok = (len(on) > 0) if kind == "POSITIVE" else (len(on) == 0)
        val[nm] = {"kind": kind, "on_face": on, "consistent": ok}
        print(f"  [{'PASS' if ok else 'FAIL'}] {kind:8s} {nm:42s} on_face={on or '-'}")
    rep["validation"] = val
    n_ok = sum(v["consistent"] for v in val.values())
    print(f"\n  {n_ok}/{len(val)} mutagenesis controls consistent with the predicted face")
    rep["controls_passed"] = f"{n_ok}/{len(val)}"

    (args.out / "ka1_face_spatial.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(f"wrote {args.out/'ka1_face_spatial.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
