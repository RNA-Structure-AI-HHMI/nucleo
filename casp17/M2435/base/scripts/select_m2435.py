#!/usr/bin/env python3
"""Select the M2435 BASE and EXPERT top-5 bundles.

BASE   -- the frozen automated policy, untouched: the standard calibrated_20260424 fleet arm
          (`core`, token-3D template + protein MSA), top 5 by pLDDT. This is the honest baseline and
          is NOT allowed to see any of the biology below.

EXPERT -- physical/biological admissibility FIRST, then a hedge across docking modes.
          Gates, all measured on the same coordinates:
            1. C+.G-C formed        DSSR calls a Hoogsteen-class B.C12/C.G37 pair AND no B.C12-C.C38
            2. reads the face       >=1 polar protein contact <=3.5 A to a BASE atom of B.U7-U16
            3. not a substrate      no RNA base within 6 A of the NPPF pocket (N184-P186-F187)
            4. protein folded       MTD TM >= 0.85 and VCR TM >= 0.70 vs their own donor crystals
          Confidence is deliberately NOT a gate: it is measured to be BLIND to gate 1
          (r = +0.035 pLDDT, +0.016 ipTM, +0.112 gpde over 360 templated predictions).

Ranking after the gate is by RNA obedience, not confidence, for the same reason.

The hedge. `docking mode` is computed by superposing each survivor's RNA onto the fed 4PLX template
and taking the protein centroid in that common frame, then clustering. Spending all five slots on one
docking register would be a bet, not a prediction -- the register is a named fold-uncertainty axis and
no experiment resolves it (no METTL16 point mutant has ever been assayed against MALAT1).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
USALIGN = "$MAMBA_ROOT_PREFIX/envs/nucleo/bin/USalign"


def rna_frame_protein_centroid(pdb: Path, ref: Path, work: Path):
    """Superpose the model's RNA onto the template RNA; return the protein centroid in that frame."""
    st = gemmi.read_structure(str(pdb))
    st.setup_entities()
    st.remove_ligands_and_waters()
    st.remove_hydrogens()

    def cat(src_model, out: Path):
        new = gemmi.Structure(); m = gemmi.Model("1"); nc = gemmi.Chain("A")
        for cname, off in (("B", 0), ("C", 18)):
            try:
                ch = src_model[cname]
            except Exception:
                continue
            for r in ch:
                rr = r.clone(); rr.seqid = gemmi.SeqId(r.seqid.num + off, " "); nc.add_residue(rr)
        m.add_chain(nc); new.add_model(m); new.setup_entities()
        out.write_text(new.make_pdb_string())

    mm, rr = work / "m.pdb", work / "r.pdb"
    cat(st[0], mm)
    rst = gemmi.read_structure(str(ref)); rst.setup_entities()
    cat(rst[0], rr)
    mf = work / "mat.txt"
    subprocess.run([USALIGN, str(mm), str(rr), "-m", str(mf), "-atom", " C1'", "-ter", "0"],
                   capture_output=True, text=True, timeout=300)
    rows = [[float(x) for x in l.split()[1:]] for l in mf.read_text().splitlines()
            if len(l.split()) == 5 and l.split()[0] in ("0", "1", "2")]
    if len(rows) != 3:
        raise RuntimeError(f"USalign matrix parse failed for {pdb}")
    arr = np.array(rows); R, t = arr[:, 1:], arr[:, 0]
    pts = [np.array([a.pos.x, a.pos.y, a.pos.z]) for r in st[0]["A"] for a in r if a.name == "CA"]
    if not pts:
        raise RuntimeError(f"no protein CA in {pdb}")
    return (t + (R @ np.array(pts).T).T).mean(axis=0)


def stage(rows: pd.DataFrame, out: Path, label: str, note: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    man = []
    for i, (_, r) in enumerate(rows.iterrows(), 1):
        # stage by the `file` column, never by basename: the same seed_X_sample_Y basename
        # exists in several arm directories with different coordinates.
        dst = out / f"rank_{i:02d}.pdb"
        shutil.copy2(r["file"], dst)
        man.append({"rank": i, "source": r["file"], "arm": r["arm2"], "ckpt": r["ckpt"],
                    "seed": r["seed"], "sample": r["sample"],
                    "plddt": round(r["plddt"], 2), "obed_rna_tm": round(r["obed_rna_tm"], 4),
                    "cgc_pair": int(r["cgc_pair"]), "n_triples": int(r["n_triples"]),
                    "readout_hoog_polar": int(r["readout_hoog_polar"]),
                    "readout_hoog_mind": r["readout_hoog_mind"],
                    "nppf_min_dist": r["nppf_min_dist"],
                    "tm_MTD": r["tm_MTD_donor"], "tm_VCR": r["tm_VCR_donor"],
                    "mode": r.get("mode", "-")})
    pd.DataFrame(man).to_csv(out / "manifest.tsv", sep="\t", index=False)
    (out / "rationale.md").write_text(note)
    print(f"  {label}: {len(man)} models -> {out}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--joined", type=Path, default=ROOT / "analysis" / "pool_joined.tsv")
    ap.add_argument("--ref", type=Path, default=ROOT / "analysis" / "M2435_rna_template.pdb")
    ap.add_argument("--out", type=Path, default=ROOT / "picks")
    a = ap.parse_args()

    d = pd.read_csv(a.joined, sep="\t")
    d["reads_h"] = (d.readout_hoog_polar > 0).astype(int)

    # ---------------- BASE: frozen policy, no biology ----------------
    # BASE is the FROZEN policy and may only draw from the frozen fleet
    # (calibrated_20260424 / its re0512 recalibration). `exact_balanced_20260723` post-dates the
    # policy and must never enter a BASE bundle, independently of how it scores. It exists in this
    # pool ONLY as the `core__ebsmoke` obedience smoke test. Asserted, not just filtered.
    FROZEN_CKPTS = ("A1_complex_no_tpl", "A2_complex_tpl", "A3_rnaonly_no_tpl",
                    "A3_rnaonly_no_tpl_wildcard", "A4_rnaonly_tpl")
    base_pool = d[d.arm2.str.startswith("core__core_sg")].copy()
    bad = base_pool[~base_pool.ckpt.str.replace(r"_(0424|re0512)$", "", regex=True).isin(FROZEN_CKPTS)]
    if len(bad):
        raise SystemExit("BASE pool contaminated by non-frozen checkpoints: "
                         f"{sorted(bad.ckpt.unique())}")
    if base_pool.arm2.str.contains("ebsmoke|exact_balanced").any():
        raise SystemExit("BASE pool contains an exact_balanced arm — refusing to build BASE")
    base = base_pool.nlargest(5, "plddt").copy()
    base["mode"] = "-"

    # ---------------- EXPERT: gate, then hedge ----------------
    gate = ((d.cgc_pair == 1) & (d.cgc_wrong_c38 == 0) & (d.reads_h == 1)
            & (d.nppf_min_dist >= 6.0)
            & (d.tm_MTD_donor >= 0.85) & (d.tm_VCR_donor >= 0.70))
    s = d[gate].copy()
    print(f"survivors of all four gates: {len(s)} / {len(d)}")
    if len(s) < 5:
        raise SystemExit(f"only {len(s)} survivors — investigate before shipping, do not soften")

    work = Path(tempfile.mkdtemp(prefix="sel_"))
    cents = []
    for f in s["file"]:
        cents.append(rna_frame_protein_centroid(Path(f), a.ref, work))
    C = np.array(cents)
    s["cx"], s["cy"], s["cz"] = C[:, 0], C[:, 1], C[:, 2]

    # cluster docking modes: greedy, 15 A radius in the RNA frame
    order = s.sort_values("obed_rna_tm", ascending=False).index.tolist()
    mode = {}
    centres = []
    for idx in order:
        v = np.array([s.at[idx, "cx"], s.at[idx, "cy"], s.at[idx, "cz"]])
        hit = next((k for k, c in enumerate(centres) if np.linalg.norm(v - c) < 15.0), None)
        if hit is None:
            centres.append(v); hit = len(centres) - 1
        mode[idx] = hit
    s["mode"] = pd.Series(mode)
    print(f"docking modes found: {s['mode'].nunique()}  sizes {s['mode'].value_counts().to_dict()}")

    # composite: RNA fidelity primary, readout strength as the tiebreak
    s["score"] = s.obed_rna_tm + 0.01 * s.readout_hoog_polar.clip(upper=6)
    picks = []
    for m in s.sort_values("score", ascending=False)["mode"].drop_duplicates():
        picks.append(s[s["mode"] == m].nlargest(1, "score").index[0])
        if len(picks) == 5:
            break
    # if fewer modes than slots, fill with the next best overall
    for idx in s.sort_values("score", ascending=False).index:
        if len(picks) == 5:
            break
        if idx not in picks:
            picks.append(idx)
    expert = s.loc[picks].sort_values("score", ascending=False)

    a.out.mkdir(parents=True, exist_ok=True)
    stage(base, a.out / "base", "BASE",
          "# BASE — frozen automated policy\n\n"
          "Standard calibrated_20260424 fleet arm (`core`: token-3D 4PLX + protein MSA + query-only "
          "RNA a3m), top 5 by global pLDDT. No biological gate was applied. This is the honest "
          "baseline the EXPERT bundle is measured against, and the cross-check on the template arm.\n")
    stage(expert, a.out / "expert", "EXPERT",
          "# EXPERT — gated on physical and biological admissibility, hedged across docking modes\n\n"
          "Gates (all measured on these coordinates): C+.G-C formed by DSSR annotation and no "
          "impostor pair to C.C38; at least one polar protein contact to a BASE atom of the "
          "Hoogsteen readout face B.U7-U16; no RNA base within 6 A of the NPPF catalytic pocket; "
          "MTD TM >= 0.85 and VCR TM >= 0.70 against their own donor crystals.\n\n"
          "Ranked by RNA obedience to the 4PLX template, NOT by confidence -- confidence is measured "
          "to be blind to the identity element (r <= 0.11 on every channel). One slot per docking "
          "mode, because the docking register is a named fold-uncertainty axis that no experiment "
          "resolves.\n")
    s.to_csv(ROOT / "analysis" / "survivors.tsv", sep="\t", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
