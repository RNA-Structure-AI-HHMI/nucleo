#!/usr/bin/env python3
"""Select the R2429 top-5.

The standard free-protected recipe (3 free-pool confidence picks + 2 template-arm obedience picks)
is WRONG for this target and must not be applied blindly. Measured on our pool:

    template cells (A2/A4)   90/90 under 5 A core RMSD, median ~2.6 A
    free cells (A1/A3/A3w)    0/135, median 31-40 A

Reserving 3 of 5 slots for free-pool picks would ship three ~35 A models. The skill states the
free-protected no-harm record is "an EMPIRICAL 0/60 result, NOT a structural guarantee"; this is a
case where it fails, because with MSA off the free cells have no information for a 345-nt permuted
construct. So selection is TEMPLATE-ARM ONLY, and free picks are excluded by an explicit gate rather
than by omission.

What to select ON: the 260-nt templated core is effectively solved and near-invariant across the
template pool, so core RMSD barely discriminates. The genuine fold-uncertainty axis is the 85
untemplated nt -- above all the 41-nt exon (T189-229), whose placement 9KGG cannot constrain
(9KGG is the POST-splicing product; the precursor P1 that would dock the exon is absent, and forms
in 0/225 of our models). Therefore: pin the core, HEDGE THE EXON.

Procedure:
  1. keep template-arm predictions only, drop clashes
  2. quality gate: core RMSD, designed-arm pairs (the discriminating half of the terminal helix --
     9KGG templates the P6a half for free, so gating on all 19 cannot discriminate)
  3. superpose each model's CORE onto 9KGG, then describe the exon in that common frame
  4. cluster on exon conformation; take the best-quality representative per cluster

Usage: python3 scripts/select_top5.py --out picks/expert
"""
import argparse
import csv
import glob
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import gemmi
import numpy as np

HERE = Path(__file__).parent
SEQ = (HERE.parent / "R2429.fasta").read_text().split("\n")[1].strip()
CIF9 = HERE.parent / "templates" / "cif" / "9KGG.cif"
DSSR = "x3dna-dssr"

BLOCKS = [(22, 188, 101), (230, 322, 3)]      # construct -> 9KGG, exact 1:1
EXON = (189, 229)
ARM = [(13 + i, 331 - i) for i in range(9)]   # designed homology arm: the discriminating gate


def load_9kgg():
    st = gemmi.read_structure(str(CIF9)); st.setup_entities()
    out = {}
    for ch in st[0]:
        for r in ch:
            if r.name.strip() in ("A", "C", "G", "U"):
                a = r.find_atom("C1'", "*")
                if a:
                    out[r.seqid.num] = np.array([a.pos.x, a.pos.y, a.pos.z])
    return out


def load_c1(p):
    st = gemmi.read_structure(str(p)); st.setup_entities()
    out = {}
    for ch in st[0]:
        for r in ch:
            if r.name.strip() in ("A", "C", "G", "U"):
                a = r.find_atom("C1'", "*")
                if a:
                    out[r.seqid.num] = np.array([a.pos.x, a.pos.y, a.pos.z])
    return out


def kabsch(P, Q):
    """Return (R, t) mapping P onto Q, plus rmsd."""
    Pm, Qm = P.mean(0), Q.mean(0)
    Pc, Qc = P - Pm, Q - Qm
    V, S, Wt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(V @ Wt))
    R = V @ np.diag([1, 1, d]) @ Wt
    rmsd = float(np.sqrt((((Pc @ R) - Qc) ** 2).sum() / len(P)))
    return R, Pm, Qm, rmsd


def dssr_bp(path):
    path = Path(path).resolve()
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "o.json"
        subprocess.run([DSSR, f"-i={path}", f"-o={out}", "--json"],
                       capture_output=True, text=True, cwd=td)
        if not out.exists():
            return None
        data = json.loads(out.read_text())
    rx = re.compile(r"(\d+)\s*$")
    s = set()
    for p in data.get("pairs") or []:
        mi, mj = rx.search(p.get("nt1", "")), rx.search(p.get("nt2", ""))
        if mi and mj:
            i, j = int(mi.group(1)), int(mj.group(1))
            s.add((min(i, j), max(i, j)))
    return s


RE0512 = "calibrated_20260424_re0512"   # the BASE-eligible fleet


def cell_fleet(cell):
    """strict_diverse cells are prefixed sd_; everything else is the re0512 fleet."""
    return "strict_diverse" if cell.startswith("sd_") else RE0512


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", nargs="+", required=True,
                    help="pool dirs to draw from")
    ap.add_argument("--out", default="picks/expert")
    ap.add_argument("--eligible", default="research/eligible_cells.json",
                    help="measured per-cell eligibility (median core RMSD < 5 A gate)")
    ap.add_argument("--base-only", action="store_true",
                    help="restrict to the re0512 fleet (the DASLAB_HHMI_BASE constraint)")
    ap.add_argument("--max-fleet", type=int, default=0,
                    help="cap picks per fleet for cross-fleet diversity (0 = no cap)")
    ap.add_argument("--max-core", type=float, default=4.5)
    ap.add_argument("--min-arm", type=int, default=6, help="designed-arm pairs required (of 9)")
    ap.add_argument("--k", type=int, default=5)
    a = ap.parse_args()

    elig = json.loads(Path(a.eligible).read_text())      # "<pool>/<cell>" -> {eligible, fleet, ...}
    kgg = load_9kgg()
    ref = {}
    for c_lo, c_hi, k_lo in BLOCKS:
        for off in range(c_hi - c_lo + 1):
            if k_lo + off in kgg:
                ref[c_lo + off] = kgg[k_lo + off]
    core_ids = sorted(ref)
    print(f"9KGG core correspondence: {len(core_ids)} residues")

    # eligibility is the MEASURED gate (median core RMSD < 5 A per cell), NOT a name pattern.
    # This admits MSA-rescued no-template cells (A1/A3_wildcard msaon reach ~3.7 A) and rejects the
    # ones MSA does NOT rescue (A3_rnaonly msaon 16.9 A) and the diluted multi-template cells.
    cands = []
    for pool in a.pools:
        pname = Path(pool).name
        for f in sorted(glob.glob(f"{pool}/**/*.cif", recursive=True)):
            if "fleet_top" in f:
                continue
            cell = Path(f).relative_to(pool).parts[0]
            key = f"{pname}/{cell}"
            e = elig.get(key)
            if not e or not e["eligible"]:
                continue
            if a.base_only and cell_fleet(cell) != RE0512:
                continue
            conf = Path(f).parent / re.sub(r"_sample_(\d+)\.cif$", r"_summary_confidence_sample_\1.json",
                                           Path(f).name)
            if not conf.exists():
                continue
            cands.append((f, pool, cell, json.loads(conf.read_text())))
    print(f"candidates from eligible cells{' (re0512 only)' if a.base_only else ''}: {len(cands)}")

    rows = []
    for f, pool, cell, conf in cands:
        if conf.get("has_clash"):
            continue
        c1 = load_c1(f)
        common = [i for i in core_ids if i in c1]
        if len(common) < 200:
            continue
        P = np.array([c1[i] for i in common]); Q = np.array([ref[i] for i in common])
        R, Pm, Qm, rmsd = kabsch(P, Q)
        if rmsd > a.max_core:
            continue
        ex = [i for i in range(EXON[0], EXON[1] + 1) if i in c1]
        if len(ex) < 35:
            continue
        exon_xyz = ((np.array([c1[i] for i in ex]) - Pm) @ R) + Qm   # exon in 9KGG frame
        rows.append({"file": f, "pool": Path(pool).name, "cell": cell, "fleet": cell_fleet(cell),
                     "core": rmsd, "plddt": conf["plddt"], "ptm": conf["ptm"], "gpde": conf["gpde"],
                     "rscore": conf["ranking_score"], "exon": exon_xyz, "exon_ids": ex})
    print(f"after clash/core<={a.max_core}A/exon-completeness filters: {len(rows)}")

    # pLDDT/pTM are NOT comparable ACROSS checkpoints (strict_diverse's confidence heads are
    # calibrated differently: its q-range 0.28-0.49 vs re0512's 0.80-1.09 -- non-overlapping, so a
    # global quality sort silently drops EVERY strict_diverse model). Rank quality WITHIN fleet, and
    # build the shortlist PER FLEET, so both fleets reach the exon-diversity stage. Cross-fleet
    # ordering is then done by exon geometry (fleet-neutral), never by raw confidence.
    for r in rows:
        r["q"] = (r["plddt"] / 100.0) + r["ptm"] - 0.15 * r["core"]
    short = []
    for fl in sorted(set(r["fleet"] for r in rows)):
        fr = sorted([r for r in rows if r["fleet"] == fl], key=lambda r: -r["q"])
        short += fr[:40]
        print(f"  shortlist: {min(40, len(fr))} from {fl} (of {len(fr)} eligible)")
    short.sort(key=lambda r: -r["q"])   # within-fleet q is comparable; used only as a tiebreak seed
    print(f"running DSSR designed-arm gate on top {len(short)} by quality ...")
    kept = []
    for r in short:
        bp = dssr_bp(r["file"])
        if bp is None:
            continue
        r["arm"] = sum(1 for i, j in ARM if (min(i, j), max(i, j)) in bp)
        if r["arm"] >= a.min_arm:
            kept.append(r)
    print(f"passed designed-arm gate (>={a.min_arm}/9): {len(kept)}/{len(short)}")
    if not kept:
        raise SystemExit("no candidate passed the gate")

    # cluster on exon conformation in the common 9KGG core frame
    ids = set(kept[0]["exon_ids"])
    for r in kept:
        ids &= set(r["exon_ids"])
    ids = sorted(ids)
    X = np.array([[r["exon"][r["exon_ids"].index(i)] for i in ids] for r in kept])
    n = len(kept)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = np.sqrt(((X[i] - X[j]) ** 2).sum(-1).mean())
    print(f"exon-conformation spread (RMSD in the 9KGG core frame): "
          f"min {D[D>0].min():.1f} A, median {np.median(D[D>0]):.1f} A, max {D.max():.1f} A")

    # greedy max-min exon diversity, seeded by the best-quality model, with an optional per-fleet
    # cap so the SRV bundle spans BOTH fleets (re0512 + strict_diverse) rather than filling with one.
    order = sorted(range(n), key=lambda i: -kept[i]["q"])
    picked = [order[0]]
    fleet_count = {kept[order[0]]["fleet"]: 1}
    while len(picked) < min(a.k, n):
        best, bestd = None, -1
        for i in order:
            if i in picked:
                continue
            fl = kept[i]["fleet"]
            if a.max_fleet and fleet_count.get(fl, 0) >= a.max_fleet:
                continue
            d = min(D[i, j] for j in picked)
            if d > bestd:
                best, bestd = i, d
        if best is None:              # cap left nothing; relax it for the last slot(s)
            for i in order:
                if i in picked:
                    continue
                d = min(D[i, j] for j in picked)
                if d > bestd:
                    best, bestd = i, d
        picked.append(best)
        fleet_count[kept[best]["fleet"]] = fleet_count.get(kept[best]["fleet"], 0) + 1

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    man = []
    print(f"\n{'rank':<5}{'core':>7}{'arm':>5}{'plddt':>8}{'ptm':>7}{'exonD':>8}  cell / pool")
    for rank, i in enumerate(picked, 1):
        r = kept[i]
        d = min([D[i, j] for j in picked if j != i], default=0.0)
        dst = out / f"rank_{rank:02d}.pdb"
        src = Path(r["file"]).with_suffix(".pdb")
        dst.write_bytes(src.read_bytes())
        man.append({"rank": rank, "source": r["file"], "pool": r["pool"], "cell": r["cell"], "fleet": r["fleet"],
                    "core_rmsd_9kgg": round(r["core"], 3), "designed_arm_pairs": r["arm"],
                    "plddt": round(r["plddt"], 2), "ptm": round(r["ptm"], 4),
                    "gpde": round(r["gpde"], 4), "ranking_score": round(r["rscore"], 4),
                    "exon_min_dist_to_other_picks": round(float(d), 2)})
        print(f"{rank:<5}{r['core']:>7.2f}{r['arm']:>3}/9{r['plddt']:>8.1f}{r['ptm']:>7.3f}"
              f"{d:>8.1f}  {r['cell']} / {r['pool']}")

    with (out / "manifest.tsv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(man[0].keys()), delimiter="\t")
        w.writeheader(); w.writerows(man)
    print(f"\nwrote {out}/rank_01..{len(picked):02d}.pdb + manifest.tsv")
    print("NB models are RAW; OpenMM relax + stereochem QC still required before submission.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
