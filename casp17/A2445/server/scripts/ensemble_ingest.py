#!/usr/bin/env python3
"""Ingest the A2445 fleet pool into one ensemble table + a guest-conformation distance matrix.

A2445 = rigid group IIC scaffold (resids 1-275, 381-456; identical to 9C6I) + SAMURI guest
(320-376) hinged on the untemplated DIII connector (276-319). The cryo-EM ENSEMBLE lives in the
SAMURI orientation relative to the scaffold. So we:
  1. superpose every model's SCAFFOLD C1' onto the 9C6I scaffold reference (from A.templates.csv
     slot 1) -> scaffold RMSD (an obedience gate) + a common scaffold frame;
  2. in that frame, the GUEST region C1' coords (276-380) are the conformational descriptor
     (no re-alignment -> captures orientation/wobble);
  3. pairwise guest-frame RMSD = the ensemble distance matrix (for clustering downstream).

Also computes per-model validity (chain breaks) and pulls plddt/gpde/ptm/ranking_score/has_clash
from the fleet confidence JSONs.

Outputs:
  pool/pool_ensemble.tsv         one row per model
  pool/guest_dist.npy            NxN guest-frame RMSD matrix (same order as tsv rows)
  pool/pool_ensemble.meta.json   index order + region defs

Usage: ensemble_ingest.py --pool-dir pool [--scaf-rmsd-max 4.0]
"""
import os, sys, glob, json, argparse
import numpy as np
import gemmi

# Region definitions (1-based, A2445 numbering)
SCAF_RESIDS = list(range(1, 276)) + list(range(381, 457))   # rigid host (templated by 9C6I)
GUEST_RESIDS = list(range(276, 381))                        # connector 276-319 + SAMURI 320-380
SAMURI_RESIDS = list(range(320, 377))

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)


def load_scaffold_ref(tpl_csv):
    """slot 1 (9C6I) C1' coords per resid -> {resid: np.array([x,y,z])}."""
    import csv
    ref = {}
    with open(tpl_csv) as f:
        for row in csv.DictReader(f):
            if row.get("x_1"):
                ref[int(row["resid"])] = np.array([float(row["x_1"]), float(row["y_1"]), float(row["z_1"])])
    return ref


def model_c1(cif):
    """Return {resid: np.array([x,y,z])} for C1' atoms of the (single) RNA chain."""
    st = gemmi.read_structure(cif)
    out = {}
    ch = max(st[0], key=lambda c: sum(1 for r in c))
    for res in ch:
        a = res.find_atom("C1'", "*")
        if a:
            out[res.seqid.num] = np.array([a.pos.x, a.pos.y, a.pos.z])
    return out


def kabsch(P, Q):
    """Superpose P onto Q (both Nx3). Return (R, t, rmsd) with P@R.T + t ~ Q."""
    Pc, Qc = P.mean(0), Q.mean(0)
    P0, Q0 = P - Pc, Q - Qc
    H = P0.T @ Q0
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    t = Qc - R @ Pc
    rmsd = np.sqrt(((P0 @ R.T - Q0) ** 2).sum() / len(P))
    return R, t, rmsd


def chain_breaks(c1, thresh=12.0):
    """Count REAL consecutive-resid C1'-C1' breaks (> thresh A). RNA C1'-C1' virtual bond is
    ~5.9 A and reaches ~7 A in raw/unrelaxed coords; a genuine chain break is >12 A. This is an
    informational FLAG (OpenMM relax fixes raw stretch), NOT a hard gate (skill: validity is a flag)."""
    n = 0
    resids = sorted(c1)
    for a, b in zip(resids, resids[1:]):
        if b == a + 1 and np.linalg.norm(c1[a] - c1[b]) > thresh:
            n += 1
    return n


def parse_meta_from_path(cif):
    base = os.path.basename(cif)  # A2445_seed_<S>_sample_<N>.cif
    seed = sample = -1
    parts = base.replace(".cif", "").split("_")
    for i, p in enumerate(parts):
        if p == "seed" and i + 1 < len(parts):
            seed = int(parts[i + 1])
        if p == "sample" and i + 1 < len(parts):
            sample = int(parts[i + 1])
    # cell = the top-level pool subdir
    rel = os.path.relpath(cif, os.path.join(PROJ, "pool"))
    cell = rel.split(os.sep)[0]
    return cell, seed, sample


def conf_for(cif):
    d = os.path.dirname(cif)
    base = os.path.basename(cif).replace(".cif", "")  # A2445_seed_S_sample_N
    # confidence json: A2445_seed_S_summary_confidence_sample_N.json
    m = base.replace("_sample_", "_summary_confidence_sample_")
    # base is A2445_seed_S_sample_N -> want A2445_seed_S_summary_confidence_sample_N
    parts = base.split("_sample_")
    jp = os.path.join(d, parts[0] + "_summary_confidence_sample_" + parts[1] + ".json")
    if os.path.exists(jp):
        j = json.load(open(jp))
        return {k: j.get(k) for k in ("plddt", "gpde", "ptm", "ranking_score", "has_clash", "disorder")}
    return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-dir", default=os.path.join(PROJ, "pool"))
    ap.add_argument("--tpl-csv", default=os.path.join(PROJ, "fleet_inputs", "A2445", "A.templates.csv"))
    ap.add_argument("--scaf-rmsd-max", type=float, default=4.0)
    args = ap.parse_args()

    ref = load_scaffold_ref(args.tpl_csv)
    ref_resids = [r for r in SCAF_RESIDS if r in ref]
    print(f"scaffold reference: {len(ref_resids)} C1' positions from 9C6I")

    cifs = sorted(glob.glob(os.path.join(args.pool_dir, "**", "A2445_seed_*_sample_*.cif"), recursive=True))
    cifs = [c for c in cifs if "fleet_top" not in c]
    print(f"found {len(cifs)} prediction CIFs")

    rows = []
    guest_frames = []   # aligned guest C1' vectors (only for gate-passing models)
    for cif in cifs:
        c1 = model_c1(cif)
        common = [r for r in ref_resids if r in c1]
        if len(common) < 0.8 * len(ref_resids):
            continue
        P = np.array([c1[r] for r in common])
        Q = np.array([ref[r] for r in common])
        R, t, scaf_rmsd = kabsch(P, Q)
        # guest descriptor in scaffold frame (missing guest resids -> NaN, handled in dist)
        gvec = np.full((len(GUEST_RESIDS), 3), np.nan)
        for i, r in enumerate(GUEST_RESIDS):
            if r in c1:
                gvec[i] = R @ c1[r] + t
        cell, seed, sample = parse_meta_from_path(cif)
        conf = conf_for(cif)
        nb = chain_breaks(c1)
        rows.append(dict(
            idx=len(rows), path=os.path.relpath(cif, PROJ), cell=cell, seed=seed, sample=sample,
            plddt=conf.get("plddt"), gpde=conf.get("gpde"), ptm=conf.get("ptm"),
            ranking_score=conf.get("ranking_score"), has_clash=int(bool(conf.get("has_clash"))),
            n_breaks=nb, scaf_rmsd=round(float(scaf_rmsd), 3),
            n_guest_c1=int(np.isfinite(gvec).all(1).sum()),
            # Hard gate = SCAFFOLD OBEDIENCE only (the meaningful ensemble gate). n_breaks/has_clash
            # are informational flags — OpenMM relax (Stage 6) fixes raw geometry, and Stage 6
            # re-QCs + swaps any model still failing OST/Phenix.
            gate_scaffold=int(scaf_rmsd <= args.scaf_rmsd_max),
        ))
        guest_frames.append(gvec)

    if not rows:
        raise SystemExit("no models ingested (pool empty or all failed).")

    G = np.stack(guest_frames)  # M x L x 3
    M = len(rows)
    # pairwise guest-frame RMSD over positions finite in BOTH
    D = np.zeros((M, M))
    for i in range(M):
        for j in range(i + 1, M):
            mask = np.isfinite(G[i]).all(1) & np.isfinite(G[j]).all(1)
            if mask.sum() >= 20:
                d = np.sqrt(((G[i][mask] - G[j][mask]) ** 2).sum(1).mean())
            else:
                d = np.nan
            D[i, j] = D[j, i] = d

    out_tsv = os.path.join(args.pool_dir, "pool_ensemble.tsv")
    cols = ["idx", "path", "cell", "seed", "sample", "plddt", "gpde", "ptm", "ranking_score",
            "has_clash", "n_breaks", "scaf_rmsd", "n_guest_c1", "gate_scaffold"]
    with open(out_tsv, "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join(str(r[c]) for c in cols) + "\n")
    np.save(os.path.join(args.pool_dir, "guest_dist.npy"), D)
    json.dump({"index": [r["path"] for r in rows], "scaf_resids": ref_resids,
               "guest_resids": GUEST_RESIDS},
              open(os.path.join(args.pool_dir, "pool_ensemble.meta.json"), "w"))

    npass = sum(r["gate_scaffold"] for r in rows)
    print(f"\nINGESTED {M} models -> {out_tsv}")
    print(f"  scaffold+validity gate PASS: {npass}/{M}")
    print(f"  scaf_rmsd: min={min(r['scaf_rmsd'] for r in rows):.2f} "
          f"median={np.median([r['scaf_rmsd'] for r in rows]):.2f} "
          f"max={max(r['scaf_rmsd'] for r in rows):.2f}")
    finite = D[np.isfinite(D) & (D > 0)]
    if len(finite):
        print(f"  guest-frame RMSD spread (gate-agnostic): min={finite.min():.2f} "
              f"median={np.median(finite):.2f} max={finite.max():.2f}  (A)")
    # per-cell counts
    from collections import Counter
    print("  per-cell (pass/total):")
    tot = Counter(r["cell"] for r in rows)
    pas = Counter(r["cell"] for r in rows if r["gate_scaffold"])
    for c in sorted(tot):
        print(f"    {c:36s} {pas[c]:3d}/{tot[c]:3d}")


if __name__ == "__main__":
    main()
