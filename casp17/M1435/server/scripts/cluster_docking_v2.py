#!/usr/bin/env python3
"""Cluster the thousands-scale v2 pool into DOCKING MODES, and pick a diverse top-5.

The RNA is template-fixed, so it is a COMMON FRAME across every prediction. Superpose
each prediction's RNA onto a reference (fast numpy Kabsch on the 60 C1' atoms), apply
that transform to the protein, and the protein's resulting interface position IS the
docking pose. Predictions whose interface lands in the same place are the same mode.

This is the coarse, robust descriptor the v1 fine fingerprint lacked (v1 over-fragmented
into ~60 singletons on 130 preds). On thousands of predictions the modes have real
density, so DBSCAN on the 3D interface centroid recovers them cleanly.

Selection = DIVERSE COVER: the best-confidence representative of each of the most-
supported modes (population x confidence), so the 5-model bundle spans the docking
landscape the blind target leaves open, rather than committing to one pose.

Usage:
  python3 cluster_docking_v2.py --scored scored.tsv --pool-root <dir> --ref templates/src/M1435_rna_4plx.pdb \
      --out research/modes [--jobs 16]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gemmi
import numpy as np

RNA_SET = {"A", "C", "G", "U"}
IFACE_CUT = 10.0  # A: protein CA within this of any RNA C1' counts as interface


def rna_c1(st) -> dict:
    out = {}
    for ch in st[0]:
        names = {r.name for r in ch}
        if names and names <= RNA_SET and len(names) <= 4:
            for r in ch:
                a = r.find_atom("C1'", "*")
                if a:
                    out[(ch.name, r.seqid.num)] = np.array([a.pos.x, a.pos.y, a.pos.z])
    return out


def prot_ca(st):
    out = {}
    for ch in st[0]:
        names = {r.name for r in ch}
        if names and names <= RNA_SET and len(names) <= 4:
            continue
        for r in ch:
            a = r.find_atom("CA", "*")
            if a:
                out[r.seqid.num] = np.array([a.pos.x, a.pos.y, a.pos.z])
    return out


def kabsch(P, Q):
    """Rotation+translation mapping P onto Q (both (n,3), paired)."""
    Pc, Qc = P.mean(0), Q.mean(0)
    H = (P - Pc).T @ (Q - Qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, Qc - R @ Pc


_REF = {}


def _init(ref_path):
    st = gemmi.read_structure(ref_path); st.setup_entities()
    _REF["c1"] = rna_c1(st)


def descriptor(args_tuple):
    """Return (file, docking_descriptor(6), ka1_frac, mtd_frac, n_iface) or None.

    The descriptor clustered on is the STRUCTURED-PROTEIN CENTROID in the RNA frame
    (where the ~460-residue folded body sits relative to the fixed RNA -> which side
    the protein docks; the discriminating global signal) concatenated with the
    INTERFACE centroid (which RNA face it touches; finer). The interface centroid
    alone collapses to one cluster because it is pinned near the RNA by construction;
    the body centroid spreads over the docking sphere and separates the modes.
    """
    cif_str, pool_str = args_tuple
    try:
        st = gemmi.read_structure(cif_str); st.setup_entities()
        st.remove_alternative_conformations(); st.remove_hydrogens(); st.remove_waters()
    except Exception:
        return None
    c1 = rna_c1(st); ca = prot_ca(st)
    ref = _REF["c1"]
    common = [k for k in c1 if k in ref]
    if len(common) < 20 or not ca:
        return None
    P = np.array([c1[k] for k in common]); Q = np.array([ref[k] for k in common])
    R, t = kabsch(P, Q)
    refpts = np.array(list(ref.values()))
    body, iface_ca, ka1, mtd = [], [], 0, 0
    for resid, xyz in ca.items():
        x = R @ xyz + t
        # structured core only (exclude the 411-508 IDR, which is floppy noise)
        if (1 <= resid <= 410) or (509 <= resid <= 562):
            body.append(x)
        if np.linalg.norm(refpts - x, axis=1).min() <= IFACE_CUT:
            iface_ca.append(x)
            if 310 <= resid <= 410 or 509 <= resid <= 562:
                ka1 += 1
            elif 1 <= resid <= 291:
                mtd += 1
    if not iface_ca or not body:
        return None
    body_cen = np.mean(body, axis=0)
    iface_cen = np.mean(iface_ca, axis=0)
    n = len(iface_ca)
    rel = str(Path(cif_str).relative_to(pool_str))
    return (rel, np.concatenate([body_cen, iface_cen]).tolist(), ka1 / n, mtd / n, n)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", type=Path, required=True)
    ap.add_argument("--pool-root", type=Path, required=True)
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--eps", type=float, default=9.0)
    ap.add_argument("--min-samples", type=int, default=15)
    ap.add_argument("--kmeans", type=int, default=0,
                    help="if >0, KMeans-partition the continuum into K bins (for selection) "
                         "instead of DBSCAN (descriptive)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    scored = {r["file"]: r for r in csv.DictReader(args.scored.open(), delimiter="\t")}
    gated = [f for f, r in scored.items() if r["gate_pass"] == "1"]
    print(f"{len(gated)} gate-passing predictions to cluster")

    work = [(str(args.pool_root / f), str(args.pool_root)) for f in gated]
    desc = []
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=_init,
                             initargs=(str(args.ref),)) as ex:
        for r in ex.map(descriptor, work, chunksize=8):
            if r is not None:
                desc.append(r)
    print(f"{len(desc)} with a usable interface descriptor")
    if not desc:
        return 1
    X = np.array([d[1] for d in desc])

    if args.kmeans:
        # Forced spatial partition of the docking CONTINUUM into K bins. Use this
        # for SELECTION (guarantees geometric spread) when DBSCAN shows the landscape
        # is continuous rather than a set of gap-separated modes. Cluster on the body
        # centroid (first 3 dims) only, so bins reflect where the protein body sits.
        from sklearn.cluster import KMeans
        lab = KMeans(n_clusters=args.kmeans, n_init=10, random_state=0).fit_predict(X[:, :3])
        method = f"KMeans k={args.kmeans} (continuum partition, for selection)"
    else:
        try:
            from sklearn.cluster import DBSCAN
            lab = DBSCAN(eps=args.eps, min_samples=args.min_samples).fit_predict(X)
        except Exception as e:
            print(f"sklearn unavailable ({e}); greedy radius clustering")
            lab = -np.ones(len(X), int); nxt = 0
            for i in range(len(X)):
                if lab[i] != -1:
                    continue
                near = np.where(np.linalg.norm(X - X[i], axis=1) <= args.eps)[0]
                if len(near) >= args.min_samples:
                    lab[near] = nxt; nxt += 1
        method = f"DBSCAN eps={args.eps} min={args.min_samples} (descriptive)"

    from collections import defaultdict
    modes = defaultdict(list)
    for d, l in zip(desc, lab):
        modes[int(l)].append(d)
    arm_of = lambda f: re.sub(r"_s(g)?\d+$", "", re.sub(r"^M1435_(v2_|grid_)?", "", f.split("/")[0]))

    rows = []
    print(f"\n{len([m for m in modes if m>=0])} docking modes [{method}]; "
          f"{len(modes.get(-1,[]))} noise:")
    for l, members in sorted(modes.items(), key=lambda kv: -len(kv[1])):
        if l < 0:
            continue
        files = [m[0] for m in members]
        confs = [float(scored[f]["iface_iptm"]) for f in files if scored[f]["iface_iptm"]]
        ka1 = np.mean([m[2] for m in members]); mtd = np.mean([m[3] for m in members])
        arms = {}
        for f in files:
            arms[arm_of(f)] = arms.get(arm_of(f), 0) + 1
        best = max(files, key=lambda f: float(scored[f]["iface_iptm"] or -1))
        rows.append({"mode": l, "n": len(members), "mean_iptm": round(np.mean(confs), 3) if confs else None,
                     "max_iptm": round(max(confs), 3) if confs else None,
                     "ka1_frac": round(ka1, 2), "mtd_frac": round(mtd, 2),
                     "top_arms": dict(sorted(arms.items(), key=lambda x: -x[1])[:4]),
                     "rep": best})
        print(f"  mode {l:2d}: n={len(members):4d} mean_iptm={rows[-1]['mean_iptm']} "
              f"max={rows[-1]['max_iptm']} KA1={ka1:.0%} MTD={mtd:.0%} arms={rows[-1]['top_arms']}")
    (args.out / "modes.json").write_text(json.dumps(rows, indent=2) + "\n")
    # per-file mode label (for the selector)
    with (args.out / "file2mode.tsv").open("w") as f:
        f.write("file\tmode\tbody_x\tbody_y\tbody_z\n")
        for d, l in zip(desc, lab):
            b = d[1][:3]
            f.write(f"{d[0]}\t{int(l)}\t{b[0]:.2f}\t{b[1]:.2f}\t{b[2]:.2f}\n")
    print(f"\nwrote {args.out/'modes.json'} + file2mode.tsv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
