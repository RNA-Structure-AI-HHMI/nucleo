#!/usr/bin/env python3
"""Assemble R2453 bundle v5 and restore pLDDT into the B-factor column.

v5 = v4 with slot3 (regA, extruded G16, ZERO core C2'-endo) replaced by the ITT conformation-2
model (4 core C2'-endo: G3 G10 G15 G22). Every model in v5 then carries at least one C2'-endo
core guanine.

THREE of v4's five models ship with a UNIFORM B-factor of 0.00 (slot2, slot3, slot5). CASP
rejects uniform B, and OpenMM relax is what strips it -- the raw predictions carry real pLDDT
(63.8-93.3). This script restores it by locating each model's source prediction across the pools
by C1' RMSD and transferring pLDDT per (resid, atom name), then REFUSES to write any model whose
B column is still uniform.

Usage: python scripts/build_bundle_v5.py
"""
from __future__ import annotations
import json, shutil, sys
from pathlib import Path
import numpy as np
import gemmi

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "scripts"))

NEW = PROJ / "itt/v02/candidates/relaxed/cand3_step_009.refined.cif"
NEW_RAW = (PROJ / "pool/itt_v02/step_009/R2453_pucker_none/seed_202/predictions"
                 "/R2453_pucker_none_seed_202_sample_0.cif")
KEEP = ["slot1_regA_rim", "slot2_regA_ITTcap", "slot4_regB", "slot5_regC15_synG16"]
NEWNAME = "slot3_regA_conf2_C2endo"


def c1(st):
    return np.array([[a.pos.x, a.pos.y, a.pos.z] for r in st[0][0] for a in r
                     if a.name.strip() == "C1'"])


def rmsd(P, Q):
    if P.shape != Q.shape:
        return 1e9
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    return float(np.sqrt((((P - pc) @ R - (Q - qc)) ** 2).sum(1).mean()))


def bfacs(st):
    """{(resid, atom): b} for a structure with real pLDDT"""
    return {(r.seqid.num, a.name.strip()): a.b_iso for r in st[0][0] for a in r}


def find_source(model_path, pools):
    """the raw prediction this model was relaxed from, by C1' RMSD"""
    tgt = c1(gemmi.read_structure(str(model_path)))
    best = (1e9, None)
    for p in pools:
        for f in p.rglob("*_sample_*.cif"):
            try:
                st = gemmi.read_structure(str(f)); st.setup_entities()
                b = [a.b_iso for r in st[0][0] for a in r]
                if len(set(b)) < 2:              # source must itself carry pLDDT
                    continue
                d = rmsd(tgt, c1(st))
            except Exception:
                continue
            if d < best[0]:
                best = (d, f)
    return best


def restore(model_path, src_path, out_path):
    st = gemmi.read_structure(str(model_path)); st.setup_entities()
    src = gemmi.read_structure(str(src_path)); src.setup_entities()
    B = bfacs(src)
    per_res = {}
    for (rid, _), v in B.items():
        per_res.setdefault(rid, []).append(v)
    per_res = {k: float(np.mean(v)) for k, v in per_res.items()}
    miss = 0
    for r in st[0][0]:
        for a in r:
            k = (r.seqid.num, a.name.strip())
            if k in B:
                a.b_iso = B[k]
            else:
                a.b_iso = per_res.get(r.seqid.num, 50.0); miss += 1
    st.setup_entities()
    st.write_pdb(str(out_path))
    return miss


def uniform(p):
    st = gemmi.read_structure(str(p)); st.setup_entities()
    b = [a.b_iso for r in st[0][0] for a in r]
    return len(set(np.round(b, 3))) < 2, min(b), max(b)


def main():
    v4 = PROJ / "R2453_bundle_v4"
    v5 = PROJ / "R2453_bundle_v5"; v5.mkdir(exist_ok=True)
    pools = [p for p in (PROJ / "pool").iterdir() if p.is_dir()]

    plan = [(v4 / f"{k}.pdb", v5 / f"{k}.pdb") for k in KEEP]
    plan.append((NEW, v5 / f"{NEWNAME}.pdb"))

    print(f"{'model':>28} {'B before':>18}  action")
    for src, dst in plan:
        uni, lo, hi = uniform(src)
        if not uni:
            shutil.copy(src, dst)
            print(f"{dst.stem:>28} {f'{lo:.1f}-{hi:.1f}':>18}  copied, pLDDT already present")
            continue
        if src == NEW:
            s, d = NEW_RAW, 0.0
        else:
            d, s = find_source(src, pools)
        if s is None:
            raise SystemExit(f"no pLDDT source found for {src.name} -- refusing to ship uniform B")
        miss = restore(src, s, dst)
        u2, lo2, hi2 = uniform(dst)
        print(f"{dst.stem:>28} {f'{lo:.1f}-{hi:.1f}':>18}  restored from "
              f"{Path(s).name} (C1' RMSD {d:.2f} A){'' if not miss else f', {miss} atoms by residue mean'}"
              f"  -> {lo2:.1f}-{hi2:.1f}")
        if u2:
            raise SystemExit(f"{dst.name} still uniform after restore -- do not ship")

    print("\nfinal check: no model may have a uniform B column")
    for f in sorted(v5.glob("slot*.pdb")):
        u, lo, hi = uniform(f)
        print(f"   {f.stem:>28}  B {lo:.1f}-{hi:.1f}  {'FAIL uniform' if u else 'ok'}")
        if u:
            raise SystemExit("uniform B survived -- CASP would reject this")


if __name__ == "__main__":
    main()
