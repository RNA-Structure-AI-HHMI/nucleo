#!/usr/bin/env python3
"""Quality-gated AHS top-5 selection for M1377 (conditioned full complex).

Pool = ITT mode {a,b} x MSA {off,on} (fleet_outputs_ahs_prod). Gates each pred,
then ranks survivors by the ITT confidence (gpde ascending = best; chain_pair_iptm
as the interface signal), and picks a diverse top-5.

GATES (per pred):
  - no backbone chain break (protein C-N / RNA O3'-P bond < 2.5 A)
  - C2 symmetric (protein A->B fit ~180 deg AND arm1->arm2 dock-sym <= SYM_MAX)
  - ANCHOR satisfied: cognate U67->A:Cys137 AND U204->B:Cys137 min heavy-atom
    distance <= --anchor-max (start TIGHT 5 A; relax to 8 A if <5 survivors).

Reports gpde, chain_pair_iptm, pLDDT, anchors, dock_sym, breaks, variant/msa/seed.
RBD/HBD TM (vs 2VPF/1VGH) computed for survivors only (USalign). Needs gemmi +
scipy + USalign (env nucleo).
"""
from __future__ import annotations
import argparse, glob, json, os, re, shutil, subprocess, tempfile
import numpy as np
import gemmi
from scipy.spatial import cKDTree

PROJ = "projects/CAMPAIGN"
USALIGN = os.environ.get("USALIGN", "USalign")
BREAK_MAX = 2.5
SYM_MAX = 15.0
ANGLE_LO, ANGLE_HI = 165.0, 195.0
APT1, APT2 = (57, 79), (194, 216)


def kabsch(P, Q):
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    U, S, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, Q.mean(0) - R @ P.mean(0)


def heavy(res):
    return [np.array([a.pos.x, a.pos.y, a.pos.z]) for a in res if not a.element.is_hydrogen]


def geom(pdb):
    m = gemmi.read_structure(pdb)[0]
    bb, prot_ca, rna_c1, isp, res_heavy = {}, {}, {}, {}, {}
    for ch in m:
        p = bool(gemmi.find_tabulated_residue(ch[0].name) and gemmi.find_tabulated_residue(ch[0].name).is_amino_acid())
        isp[ch.name] = p
        for r in ch:
            d = {a.name: np.array([a.pos.x, a.pos.y, a.pos.z]) for a in r}
            bb.setdefault(ch.name, {})[r.seqid.num] = d
            res_heavy[(ch.name, r.seqid.num)] = heavy(r)
            if p and "CA" in d:
                prot_ca.setdefault(ch.name, {})[r.seqid.num] = d["CA"]
            if not p and "C1'" in d:
                rna_c1[r.seqid.num] = d["C1'"]
    # breaks
    breaks = 0
    for ch, rm in bb.items():
        ns = sorted(rm)
        for a, b in zip(ns, ns[1:]):
            if b != a + 1:
                continue
            k0, k1 = ("C", "N") if isp[ch] else ("O3'", "P")
            if k0 in rm[a] and k1 in rm[b] and np.linalg.norm(rm[a][k0] - rm[b][k1]) > BREAK_MAX:
                breaks += 1
    # symmetry
    chs = sorted(prot_ca)
    ds, ang = float("nan"), float("nan")
    if len(chs) >= 2:
        common = sorted(set(prot_ca[chs[0]]) & set(prot_ca[chs[1]]))
        P = np.array([prot_ca[chs[0]][r] for r in common]); Q = np.array([prot_ca[chs[1]][r] for r in common])
        R, t = kabsch(P, Q)
        ang = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
        k = min(APT1[1] - APT1[0], APT2[1] - APT2[0])
        p1 = [rna_c1[APT1[0] + j] for j in range(k + 1) if APT1[0] + j in rna_c1 and APT2[0] + j in rna_c1]
        p2 = [rna_c1[APT2[0] + j] for j in range(k + 1) if APT1[0] + j in rna_c1 and APT2[0] + j in rna_c1]
        if p1:
            p1, p2 = np.array(p1), np.array(p2)
            ds = float(np.sqrt((((R @ p1.T).T + t - p2) ** 2).sum(1).mean()))
    # anchors: cognate U67->A:137, U204->B:137 (min heavy-atom dist)
    def mind(nt, ch, res):
        a = res_heavy.get(("C", nt)); b = res_heavy.get((ch, res))
        if not a or not b:
            return float("nan")
        A, B = np.array(a), np.array(b)
        return float(np.linalg.norm(A[:, None] - B[None], axis=-1).min())
    anc = max(mind(67, chs[0], 137) if chs else float("nan"),
              mind(204, chs[1], 137) if len(chs) > 1 else float("nan"))
    return {"breaks": breaks, "dock_sym": ds, "angle": ang, "anchor": anc}


def tm(f1, f2, multimer):
    flags = ["-mm", "1", "-ter", "0"] if multimer else ["-ter", "2"]
    r = subprocess.run([USALIGN, f1, f2, *flags], capture_output=True, text=True)
    v = [float(l.split("=")[1].split("(")[0]) for l in r.stdout.splitlines()
         if l.startswith("TM-score=") and "normalized" in l]
    return float(np.mean(v)) if v else float("nan")


def win(src, chains, lo, hi, out, prot, shift=0):
    st = gemmi.read_structure(src); o = gemmi.Structure(); o.add_model(gemmi.Model("1"))
    for cn in chains:
        if cn not in {c.name for c in st[0]}:
            continue
        nc = gemmi.Chain("A" if (prot and cn == chains[0] and len(chains) == 1) else cn)
        for r in st[0][cn]:
            t = gemmi.find_tabulated_residue(r.name); ok = (t and t.is_amino_acid()) if prot else True
            if ok and lo <= r.seqid.num <= hi:
                r2 = r.clone(); r2.seqid.num = r.seqid.num + shift; nc.add_residue(r2)
        if len(nc):
            o[0].add_chain(nc)
    o.write_pdb(out)


def rbd_hbd_tm(pdb, td, i):
    a = f"{td}/rbd{i}.pdb"; win(pdb, ["A", "B"], 13, 107, a, True)
    ref = f"{td}/rbdref.pdb"
    if not os.path.exists(ref):
        win(f"{PROJ}/protein_refs/2VPF.cif", ["A", "B"], 13, 107, ref, True)
    rbd = tm(a, ref, True)
    h = f"{td}/hbd{i}.pdb"; win(pdb, ["A"], 111, 165, h, True, shift=-110)
    href = f"{td}/hbdref.pdb"
    if not os.path.exists(href):
        win(f"{PROJ}/protein_refs/1VGH.cif", ["A"], 1, 55, href, True)
    hbd = tm(h, href, False)
    return rbd, hbd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="fleet_outputs_ahs_prod")
    ap.add_argument("--anchor-max", type=float, default=5.0)
    ap.add_argument("--stage", default="submissions/ahs_staging")
    ap.add_argument("--max-per-seed", type=int, default=2)
    ap.add_argument("--min-a", type=int, default=1, help="at least this many mode-(a) in top-5")
    a = ap.parse_args()

    preds = sorted(glob.glob(f"{PROJ}/{a.pool}/*/*/*/predictions/*_sample_*.pdb"))
    rows = []
    for p in preds:
        mo = re.search(r"cond_([ab])(_msa)?/.*seed_(\d+).*sample_(\d+)\.pdb$", p)
        variant = ("a" if "/a_msa" in p else "b") if mo is None else mo.group(1)
        msa = "1" if "_msa1" in p else "0"
        sm = re.search(r"seed_(\d+).*sample_(\d+)\.pdb$", os.path.basename(p))
        seed, samp = (sm.group(1), sm.group(2)) if sm else ("?", "?")
        jf = p.replace("_sample_", "_summary_confidence_sample_").replace(".pdb", ".json")
        try:
            j = json.load(open(jf))
            plddt, gpde = float(j["plddt"]), float(j["gpde"])
            cpi = j.get("chain_pair_iptm")
            iptm = float(np.mean([v for row in cpi for v in row])) if isinstance(cpi, list) else float(j.get("iptm", "nan"))
        except Exception:
            plddt = gpde = iptm = float("nan")
        g = geom(p)
        rows.append({"variant": variant, "msa": msa, "seed": seed, "sample": samp,
                     "plddt": plddt, "gpde": gpde, "iptm": iptm, **g, "path": p})

    nb = sum(r["breaks"] > 0 for r in rows)
    print(f"pool={len(rows)}  chain_break={nb}  anchor_max={a.anchor_max} A")
    def passes(r):
        return (r["breaks"] == 0 and not np.isnan(r["dock_sym"]) and r["dock_sym"] <= SYM_MAX
                and ANGLE_LO <= r["angle"] <= ANGLE_HI and not np.isnan(r["anchor"])
                and r["anchor"] <= a.anchor_max)
    surv = [r for r in rows if passes(r)]
    surv.sort(key=lambda r: r["gpde"])  # lower gpde = better
    print(f"survivors (break-free + symmetric + anchor<= {a.anchor_max}): {len(surv)}")
    # dump all survivors (gpde order) for downstream diversity selection / swaps
    os.makedirs(f"{PROJ}/{a.stage}", exist_ok=True)
    with open(f"{PROJ}/{a.stage}/survivors.tsv", "w") as f:
        f.write("variant\tmsa\tseed\tsample\tgpde\tiptm\tdock_sym\tanchor\tpath\n")
        for r in surv:
            f.write(f"{r['variant']}\t{r['msa']}\t{r['seed']}\t{r['sample']}\t{r['gpde']:.3f}\t"
                    f"{r['iptm']:.3f}\t{r['dock_sym']:.2f}\t{r['anchor']:.2f}\t{r['path']}\n")
    by = {}
    for r in rows:
        by.setdefault(r["variant"], [0, 0]); by[r["variant"]][0] += 1; by[r["variant"]][1] += passes(r)
    print("per-variant pass:", {k: f"{v[1]}/{v[0]}" for k, v in by.items()})

    # pick top-5 by gpde with per-seed cap and >=min_a mode-(a)
    chosen, seedc = [], {}
    def take(pool):
        for r in pool:
            if r in chosen:
                continue
            if a.max_per_seed and seedc.get((r["variant"], r["seed"]), 0) >= a.max_per_seed:
                continue
            chosen.append(r); seedc[(r["variant"], r["seed"])] = seedc.get((r["variant"], r["seed"]), 0) + 1
            if len(chosen) == 5:
                return
    take([r for r in surv if r["variant"] == "a"][:a.min_a])  # seed with best (a)
    take(surv)  # fill by gpde
    chosen = chosen[:5]

    # QC TMs for chosen
    with tempfile.TemporaryDirectory() as td:
        for i, r in enumerate(chosen):
            r["rbd_tm"], r["hbd_tm"] = rbd_hbd_tm(r["path"], td, i)

    print(f"\n{'rk':3s}{'var':4s}{'msa':4s}{'seed':6s}{'smp':4s}{'gpde':>7s}{'iptm':>6s}{'pLDDT':>7s}"
          f"{'anchor':>7s}{'dsym':>6s}{'RBD':>6s}{'HBD':>6s}")
    for i, r in enumerate(chosen, 1):
        print(f"{i:<3d}{r['variant']:4s}{r['msa']:4s}{r['seed']:6s}{r['sample']:4s}{r['gpde']:7.3f}"
              f"{r['iptm']:6.2f}{r['plddt']:7.2f}{r['anchor']:7.1f}{r['dock_sym']:6.1f}"
              f"{r['rbd_tm']:6.2f}{r['hbd_tm']:6.2f}")
    comp = {}
    for r in chosen:
        comp[r["variant"]] = comp.get(r["variant"], 0) + 1
    print("composition:", comp)
    if len(chosen) < 5:
        print(f"[WARN] only {len(chosen)} picks — RELAX --anchor-max (e.g. 8) and rerun")

    stage = f"{PROJ}/{a.stage}"; os.makedirs(stage, exist_ok=True)
    for i, r in enumerate(chosen, 1):
        shutil.copy(r["path"], f"{stage}/rank_{i:02d}_pdb.pdb")
    with open(f"{stage}/selection_manifest.tsv", "w") as f:
        f.write("rank\tvariant\tmsa\tseed\tsample\tgpde\tiptm\tplddt\tanchor\tdock_sym\trbd_tm\thbd_tm\tsource\n")
        for i, r in enumerate(chosen, 1):
            f.write(f"{i}\t{r['variant']}\t{r['msa']}\t{r['seed']}\t{r['sample']}\t{r['gpde']:.3f}\t"
                    f"{r['iptm']:.3f}\t{r['plddt']:.2f}\t{r['anchor']:.2f}\t{r['dock_sym']:.2f}\t"
                    f"{r['rbd_tm']:.3f}\t{r['hbd_tm']:.3f}\t{r['path']}\n")
    print(f"staged {len(chosen)} -> {stage}/")


if __name__ == "__main__":
    main()
