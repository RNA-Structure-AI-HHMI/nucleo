#!/usr/bin/env python3
"""Select BASE + AHS top-5 for R2390 (mini-NAD+-II / NMN riboswitch).

BASE (frozen rule): one model per checkpoint from fleet_outputs_base, highest pLDDT.
  -> the model's confident fold (P1 + A5 triplex + NMN pocket, NO pseudoknot). This is the
  "trust the confident prediction" hypothesis.

AHS (two-axis mechanism hedge): the X-ray holo NMN complex carries the RBS-sequestering
  H-type pseudoknot (analysis.md). The unconditioned pool never forms it; the forced-2D
  (MSA-off) specialist cells reliably do. So AHS =
   - up to 4 PK-correct holo: pk_formed>=4 AND holo, mech-ranked, diverse in NMN POSE
     (RNA-superposed NMN centroid displacement) AND/OR global fold (RNA-TM), max 1 per
     (cell,seed). `valid` is NOT gated: the only flagged break is a C1'-C1'(6,7) junction
     proxy >9A; all O3'-P backbone bonds are intact (verified) -> not a real break.
   - 1 confident-fold hedge: the highest-pLDDT valid no-PK model (pk<=1) from base/ahs,
     insurance in case the model's confident fold is right / the PK register differs.

Writes picks/{base,ahs}/rank_0N_pdb.pdb + picks/{base,ahs}_picks.tsv.
"""
from __future__ import annotations
import argparse, csv, re, shutil, subprocess
from pathlib import Path
import numpy as np

PROJ = Path("$NUCLEO_REPO/projects/CAMPAIGN")
PATH_RE = re.compile(r"/(fleet_outputs_[A-Za-z0-9_]+)/R2390/([^/]+)/R2390/seed_(\d+)/")
NMN_RING = ["N1", "C2", "C3", "C4", "C5", "C6", "C7", "O7", "N7"]   # nicotinamide moiety


def meta(pdb):
    m = PATH_RE.search(pdb)
    if not m:
        return None
    pool, ckpt, seed = m.group(1), m.group(2), m.group(3)
    return {"pool": pool, "ckpt": ckpt, "seed": seed, "cell": f"{pool}|{ckpt}|{seed}"}


def load(tsv):
    rows = []
    with open(tsv) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            mt = meta(r["pdb"])
            if not mt:
                continue
            r.update(mt)
            for k in ("valid", "breaks", "pk_formed", "holo", "nad_hb", "nad_stack"):
                r[k] = int(float(r[k]))
            for k in ("mech", "plddt_rna"):
                r[k] = float(r[k])
            rows.append(r)
    return rows


def _coords(pdb, names, resnames=("A", "C", "G", "U"), c1_only=False):
    """{resid: C1' xyz} for RNA (c1_only) OR list of NMN nicotinamide xyz."""
    rna, lig = {}, []
    for l in open(pdb):
        if not l.startswith(("ATOM", "HETATM")):
            continue
        nm = l[12:16].strip(); res = l[17:20].strip()
        xyz = np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])
        if res == "NMN" and nm in names:
            lig.append(xyz)
        elif res in resnames and nm == "C1'":
            rna[int(l[22:26])] = xyz
    return rna, lig


def nmn_pose_disp(a, b):
    """NMN nicotinamide centroid displacement (A) after superposing shared RNA C1' (Kabsch).
    Large value = different docking pose. 99 if either lacks NMN."""
    ra, la = _coords(a, NMN_RING)
    rb, lb = _coords(b, NMN_RING)
    if not la or not lb:
        return 99.0
    shared = sorted(set(ra) & set(rb))
    if len(shared) < 6:
        return 99.0
    P = np.array([ra[i] for i in shared]); Q = np.array([rb[i] for i in shared])
    Pc, Qc = P.mean(0), Q.mean(0)
    H = (P - Pc).T @ (Q - Qc)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    ca = np.mean(la, 0); cb = np.mean(lb, 0)
    ca_aligned = R @ (ca - Pc) + Qc
    return float(np.linalg.norm(ca_aligned - cb))


def rna_tm(a, b):
    try:
        out = subprocess.run(["USalign", "-mol", "RNA", "-outfmt", "2", a, b],
                             capture_output=True, text=True, timeout=120).stdout
        for ln in out.splitlines():
            if ln and not ln.startswith("#"):
                f = ln.split()
                return min(float(f[2]), float(f[3]))
    except Exception:
        pass
    return 1.0


def select_base(rows):
    base = [r for r in rows if r["pool"] == "fleet_outputs_base"]
    by_ckpt = {}
    for r in base:
        c = r["ckpt"]
        if c not in by_ckpt or r["plddt_rna"] > by_ckpt[c]["plddt_rna"]:
            by_ckpt[c] = r
    return sorted(by_ckpt.values(), key=lambda r: -r["plddt_rna"])[:5]


def select_ahs(rows, n_pk=4, tm_thresh=0.95, pose_thresh=2.5):
    """4 PK-correct holo (diverse NMN pose OR fold) + 1 confident-fold hedge."""
    pkc = [r for r in rows if r["pk_formed"] >= 4 and r["holo"] == 1]
    pkc.sort(key=lambda r: (-r["mech"], -r["nad_hb"], -r["plddt_rna"]))
    picks, used = [], set()
    for r in pkc:
        if len(picks) >= n_pk:
            break
        if r["cell"] in used:
            continue
        # accept if distinct in fold (TM) OR NMN pose vs every already-picked PK model
        distinct = True
        for p in picks:
            tm = rna_tm(r["pdb"], p["pdb"]); disp = nmn_pose_disp(r["pdb"], p["pdb"])
            if tm > tm_thresh and disp < pose_thresh:
                distinct = False; break
        if distinct:
            r["role"] = "PK-correct holo"
            picks.append(r); used.add(r["cell"])
            print(f"  [ahs-pk] {r['ckpt']}/{r['seed']} pool={r['pool'][14:]:10s} "
                  f"mech={r['mech']:.2f} pk={r['pk_formed']} nad_hb={r['nad_hb']} plddt={r['plddt_rna']:.1f}")
    # fold hedge: highest-pLDDT valid no-PK (pk<=1) model, distinct fold from the PK arm
    hedge_pool = [r for r in rows if r["pk_formed"] <= 1 and r["valid"] == 1
                  and r["pool"] != "fleet_outputs_base"]
    hedge_pool.sort(key=lambda r: -r["plddt_rna"])
    for r in hedge_pool:
        if r["cell"] in used:
            continue
        r["role"] = "fold hedge (no-PK)"
        picks.append(r); used.add(r["cell"])
        print(f"  [ahs-hedge] {r['ckpt']}/{r['seed']} pool={r['pool'][14:]:10s} "
              f"pk={r['pk_formed']} holo={r['holo']} plddt={r['plddt_rna']:.1f}")
        break
    return picks[:5]


def write_picks(picks, outdir, label):
    outdir.mkdir(parents=True, exist_ok=True)
    cols = ["rank", "role", "pool", "ckpt", "seed", "holo", "valid", "breaks",
            "mech", "pk_formed", "nad_hb", "nad_stack", "plddt_rna", "pdb"]
    with open(outdir.parent / f"{label}_picks.tsv", "w") as f:
        f.write("\t".join(cols) + "\n")
        for i, r in enumerate(picks, 1):
            r["rank"] = i
            f.write("\t".join(str(r.get(c, "")) for c in cols) + "\n")
            shutil.copy(r["pdb"], outdir / f"rank_{i:02d}_pdb.pdb")
    print(f"[{label}] {len(picks)} picks -> {outdir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", default=str(PROJ / "analysis" / "mechanism_score.tsv"))
    ap.add_argument("--outdir", default=str(PROJ / "picks"))
    args = ap.parse_args()
    rows = load(args.tsv)
    print(f"loaded {len(rows)} scored predictions "
          f"({sum(1 for r in rows if r['pk_formed']>=4)} form pk>=4)")
    out = Path(args.outdir)
    print("\n== BASE (one-per-ckpt pLDDT) ==")
    base = select_base(rows); write_picks(base, out / "base", "base")
    print("\n== AHS (PK-correct hedge + fold hedge) ==")
    ahs = select_ahs(rows); write_picks(ahs, out / "ahs", "ahs")


if __name__ == "__main__":
    main()
