#!/usr/bin/env python3
"""Score both grafted bundles, pool them, drop near-duplicate poses, propose a 5-8 set.

Both bundles start from a set the campaign already considers good and receive the SAME graft:
the frame-matched crystal C+*G-C pinned at k=400 through an otherwise ordinary relax.

  M1435 final/shipped  -- the poses the EXPERT approved ("great to have this level of diversity in
                          protein binding modes"), RNA fold 1.91-3.85 A
  M2435 picks/expert   -- not human-reviewed, RNA fold 3.29-4.26 A, but a tighter C8-G37 pair so the
                          graft perturbs it less (fit residual 0.30-0.37 vs 0.39-0.90)

🚨 Dedup is on protein CA RMSD in a COMMON RNA FRAME, never on centroid separation: a pair 2.2 A
apart in centroid was 30.4 A in CA RMSD on this target, so centroid both over- and under-states
pose similarity depending on whether the protein translated or rotated.
"""
from __future__ import annotations
import argparse, itertools, subprocess, sys
from pathlib import Path
import numpy as np
import gemmi

ROOT = Path(__file__).resolve().parents[1]
M1435 = "$NUCLEO_REPO/projects/CAMPAIGN/analysis"
sys.path.insert(0, M1435)
from dssr_cgc_pair import bases                      # noqa: E402
from coplanarity import coplanarity                  # noqa: E402
from triple_rmsd import kabsch                       # noqa: E402

DSSR = "x3dna-dssr"
GRAFT = {("B", 12), ("C", 37), ("C", 8)}
FACE = {313, 378, 379, 380, 381, 382, 383, 385, 386, 387, 390,
        542, 545, 546, 549, 550, 552, 553, 557}
SITE = {("B", i) for i in range(7, 17)} | {("C", 7), ("C", 8), ("C", 37), ("C", 38)}


def load(f: Path):
    st = gemmi.read_structure(str(f)); st.setup_entities(); st.remove_hydrogens()
    rna, ca, base, prot = {}, {}, [], []
    for ch in st[0]:
        for r in ch:
            isr = r.name.strip() in ("A", "U", "G", "C")
            for a in r:
                p = np.array([a.pos.x, a.pos.y, a.pos.z])
                if isr:
                    if a.name == "C1'":
                        rna[(ch.name, r.seqid.num)] = p
                    if (ch.name, r.seqid.num) in SITE and not a.name.endswith("'") \
                       and a.name not in ("P", "OP1", "OP2", "OP3"):
                        base.append(p)
                else:
                    if a.name == "CA":
                        ca[r.seqid.num] = p
                    prot.append((r.seqid.num, p))
    return rna, ca, np.array(base), prot


def junctions(f: Path):
    """phosphodiester O3'-P either side of each grafted residue; ideal 1.59 A"""
    st = gemmi.read_structure(str(f)); st.setup_entities()
    m = {(c.name, r.seqid.num): r for c in st[0] for r in c}
    bad, vals = 0, []
    for ch, ri in sorted(GRAFT):
        for nb in (ri - 1, ri + 1):
            lo, hi = (m.get((ch, ri)), m.get((ch, nb))) if nb == ri + 1 else (m.get((ch, nb)), m.get((ch, ri)))
            if not lo or not hi:
                continue
            try:
                d = [x for x in lo if x.name == "O3'"][0].pos.dist([x for x in hi if x.name == "P"][0].pos)
            except IndexError:
                continue
            vals.append(d)
            if d > 1.8 or d < 1.4:
                bad += 1
    return bad, (max(vals) if vals else float("nan"))


def dssr_flags(f: Path):
    o = subprocess.run([DSSR, f"--input={f.resolve()}", "--more"],
                       capture_output=True, text=True, timeout=300).stdout
    import re
    mult = 1 if re.search(r"B\.C12.*C\.C8.*C\.G37|B\.C12.*C\.G37.*C\.C8", o) else 0
    imp = 1 if re.search(r"B\.C12 +C\.C38|C\.C38 +B\.C12", o) else 0
    return mult, imp


def score(f: Path, ref_c1):
    rna, ca, base, prot = load(f)
    ks = [k for k in ref_c1 if k in rna]
    P = np.array([rna[k] for k in ks]); Q = np.array([ref_c1[k] for k in ks])
    R, t = kabsch(P, Q)
    fold = float(np.sqrt(((P @ R.T + t - Q) ** 2).sum(1).mean()))
    r = bases(str(f))

    def d(k1, a1, k2, a2):
        try:
            return float(np.linalg.norm(np.array(r[k1]["atoms"][a1]) - np.array(r[k2]["atoms"][a2])))
        except KeyError:
            return float("nan")
    hb = [d(("B", 12), "N3", ("C", 37), "N7"), d(("B", 12), "N4", ("C", 37), "O6"),
          d(("C", 8), "N3", ("C", 37), "N1"), d(("C", 8), "N4", ("C", 37), "O6")]
    PR = np.array([p for _, p in prot])
    dm = np.linalg.norm(PR[:, None, :] - base[None, :, :], axis=2).min(axis=1)
    hits = {prot[i][0] for i in np.where(dm <= 4.0)[0]}
    cp = coplanarity(str(f))
    mult, imp = dssr_flags(f)
    nbad, jmax = junctions(f)
    return dict(fold=fold, tilt=cp["plane_ang"], all4=max(hb) <= 3.5, n_face=len(hits & FACE),
                mult=mult, impostor=imp, junc_bad=nbad, junc_max=jmax, rna=rna, ca=ca)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True, help="label=path pairs")
    ap.add_argument("--dedup", type=float, default=8.0, help="CA RMSD below which two poses are the same")
    a = ap.parse_args()
    ref = bases(str(ROOT / "analysis" / "M2435_rna_template.pdb"))
    ref_c1 = {k: np.array(v["atoms"]["C1'"]) for k, v in ref.items() if "C1'" in v["atoms"]}

    rows = []
    for spec in a.dirs:
        lbl, path = spec.split("=", 1)
        for f in sorted(Path(path).glob("rank_0*.pdb")):
            s = score(f, ref_c1); s["id"] = f"{lbl}:{f.stem}"; rows.append(s)
    print(f"{'model':22s} {'fold':>6s} {'tilt':>7s} {'all4':>5s} {'face':>5s} {'mult':>5s} {'imp':>4s} {'junc':>10s}")
    for s in rows:
        print(f"{s['id']:22s} {s['fold']:6.2f} {s['tilt']:6.1f}d {str(s['all4']):>5s} {s['n_face']:5d} "
              f"{s['mult']:5d} {s['impostor']:4d} {s['junc_bad']}bad/{s['junc_max']:.2f}")

    n = len(rows)
    M = np.zeros((n, n))
    for i, j in itertools.combinations(range(n), 2):
        ra, rb = rows[i]["rna"], rows[j]["rna"]
        ks = [k for k in ra if k in rb]
        P = np.array([ra[k] for k in ks]); Q = np.array([rb[k] for k in ks])
        R, t = kabsch(P, Q)
        pk = sorted(set(rows[i]["ca"]) & set(rows[j]["ca"]))
        A = np.array([rows[i]["ca"][k] for k in pk]) @ R.T + t
        B = np.array([rows[j]["ca"][k] for k in pk])
        M[i, j] = M[j, i] = float(np.sqrt(((A - B) ** 2).sum(1).mean()))
    print(f"\npairwise protein CA RMSD in a common RNA frame (dedup threshold {a.dedup} A):")
    dup = [(rows[i]['id'], rows[j]['id'], M[i, j]) for i, j in itertools.combinations(range(n), 2)
           if M[i, j] < a.dedup]
    if dup:
        for x, y, v in dup:
            print(f"  DUPLICATE  {x} ~ {y}   {v:.1f} A")
    else:
        print(f"  no pair below {a.dedup} A -- all {n} poses distinct (min {M[M>0].min():.1f} A)")
    # greedy: keep the best-quality member of each pose cluster
    order = sorted(range(n), key=lambda i: (rows[i]["impostor"], -rows[i]["mult"], rows[i]["junc_bad"],
                                            -rows[i]["all4"], rows[i]["fold"]))
    keep = []
    for i in order:
        if all(M[i, j] >= a.dedup for j in keep):
            keep.append(i)
    print(f"\nproposed set ({len(keep)}):")
    for i in keep:
        s = rows[i]
        print(f"  {s['id']:22s} fold {s['fold']:.2f}  tilt {s['tilt']:.1f}d  face {s['n_face']}  "
              f"imp {s['impostor']}  junc {s['junc_bad']}bad")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
