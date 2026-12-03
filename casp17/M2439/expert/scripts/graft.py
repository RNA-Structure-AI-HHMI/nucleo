#!/usr/bin/env python
"""CRIT-B model construction, step 1: rigid transfer of the 1GID A-rich-bulge geometry.

Superpose the DONOR P4 receptor pair (1GID chain B, C109.G212 -- the pair that accepts the
type-I A-minor from A184) onto OUR G83.C180, then carry donor A183/A184 through the SAME
transform to place our A152/A153.  Everything else in the scaffold is untouched.

Register (from donor/DONOR_VALIDATION.md):
    donor 108,109,110 / 213,212,211  ->  our 82,83,84 / 181,180,179
    donor A183 -> our A152   (type-II A-minor donor, receptor -> our C84.G179)
    donor A184 -> our A153   (type-I  A-minor donor, receptor -> our G83.C180)  <- CRIT-B

Superposition atom set.  The shifted register maps every donor receptor residue onto one of the
OPPOSITE base type (donor C109(pyr) -> our G83(pur); donor G212(pur) -> our C180(pyr)), so an
atom-name-matched base-RING fit is chemically undefined.  We therefore fit on the type-independent
atoms that DEFINE the minor-groove receptor surface an A-minor reads:
    ribose  C1' C2' O2' C3' O4'      (O2' = the A-minor 2'-OH acceptor)
    base    glycosidic N (N9 pur / N1 pyr)  +  minor-groove acceptor (N3 pur / O2 pyr)
Both base atoms are genuine cross-type structural equivalents in a WC pair.
Alternative fits (3-bp block, backbone-only) are computed as robustness checks.
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
DONOR = f"{EXP}/donor/1gid_dep_B.pdb"
POOL = ("$NUCLEO_REPO/projects/CAMPAIGN/iterations/"
        "iter04_expert_r2/work/gen/pool")
SCAFFOLD = f"{POOL}/cp_b153/job_1/ITT_contact/M1439/seed_5001/predictions/M1439_seed_5001_sample_4.pdb"
OUT = f"{EXP}/target"

PUR, PYR = ("A", "G"), ("C", "U")
GLYCO = {"pur": "N9", "pyr": "N1"}
MINOR = {"pur": "N3", "pyr": "O2"}
SUGAR = ["C1'", "C2'", "O2'", "C3'", "O4'"]
BB = ["P", "O5'", "C5'", "C4'", "C3'", "O3'", "C1'"]
RING_PUR = ["N9", "C8", "N7", "C5", "C6", "N1", "C2", "N3", "C4"]
RING_PYR = ["N1", "C2", "N3", "C4", "C5", "C6"]

# donor -> ours, shifted register
PAIR_MAP = {109: 83, 212: 180}                      # the receptor pair itself (as instructed)
TWO_MAP = {109: 83, 212: 180, 110: 84, 211: 179}    # both A-minor receptor pairs (used to build)
BLOCK_MAP = {108: 82, 109: 83, 110: 84, 213: 181, 212: 180, 211: 179}
ADE_MAP = {183: 152, 184: 153}


def read_pdb(path, chains=None):
    """-> {(chain,resid): {'rn':resname, atomname: np.array}}"""
    st = {}
    for l in open(path):
        if not l.startswith(("ATOM", "HETATM")):
            continue
        if l[16] not in (" ", "A"):
            continue
        c, r, n, rn = l[21], int(l[22:26]), l[12:16].strip(), l[17:20].strip()
        if chains and c not in chains:
            continue
        if n.startswith("H") or (len(n) > 1 and n[0].isdigit() and "H" in n):
            continue
        st.setdefault((c, r), {"rn": rn})[n] = np.array(
            [float(l[30:38]), float(l[38:46]), float(l[46:54])])
    return st


def kind(rn):
    return "pur" if rn in PUR else "pyr"


def fit_atoms(res):
    """type-independent receptor-surface atom names, in a fixed order"""
    k = kind(res["rn"])
    return SUGAR + [GLYCO[k], MINOR[k]]


def kabsch(P, Q):
    """rotation+translation taking P onto Q (both (N,3)); returns R,t,rmsd"""
    cp, cq = P.mean(0), Q.mean(0)
    H = (P - cp).T @ (Q - cq)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    t = cq - R @ cp
    rms = np.sqrt((((P @ R.T + t) - Q) ** 2).sum(1).mean())
    return R, t, rms


def gather(donor, ours, dmap, names_fn):
    P, Q, used = [], [], []
    for dres, ores in dmap.items():
        dr, orr = donor[("B", dres)], ours[("A", ores)]
        for a, b in zip(names_fn(dr), names_fn(orr)):
            if a in dr and b in orr:
                P.append(dr[a]); Q.append(orr[b]); used.append(f"{dr['rn']}{dres}:{a}->{orr['rn']}{ores}:{b}")
    return np.array(P), np.array(Q), used


def ring(res):
    names = RING_PUR if kind(res["rn"]) == "pur" else RING_PYR
    return np.array([res[n] for n in names if n in res])


def plane(P):
    c = P.mean(0)
    _, _, vt = np.linalg.svd(P - c)
    return c, vt[2]


def stack_metrics(r1, r2):
    P1, P2 = ring(r1), ring(r2)
    c1, n1 = plane(P1); c2, n2 = plane(P2)
    d = float(np.linalg.norm(c1 - c2))
    ang = float(np.degrees(np.arccos(min(1.0, abs(float(np.dot(n1, n2)))))))
    vert = float(abs(np.dot(c2 - c1, n1)))
    mn = float(min(np.linalg.norm(a - b) for a in P1 for b in P2))
    return dict(centroid_dist=d, interplanar_angle=ang, vertical_sep=vert, min_ring_atom=mn)


def hbonds(a, b, A=("N1", "N3", "N6", "C2", "O2'"), B=("O2'", "O3'", "O4'", "N2", "O2", "N3", "N1", "O6"),
           cut=3.6):
    out = []
    for x in A:
        for y in B:
            if x in a and y in b:
                d = float(np.linalg.norm(a[x] - b[y]))
                if d <= cut:
                    out.append((x, y, round(d, 2)))
    return sorted(out, key=lambda t: t[2])


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--scaffold", default=SCAFFOLD)
    ap.add_argument("--fit", default="two_pair", choices=["single_pair", "two_pair", "block"])
    ap.add_argument("--out", default=f"{OUT}/graft_raw.pdb")
    args = ap.parse_args()

    donor = read_pdb(DONOR, chains={"B"})
    ours = read_pdb(args.scaffold, chains={"A", "B"})
    rep = {"scaffold": args.scaffold, "donor": DONOR, "build_fit": args.fit}

    # ---- fits ----
    fits = {}
    for tag, dmap, fn in [
        ("single_pair_C109.G212->G83.C180", PAIR_MAP, fit_atoms),
        ("two_pair_receptors", TWO_MAP, fit_atoms),
        ("check_3bp_block", BLOCK_MAP, fit_atoms),
        ("check_3bp_block_backbone", BLOCK_MAP, lambda r: BB),
    ]:
        P, Q, used = gather(donor, ours, dmap, fn)
        R, t, rms = kabsch(P, Q)
        fits[tag] = dict(R=R, t=t, rmsd=float(rms), n=len(P), atoms=used)
        print(f"[fit] {tag}: n={len(P)} atoms  RMSD={rms:.3f} A")

    prim_tag = {"single_pair": "single_pair_C109.G212->G83.C180",
                "two_pair": "two_pair_receptors",
                "block": "check_3bp_block"}[args.fit]
    prim = fits[prim_tag]
    R, t = prim["R"], prim["t"]

    # base-atoms-only residual under the primary transform
    Pb, Qb, _ = gather(donor, ours, PAIR_MAP, lambda r: [GLYCO[kind(r["rn"])], MINOR[kind(r["rn"])]])
    res_base = np.sqrt((((Pb @ R.T + t) - Qb) ** 2).sum(1).mean())
    Po, Qo, _ = gather(donor, ours, PAIR_MAP, lambda r: ["O2'"])
    res_o2 = np.sqrt((((Po @ R.T + t) - Qo) ** 2).sum(1).mean())
    print(f"[fit] primary residual on base atoms only (glycoN+minorAcc, n={len(Pb)}): {res_base:.3f} A")
    print(f"[fit] primary residual on the two receptor O2' atoms: {res_o2:.3f} A")

    # ---- transform-agreement: where does each fit put A152/A153? ----
    agree = {}
    for tag, f in fits.items():
        pos = {}
        for d, o in ADE_MAP.items():
            dr = donor[("B", d)]
            pos[o] = {n: f["R"] @ v + f["t"] for n, v in dr.items() if n != "rn"}
        agree[tag] = pos
    ref = agree[prim_tag]
    spread = {}
    for tag in fits:
        if tag == prim_tag:
            continue
        dev = [np.linalg.norm(agree[tag][o][n] - ref[o][n]) for o in ADE_MAP.values() for n in ref[o]]
        spread[tag] = dict(mean=float(np.mean(dev)), max=float(np.max(dev)))
        print(f"[agree] A152/A153 placement, {tag} vs build-fit: mean {np.mean(dev):.2f} A, max {np.max(dev):.2f} A")

    # ---- build the grafted residues ----
    placed = {}
    for d, o in ADE_MAP.items():
        dr = donor[("B", d)]
        assert dr["rn"] == "A" and ours[("A", o)]["rn"] == "A", (dr["rn"], ours[("A", o)]["rn"])
        placed[o] = {"rn": "A"}
        for n, v in dr.items():
            if n == "rn":
                continue
            placed[o][n] = R @ v + t

    # how far did each adenosine move?
    moves = {}
    for o in ADE_MAP.values():
        common = [n for n in placed[o] if n != "rn" and n in ours[("A", o)]]
        d = [float(np.linalg.norm(placed[o][n] - ours[("A", o)][n])) for n in common]
        moves[o] = dict(n=len(common), mean=float(np.mean(d)), max=float(np.max(d)),
                        c1p=float(np.linalg.norm(placed[o]["C1'"] - ours[("A", o)]["C1'"])))
        print(f"[move] A{o}: {len(common)} atoms, mean {np.mean(d):.2f} A, max {np.max(d):.2f} A, "
              f"C1' {moves[o]['c1p']:.2f} A")

    # ---- geometry of the CONSTRUCTED motif, measured on the placed coords + our receptor ----
    geo = {}
    geo["stack_A152_A153_target"] = stack_metrics(placed[152], placed[153])
    geo["stack_A152_A153_scaffold_before"] = stack_metrics(ours[("A", 152)], ours[("A", 153)])
    geo["stack_A183_A184_donor"] = stack_metrics(donor[("B", 183)], donor[("B", 184)])
    for adn, rec in [(153, 83), (153, 180), (152, 84), (152, 179)]:
        geo[f"hb_A{adn}_to_{ours[('A', rec)]['rn']}{rec}"] = hbonds(placed[adn], ours[("A", rec)])
    print(json.dumps({k: v for k, v in geo.items()}, indent=1, default=str))

    # missing atoms check
    for o in ADE_MAP.values():
        miss = [n for n in ours[("A", o)] if n != "rn" and n not in placed[o]]
        extra = [n for n in placed[o] if n != "rn" and n not in ours[("A", o)]]
        print(f"[atoms] A{o}: donor-missing={miss}  donor-extra={extra}")

    # ---- write the grafted PDB (coords of 152/153 replaced; everything else byte-identical) ----
    os.makedirs(OUT, exist_ok=True)
    outp = args.out
    nrep = 0
    with open(outp, "w") as fh:
        for l in open(args.scaffold):
            if l.startswith("ATOM") and l[21] == "A" and int(l[22:26]) in ADE_MAP.values():
                o, n = int(l[22:26]), l[12:16].strip()
                if n in placed[o]:
                    x, y, z = placed[o][n]
                    l = f"{l[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{l[54:]}"
                    nrep += 1
            fh.write(l)
    print(f"[write] {outp}  ({nrep} atom coords replaced)")

    rep.update(dict(
        register=dict(donor_to_ours_pairs={str(k): v for k, v in BLOCK_MAP.items()},
                      donor_to_ours_adenosines={str(k): v for k, v in ADE_MAP.items()}),
        fits={k: dict(rmsd=v["rmsd"], n=v["n"]) for k, v in fits.items()},
        primary_residual_base_atoms_only=float(res_base),
        primary_residual_receptor_O2p=float(res_o2),
        transform_agreement=spread,
        adenosine_move=moves,
        geometry=geo,
        out=outp,
    ))
    json.dump(rep, open(args.out.replace(".pdb", "_report.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
