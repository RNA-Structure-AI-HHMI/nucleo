#!/usr/bin/env python3
"""Transplant 6XRQ's all-syn G-tetrad onto R2454's 5'-outer layer.

WHY THIS SHAPE
  * The thesis reports "one guanine in syn" for conformation 2. R2454 has 12 guanines and
    ZERO spare -- every one is a tetrad member -- so unlike R2453 (spare G16) it has no
    bulged guanine that could go syn on its own. A lone syn inside an anti tetrad is
    physically inconsistent (R2453 B4: 1.37-1.71 A clashes into the Hoogsteen partner).
    Therefore, if R2454 shows syn at all, it must be a WHOLE LAYER.
  * Placement is the 5'-OUTER layer (G1/G8/G13/G20), not the central one. In 6XRQ -- the
    only deposited all-syn RNA tetrad we have -- the syn layer is TERMINAL, with three anti
    layers below it. (An earlier note here said "central", inferred from tetrad area alone;
    that was wrong and is retracted.)
  * A syn tetrad satisfies the CANONICAL Hoogsteen cycle: measured on 6XRQ, 8/8 with all
    N1...O6 / N2...N7 in 2.83-2.93 A. The syn flip repositions the SUGAR relative to the
    base, not the base-base pairing. So no syn-aware bond metric is required.

METHOD
  Superpose the donor tetrad onto the scaffold's L1 by base-ring atoms, trying every cyclic
  correspondence (4 rotations x 2 directions) and keeping the best. Then replace each L1
  residue's base+sugar with the donor's, retaining the scaffold's P/OP1/OP2 so the 5'
  linkage from the preceding residue is not orphaned. Junction strain is repaired
  afterwards by restrained minimisation, not here.
"""
from __future__ import annotations
import argparse, gzip, itertools, os, pickle, sys
import numpy as np
import gemmi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "$NUCLEO_REPO")
import R2454_g4 as G

MIRROR = "$NUCLEO_DATA_ROOT/mmcif_bioassembly"
DONOR_ENTRY = "6XRQ"
DONOR_RES = [("A", 1), ("A", 6), ("B", 1), ("B", 6)]      # the all-syn layer, chi +44..+81
RING = ("N9", "C8", "N7", "C5", "C6", "N1", "C2", "N3", "C4")
# transplant base + sugar; keep the scaffold's phosphate so the 5' linkage survives
SKIP = {"P", "OP1", "OP2", "OP3"}


def load_mirror(pdb_id):
    with gzip.open(os.path.join(MIRROR, f"{pdb_id.lower()}.pkl.gz"), "rb") as fh:
        d = pickle.load(fh)
    aa = d.get("atom_array") if isinstance(d, dict) else d
    ch, rs, rn = np.asarray(aa.chain_id), np.asarray(aa.res_id), np.asarray(aa.res_name)
    an, xyz = np.asarray(aa.atom_name), np.asarray(aa.coord)
    out = {}
    for i in range(len(an)):
        v = xyz[i].astype(float)
        if not np.any(v):
            continue
        out.setdefault((str(ch[i]), int(rs[i])), {})[str(an[i]).strip()] = v
    return out


def kabsch(P, Q):
    """Rotation+translation taking P onto Q."""
    pc, qc = P.mean(0), Q.mean(0)
    V, S, W = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(V @ W))
    R = V @ np.diag([1, 1, d]) @ W
    return R, pc, qc


def build(scaffold, out_pdb, layer_idx=0, donor_entry=DONOR_ENTRY):
    ch, seq = G.load_chain(scaffold)
    tet = G.REGISTER[layer_idx]
    n, cyc, _ = G.count_hoogsteen(ch, tet)
    print(f"scaffold {os.path.basename(scaffold)}: L{layer_idx+1} = {tet}, "
          f"Hoogsteen {n}/8, cycle {cyc}")

    donor = load_mirror(donor_entry)
    dres = [donor[k] for k in DONOR_RES]
    # donor cycle order, by the same canonical criterion
    best = (-1, None)
    for perm in itertools.permutations(range(1, 4)):
        order = [0] + list(perm)
        tot = 0
        for k in range(4):
            a, b = dres[order[k]], dres[order[(k + 1) % 4]]
            for x, y in (("N1", "O6"), ("N2", "N7")):
                if x in a and y in b and 2.4 <= np.linalg.norm(a[x] - b[y]) <= 3.4:
                    tot += 1
        if tot > best[0]:
            best = (tot, order)
    dcyc = best[1]
    print(f"donor {donor_entry} syn tetrad: {best[0]}/8, cycle order "
          f"{[DONOR_RES[i] for i in dcyc]}")

    # try every cyclic correspondence (4 rotations x 2 directions)
    scaf_ring = {r: np.array([G._atom(G._res(ch, r), a) for a in RING]) for r in cyc}
    cands = []
    for direction in (1, -1):
        dd = dcyc[::direction]
        for shift in range(4):
            mapping = {cyc[k]: dd[(k + shift) % 4] for k in range(4)}
            P = np.vstack([np.array([dres[mapping[r]][a] for a in RING]) for r in cyc])
            Q = np.vstack([scaf_ring[r] for r in cyc])
            R, pc, qc = kabsch(P, Q)
            rms = float(np.sqrt((((P - pc) @ R - (Q - qc)) ** 2).sum(1).mean()))
            cands.append((rms, mapping, R, pc, qc))
    cands.sort(key=lambda t: t[0])
    rms, mapping, R, pc, qc = cands[0]
    print(f"best correspondence: ring RMSD {rms:.2f} A   map " +
          ", ".join(f"G{r}<-{DONOR_RES[mapping[r]]}" for r in cyc))

    st = gemmi.read_structure(scaffold); st.setup_entities()
    chain = st[0][0]
    moved = 0
    for r in cyc:
        src = dres[mapping[r]]
        res = chain[r - 1]
        for at in res:
            if at.name in SKIP:
                continue
            if at.name in src:
                v = (src[at.name] - pc) @ R + qc
                at.pos = gemmi.Position(*map(float, v))
                moved += 1
    st.write_pdb(out_pdb)
    print(f"transplanted {moved} atoms into residues {sorted(cyc)} -> {out_pdb}")
    return out_pdb


def validate(path, layer_idx=0):
    """The four pre-training checks, plus the feature actually forming."""
    ch, seq = G.load_chain(path)
    ok = True
    print(f"\nVALIDATION of {os.path.basename(path)}")
    print(f"  sequence           : {'OK' if seq == G.TARGET_SEQ else 'WRONG'}")
    ok &= seq == G.TARGET_SEQ
    brk = G.chain_breaks(ch)
    print(f"  backbone continuity: {len(brk)} break(s) " + (str(brk) if brk else ""))
    inv = [f"{i}:{c}" for i in range(1, 23) for c, _ in G.inverted_stereocentres(G._res(ch, i))]
    print(f"  stereocentres      : {len(inv)} inverted {inv if inv else ''}")
    ok &= not inv
    chis = [(r, G.glycosidic_chi(G._res(ch, r))) for r in G.REGISTER[layer_idx]]
    nsyn = sum(1 for _, c in chis if G.is_syn(c))
    print(f"  SYN LAYER          : {nsyn}/4 syn  " +
          " ".join(f"G{r}={c:+.0f}" for r, c in chis))
    ok &= nsyn == 4
    tot = 0
    for li, t in enumerate(G.REGISTER):
        m, _, _ = G.count_hoogsteen(ch, t)
        tot += m
        print(f"  layer {li+1} Hoogsteen  : {m}/8")
    print(f"  total Hoogsteen    : {tot}/24")
    st = G.stack_geometry(ch)
    print(f"  areas              : {'/'.join(f'{a:.1f}' for a in st['areas'])}  taper {st['taper_L1_L3']:.2f}")
    print(f"  planarity ring RMS : {'/'.join(f'{x:.3f}' for x in st_pl(ch))}")
    return ok, tot, nsyn, len(brk)


def st_pl(ch):
    return [G.layer_geometry(ch, t)["planarity_rms"] for t in G.REGISTER]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scaffold", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layer", type=int, default=0, help="0=5'-outer (default), 1=central, 2=3'-outer")
    a = ap.parse_args()
    build(a.scaffold, a.out, layer_idx=a.layer)
    validate(a.out, layer_idx=a.layer)
