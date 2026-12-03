#!/usr/bin/env python3
"""Register A with G16 CAPPED on the 3'-outer face, following 7QA2.

Hypothesis: R2453 keeps register A (tract 3 = G13-G14-G15, so G16 is not a tetrad member),
but G16 does not dangle inertly -- it stacks on the 3'-outer tetrad the way 7QA2's A16 does
(measured: perp 3.71 +- 0.25, lateral 2.61 +- 0.17 A, capping in 19/20 frames). Our
unconditioned models put G16 at the rim instead (perp 2.6-3.7, lateral 4.4-4.8) -- neither
7QA2's capped state nor 7Q6L/7Q48's extruded state (~11 A, 0/20).

Two pieces of surgery:

  1. CORE, register A: 12 guanines from 7Q6L / 7Q48 signature frames, role-mapped
     (template tract 2 = 9-10-11 -> target 8-9-10). Identity G->G throughout.

  2. POSITION 16: 7QA2 carries ADENINE at 16, we need GUANINE. Not an atom-for-atom copy.
     - superpose 7QA2 onto the donor entry on the 12 core guanines, so A16's pose is
       expressed in the donor's frame rather than 7QA2's;
     - keep A16's sugar + phosphate as-is (atom names identical for A and G);
     - swap the base: superpose an ideal guanine (taken from the donor's own G15) onto A16's
       NINE shared purine atoms (N9 C8 N7 C5 C4 N3 C2 N1 C6), then read O6 and N2 off the
       superposed guanine and drop N6.
     This preserves position AND base orientation exactly while changing identity.

The 17U caveat, stated rather than buried: A16 caps in 7QA2 (which has G17) and in NEITHER
7Q6L nor 7Q48 (both 17U, 0/20 frames) -- and both CASP targets carry 17U. So this arm bets
that a GUANINE at 16 caps where an adenine in the same 17U background does not, which is
plausible (more stacking surface; we already observe a G10-G16 cWH contact) but is a bet.
Ship it as one slot, not as the whole bundle.

Usage: python scripts/build_regA_cap16.py --target R2453 --outdir fleet_inputs/regA_cap16_R2453
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import gemmi

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "scripts"))
from g4_metrics import base_plane  # noqa: E402

SEQ = {"R2453": "GGGCCAUGGGAUGGGGUCUGGG"}
TPL_TRACTS = [(1, 2, 3), (9, 10, 11), (13, 14, 15), (20, 21, 22)]
TGT_TRACTS = [(1, 2, 3), (8, 9, 10), (13, 14, 15), (20, 21, 22)]
CORE_TPL = [r for t in TPL_TRACTS for r in t]
DONORS = ["7Q6L", "7Q48"]
PURINE_SHARED = ["N9", "C8", "N7", "C5", "C4", "N3", "C2", "N1", "C6"]
SUGAR_PHOS = ["P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'"]
REF_SIG = {"7Q6L": 9, "7Q48": 8, "7QA2": None}    # 0-based signature frames (7QA2 chosen below)


def atoms(res):
    return {a.name.strip(): np.array([a.pos.x, a.pos.y, a.pos.z])
            for a in res if a.element.name != "H"}


def kabsch(P, Q):
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, 1, d]) @ Vt
    return lambda X: (X - pc) @ R + qc


def core_atoms(chain, resids):
    names, pts = [], []
    for r in resids:
        for n, v in sorted(atoms(chain[r - 1]).items()):
            names.append((r, n)); pts.append(v)
    return names, np.array(pts)


def signature_frame(st, tracts):
    mu = np.array([52.88, 50.23, 42.25, 3.21, 3.71])
    sd = np.array([0.57, 0.67, 0.44, 0.04, 0.04])
    best, bi = 1e9, 0
    for i, m in enumerate(st):
        planes = []
        ok = True
        for k in range(3):
            bp = [base_plane(m[0][tr[k] - 1]) for tr in tracts]
            if any(b is None for b in bp):
                ok = False; break
            cs = np.array([b[0] for b in bp]); cen = cs.mean(0)
            _, _, vt = np.linalg.svd(cs - cen); nrm, e1, e2 = vt[2], vt[0], vt[1]
            xy = np.array([[(c - cen) @ e1, (c - cen) @ e2] for c in cs])
            xy = xy[np.argsort(np.arctan2(xy[:, 1], xy[:, 0]))]
            planes.append((cen, nrm, float(0.5 * abs(sum(
                xy[i2, 0] * xy[(i2 + 1) % 4, 1] - xy[(i2 + 1) % 4, 0] * xy[i2, 1]
                for i2 in range(4))))))
        if not ok:
            continue
        v = np.array([p[2] for p in planes] +
                     [float(abs((planes[k + 1][0] - planes[k][0]) @ planes[k][1])) for k in range(2)])
        d = float(np.sqrt((((v - mu) / sd) ** 2).mean()))
        if d < best:
            best, bi = d, i
    return bi


def cap_offset(chain_like, tetrad_res, base16_atoms):
    """perp / lateral offset of a base centroid to the 3'-outer tetrad plane."""
    bp = [base_plane(chain_like[r - 1]) for r in tetrad_res]
    cs = np.array([b[0] for b in bp]); cen = cs.mean(0)
    _, _, vt = np.linalg.svd(cs - cen); nrm = vt[2]
    ring = np.array([base16_atoms[n] for n in PURINE_SHARED if n in base16_atoms])
    c = ring.mean(0)
    d = c - cen
    perp = abs(float(d @ nrm)); lat = float(np.linalg.norm(d - (d @ nrm) * nrm))
    return perp, lat


def build_g16(donor_chain, qa2_chain, to_donor):
    """A16 of 7QA2 (mapped into the donor frame) -> a GUANINE at the same pose."""
    a16 = {n: to_donor(v[None, :])[0] for n, v in atoms(qa2_chain[15]).items()}
    missing = [n for n in PURINE_SHARED if n not in a16]
    if missing:
        raise SystemExit(f"7QA2 A16 is missing purine atoms {missing}")
    gsrc = atoms(donor_chain[14])                 # G15 of the donor = an ideal guanine
    P = np.array([gsrc[n] for n in PURINE_SHARED])
    Q = np.array([a16[n] for n in PURINE_SHARED])
    to_a16 = kabsch(P, Q)
    out = {}
    for n in SUGAR_PHOS:
        if n in a16:
            out[n] = a16[n]                        # sugar/phosphate: identical names, keep as-is
    for n in PURINE_SHARED:
        out[n] = a16[n]                            # shared ring: keep A16's exact pose
    for n in ("O6", "N2"):                         # guanine-specific: from the superposed G
        if n in gsrc:
            out[n] = to_a16(gsrc[n][None, :])[0]
    rms = float(np.sqrt((((to_a16(P) - Q) ** 2).sum(1)).mean()))
    return out, rms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="R2453")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--shift", type=float, default=0.0,
                    help="A to move G16 outward along the 3'-tetrad normal, relieving the "
                         "O6(11)...O6(16) contact at the cost of stacking distance "
                         "(0.0 -> ov 0.66 / stack 3.78; 0.5 -> ov 0.23 / stack 4.23)")
    ap.add_argument("--g16-atoms", choices=["full", "base"], default="full",
                    help="full = whole nucleotide; base = the 11 base atoms only, so the model "
                         "places G16's sugar and phosphate itself")
    ap.add_argument("--no-g16", action="store_true",
                    help="omit the G16 graft entirely -- the CONTROL that separates 'reveal "
                         "less core' from 'graft G16 onto the outer face'")
    ap.add_argument("--core", choices=["all", "outer"], default="all",
                    help="all = 12 core guanines; outer = only the 3'-outer tetrad, leaving the "
                         "rest of the register to the token-3D pin alone")
    a = ap.parse_args()
    outdir = PROJ / a.outdir; outdir.mkdir(parents=True, exist_ok=True)
    # tag the CIFs per variant. Every variant previously wrote 7Q6L_core_cap16.cif to the
    # same directory, so building v2/v3/v4 in sequence left ALL THREE input.json files pointing
    # at the last variant's coordinates.
    tag = ("nog16_" if a.no_g16 else "") + f"s{a.shift:g}_{a.g16_atoms}_{a.core}"
    cifdir = PROJ / "templates/atomtpl_cap16"; cifdir.mkdir(parents=True, exist_ok=True)

    qa2 = gemmi.read_structure(str(PROJ / "templates/cif/7QA2.cif")); qa2.setup_entities()
    qi = signature_frame(qa2, TPL_TRACTS)
    qch = qa2[qi][0]
    print(f"7QA2 donor frame for A16: model {qi+1}")

    tgt_t, tpl_t = (TGT_TRACTS, TPL_TRACTS)
    if a.core == "outer":
        tgt_t = [(t[2],) for t in TGT_TRACTS]
        tpl_t = [(t[2],) for t in TPL_TRACTS]
    mapping = {rt: rp for t_t, t_p in zip(tgt_t, tpl_t) for rt, rp in zip(t_t, t_p)}
    maps = [{"template_chain": "A", "template_res": rp, "query_chain": "A", "query_res": rt}
            for rt, rp in sorted(mapping.items())]
    if not a.no_g16:
        maps.append({"template_chain": "A", "template_res": 16, "query_chain": "A", "query_res": 16})

    slots = []
    for e in DONORS:
        st = gemmi.read_structure(str(PROJ / f"templates/cif/{e}.cif")); st.setup_entities()
        di = signature_frame(st, TPL_TRACTS)
        dch = st[di][0]
        _, P = core_atoms(qch, CORE_TPL)
        _, Q = core_atoms(dch, CORE_TPL)
        to_donor = kabsch(P, Q)
        core_rms = float(np.sqrt((((to_donor(P) - Q) ** 2).sum(1)).mean()))
        g16, swap_rms = build_g16(dch, qch, to_donor)
        if a.shift:
            bp = [base_plane(dch[tr[2] - 1]) for tr in TPL_TRACTS]
            cs = np.array([b[0] for b in bp]); cn = cs.mean(0)
            _, _, vt2 = np.linalg.svd(cs - cn); nm = vt2[2]
            ring = np.array([g16[n] for n in PURINE_SHARED])
            if (ring.mean(0) - cn) @ nm < 0:
                nm = -nm
            g16 = {n: v + a.shift * nm for n, v in g16.items()}
        if a.g16_atoms == "base":
            g16 = {n: v for n, v in g16.items() if n not in SUGAR_PHOS}
        perp, lat = cap_offset(dch, [tr[2] for tr in TPL_TRACTS], g16)
        native = cap_offset(dch, [tr[2] for tr in TPL_TRACTS], atoms(dch[15]))
        print(f"  {e}: frame {di+1} | 7QA2->{e} core superposition {core_rms:.2f} A | "
              f"base swap {swap_rms:.3f} A")
        print(f"      grafted G16   perp {perp:5.2f}  lateral {lat:5.2f}   "
              f"-> {'CAPS' if (perp<4.5 and lat<3.5) else 'does NOT cap'}")
        print(f"      {e}'s own A16 perp {native[0]:5.2f}  lateral {native[1]:5.2f}   (extruded, expected)")

        out = gemmi.Structure(); out.name = f"{e}_core_cap16"
        mdl = gemmi.Model("1"); ch = gemmi.Chain("A")
        for rid in [r for t in tpl_t for r in t]:
            r = dch[rid - 1]
            assert r.name.strip() == "G"
            nr = gemmi.Residue(); nr.name = "G"; nr.seqid = gemmi.SeqId(rid, " ")
            for at in r:
                if at.element.name != "H":
                    nr.add_atom(at)
            ch.add_residue(nr)
        if not a.no_g16:
          nr = gemmi.Residue(); nr.name = "G"; nr.seqid = gemmi.SeqId(16, " ")
          for n, v in g16.items():
              at = gemmi.Atom(); at.name = n
              at.element = gemmi.Element(n[0])
              at.pos = gemmi.Position(*[float(x) for x in v])
              at.occ = 1.0; at.b_iso = 20.0
              nr.add_atom(at)
          ch.add_residue(nr)
        mdl.add_chain(ch); out.add_model(mdl); out.setup_entities()
        p = cifdir / f"{e}_core_cap16_{tag}.cif"
        out.make_mmcif_document().write_file(str(p))
        slots.append({"cif": str(p), "mappings": maps})
        ncore = len([r for t in tpl_t for r in t])
        extra = 0 if a.no_g16 else 1
        print(f"      wrote {p.name}  ({ncore} core G"
              f"{'' if a.no_g16 else ' + G16'} = {ncore+extra} residues)")

    tokcsv = PROJ / f"templates/{a.target}_regA.templates.csv"
    inp = [{
        "name": f"{a.target}_regA_cap16",
        "sequences": [{"rnaSequence": {"sequence": SEQ[a.target], "count": 1}}],
        "conditioning": {
            "atom_template_cif": slots,
            "atom_template_residue_offset": {},
            "template_csv_files": {"A": str(tokcsv)},
        },
    }]
    (outdir / "input.json").write_text(json.dumps(inp, indent=2))
    print(f"\nwrote {outdir/'input.json'}  ({len(slots)} slots, {len(maps)} mappings incl. residue 16)")


if __name__ == "__main__":
    main()
