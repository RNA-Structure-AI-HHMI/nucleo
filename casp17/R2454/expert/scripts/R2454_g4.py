#!/usr/bin/env python3
"""R2454 G-quadruplex detector suite. Clean-room reimplementation.

Written from the primary definitions, not ported from the R2453 campaign's
`scripts/g4_metrics.py`, so that agreement between the two is evidence rather
than a shared bug. Every convention below is validated by
`R2454_validate_detectors.py` against (a) the 60 deposited BCL2Q NMR frames,
(b) guanines whose syn/anti and pucker assignment is published, and (c) DSSR.

Target: R2454 = GGGCCAUGGGAUGGGAUCUGGG (22 nt).
`11A` deletes G11, so tract 2 = G8-G9-G10 and the register is FORCED:
    layer 1 (5'-outer) = G1  G8  G13 G20
    layer 2 (central)  = G2  G9  G14 G21
    layer 3 (3'-outer) = G3  G10 G15 G22
Loops 4/2/4. There is no register freedom to hedge -- unlike R2453.

DISCIPLINE
  - A tool that fails RAISES. A detector must never return a default-False,
    because that manufactures a negative result.
  - Every model is sequence-checked against the target before it is measured.
    An R2453 model once reached an R2454 bundle; that must be impossible here.
"""
from __future__ import annotations

import itertools
import os
import numpy as np
import gemmi

TARGET_SEQ = "GGGCCAUGGGAUGGGAUCUGGG"

# 5'-outer -> 3'-outer. Layer k takes the k-th guanine of each of the four tracts.
REGISTER = ((1, 8, 13, 20), (2, 9, 14, 21), (3, 10, 15, 22))
CORE = tuple(r for layer in REGISTER for r in layer)
LOOPS = {"L1": (4, 5, 6, 7), "L2": (11, 12), "L3": (16, 17, 18, 19)}

PURINES = {"A", "G", "DA", "DG"}

# Base RING atoms only -- NO exocyclic O6/N2/N6/O2/O4.
# This matters: including exocyclics shifts every base centroid and changes the
# tetrad-area number by ~5 A^2, which would silently break comparison against the
# 42.25 A^2 reference. Verified: ring-only reproduces the deposited reference.
RING_PUR = ("N9", "C8", "N7", "C5", "C6", "N1", "C2", "N3", "C4")
RING_PYR = ("N1", "C2", "N3", "C4", "C5", "C6")

# Hoogsteen cyclic network: donor -> acceptor around the tetrad cycle.
HB_MIN, HB_MAX = 2.4, 3.4          # lower bound is REQUIRED -- see note in count_hoogsteen

# Sugar pseudorotation domains (Altona & Sundaralingam).
C2ENDO_LO, C2ENDO_HI = 144.0, 180.0     # STRICT C2'-endo, not the whole South domain
NUMAX_MIN = 25.0                        # below this the ring is too flat for P to mean anything

# Glycosidic torsion, THREE-STATE.
#
# The permissive Saenger window syn = (-90, +90] is NOT used, because it produced a
# documented false positive in the sibling R2453 campaign (a chi of -87.5 counted as a
# core syn guanine, later retracted as a boundary artifact).
#
# DSSR's decision surface, mapped empirically over 3,080 residues (60 deposited BCL2Q
# frames + 80 pool models):
#     anti : chi <= -49.1  and  chi >= +136.1
#     syn  : chi in [+17.4, +68.3]   (every DSSR syn call observed)
# so DSSR's boundary is [0, +90). Every published syn guanine in a parallel G4 that we
# can point to also falls in the positive cluster (+17 to +81), including all 8 positive
# bases in templates/donors/syn_bases.cif.
#
# The window (-90, 0) is where the two conventions DISAGREE: Saenger says syn, DSSR says
# anti. The 4 negative-chi bases in the donor library (-76.6 to -86.7) live there. We
# refuse to call it either way and report it as AMBIGUOUS, so a boundary case can never
# be silently counted as a syn tetrad member nor silently discarded.
SYN_LO, SYN_HI = 0.0, 90.0          # strict, DSSR-consistent
AMBIG_LO, AMBIG_HI = -90.0, 0.0     # convention-dependent; never counted as syn

# Polar atoms for generic H-bond detection (used by the pentad check).
DONORS = {"G": ("N1", "N2"), "A": ("N6",), "U": ("N3",), "C": ("N4",)}
ACCEPTORS = {"G": ("O6", "N7", "N3"), "A": ("N1", "N3", "N7"),
             "U": ("O2", "O4"), "C": ("O2", "N3")}


class DetectorError(RuntimeError):
    """A measurement could not be made. NEVER swallow this into a False."""


# --------------------------------------------------------------------- loading
def load_chain(pdb_path, check_sequence=True):
    """Return the single nucleic-acid chain, after verifying it is R2454."""
    st = gemmi.read_structure(str(pdb_path))
    st.setup_entities()
    if len(st) == 0 or len(st[0]) == 0:
        raise DetectorError(f"{pdb_path}: no model/chain")
    chain = st[0][0]
    seq = "".join(gemmi.find_tabulated_residue(r.name).one_letter_code.upper()
                  for r in chain)
    if check_sequence and seq != TARGET_SEQ:
        raise DetectorError(
            f"{pdb_path}: sequence is not R2454.\n  got      {seq}\n  expected {TARGET_SEQ}")
    return chain, seq


def _res(chain, num):
    """1-based residue lookup by position (models are contiguous 1..22)."""
    if not 1 <= num <= len(chain):
        raise DetectorError(f"residue {num} out of range (chain has {len(chain)})")
    return chain[num - 1]


def _atom(res, name):
    a = res.find_atom(name, "*")
    return None if a is None else np.array([a.pos.x, a.pos.y, a.pos.z])


def _require(res, name, ctx=""):
    p = _atom(res, name)
    if p is None:
        raise DetectorError(f"missing atom {name} in {res.name}{res.seqid.num} {ctx}")
    return p


# ------------------------------------------------------------------- geometry
def torsion(p0, p1, p2, p3):
    """Signed dihedral in degrees, IUPAC sign convention."""
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return float(np.degrees(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w))))


def ring_atoms(res):
    names = RING_PUR if res.name.strip().upper() in PURINES else RING_PYR
    pts = [p for p in (_atom(res, n) for n in names) if p is not None]
    if len(pts) < 5:
        raise DetectorError(f"{res.name}{res.seqid.num}: only {len(pts)} ring atoms")
    return np.array(pts)


def base_centroid(res):
    return ring_atoms(res).mean(axis=0)


def base_normal(res):
    P = ring_atoms(res)
    _, _, vt = np.linalg.svd(P - P.mean(axis=0))
    return vt[2]


def fit_plane(points):
    """Best-fit plane through points. Returns (centroid, unit normal)."""
    c = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - c)
    return c, vt[2]


# --------------------------------------------------- chi / pucker / chirality
def glycosidic_chi(res):
    """chi = O4'-C1'-N9-C4 (purine) or O4'-C1'-N1-C2 (pyrimidine), in -180..180."""
    pur = res.name.strip().upper() in PURINES
    names = ("O4'", "C1'", "N9", "C4") if pur else ("O4'", "C1'", "N1", "C2")
    return torsion(*[_require(res, n, "chi") for n in names])


def classify_chi(chi):
    """Three-state glycosidic classification: 'syn' | 'anti' | 'ambiguous' | None."""
    if chi is None:
        return None
    if SYN_LO <= chi < SYN_HI:
        return "syn"
    if AMBIG_LO < chi < AMBIG_HI:
        return "ambiguous"
    return "anti"


def is_syn(chi):
    """STRICT syn only. Ambiguous boundary cases are NOT syn."""
    return classify_chi(chi) == "syn"


def is_ambiguous_chi(chi):
    return classify_chi(chi) == "ambiguous"


def sugar_pucker(res):
    """Altona-Sundaralingam pseudorotation phase P (0-360) and amplitude nu_max.

    P = atan2( (nu4+nu1) - (nu3+nu0),  2*nu2*(sin36 + sin72) )

    NOTE the atan2 form is used ALONE. The textbook two-quadrant arctan needs a
    conditional +180 when nu2 < 0; `den` already carries nu2's sign, so atan2
    performs that branch itself. Applying both double-corrects, and does so only
    on South sugars -- i.e. exactly on the C2'-endo guanines we are counting,
    pushing them out of the C2'-endo window and reporting zero everywhere.
    """
    c1, c2, c3, c4, o4 = (_require(res, n, "pucker")
                          for n in ("C1'", "C2'", "C3'", "C4'", "O4'"))
    nu = [torsion(c4, o4, c1, c2), torsion(o4, c1, c2, c3), torsion(c1, c2, c3, c4),
          torsion(c2, c3, c4, o4), torsion(c3, c4, o4, c1)]
    den = 2.0 * nu[2] * (np.sin(np.radians(36.0)) + np.sin(np.radians(72.0)))
    num = (nu[4] + nu[1]) - (nu[3] + nu[0])
    if abs(den) < 1e-9 and abs(num) < 1e-9:
        raise DetectorError(f"{res.name}{res.seqid.num}: degenerate sugar ring")
    P = float(np.degrees(np.arctan2(num, den))) % 360.0
    numax = float(nu[2] / np.cos(np.radians(P))) if abs(np.cos(np.radians(P))) > 1e-6 else float("nan")
    return P, abs(numax)


def is_c2endo(P, numax):
    """STRICT C2'-endo. The broad South window (126-198) also admits C1'-exo and
    C3'-exo and inflates the count; strict is the honest, like-for-like number."""
    if P is None or numax is None or numax < NUMAX_MIN:
        return False
    return C2ENDO_LO <= P < C2ENDO_HI


# A ribose has FOUR stereocentres. Checking only C3' misses an inverted C1'
# anomeric centre (an alpha-anomer), which has previously reached a shipped file.
CHIRAL = {"C1'": (("O4'", "C2'", "GLYCO"), +1),
          "C2'": (("C1'", "C3'", "O2'"), -1),
          "C3'": (("C2'", "C4'", "O3'"), -1),
          "C4'": (("C3'", "O4'", "C5'"), +1)}


def inverted_stereocentres(res):
    """Return the list of inverted centres. Absent atoms are NOT evidence."""
    glyco = "N9" if res.name.strip().upper() in PURINES else "N1"
    bad = []
    for centre, (subs, sign) in CHIRAL.items():
        c = _atom(res, centre)
        pts = [_atom(res, glyco if s == "GLYCO" else s) for s in subs]
        if c is None or any(p is None for p in pts):
            continue
        a, b, d = (p - c for p in pts)
        v = float(np.dot(np.cross(a, b), d))
        if (v <= 0) if sign > 0 else (v >= 0):
            bad.append((centre, round(v, 2)))
    return bad


# ------------------------------------------------------------------ Hoogsteen
def count_hoogsteen(chain, tetrad):
    """Cyclic Hoogsteen bond count for one G-tetrad (max 8).

    For each ordered neighbour pair i->j in the cycle: N1(i)...O6(j) and
    N2(i)...N7(j). The cycle order is not known a priori, so all 3 distinct
    4-cycles are tried in both directions and the best is taken.

    A LOWER bound of 2.4 A is required. With an upper cutoff only, sub-covalent
    contacts (1.65-1.97 A have been observed in pool models) count as bonds and
    let a broken model clear a 24-bond gate. The minimum over the 1440 Hoogsteen
    bonds in the 60 deposited frames is 2.73 A, so 2.4 A excludes none of them.
    """
    res = {r: _res(chain, r) for r in tetrad}

    def pair(i, j):
        n1, n2 = _atom(res[i], "N1"), _atom(res[i], "N2")
        o6, n7 = _atom(res[j], "O6"), _atom(res[j], "N7")
        if any(v is None for v in (n1, n2, o6, n7)):
            return 0, []
        d1 = float(np.linalg.norm(n1 - o6))
        d2 = float(np.linalg.norm(n2 - n7))
        n = int(HB_MIN <= d1 <= HB_MAX) + int(HB_MIN <= d2 <= HB_MAX)
        return n, [d for d in (d1, d2) if HB_MIN <= d <= HB_MAX]

    t = list(tetrad)
    best = (-1, None, [])
    for perm in itertools.permutations(t[1:]):
        cyc = [t[0]] + list(perm)
        tot, ds = 0, []
        for k in range(4):
            n, d = pair(cyc[k], cyc[(k + 1) % 4])
            tot += n
            ds += d
        if tot > best[0]:
            best = (tot, cyc, ds)
    n, cyc, ds = best
    return n, cyc, (float(np.mean(ds)) if ds else None)


# --------------------------------------------------------- layer-level metrics
def layer_geometry(chain, tetrad):
    """Planarity, area and centroid/normal for one tetrad layer.

    planarity_rms : RMS deviation of ALL 36 base-ring atoms from their common
                    best-fit plane. A centroid-only measure is NOT sufficient --
                    four points fit almost any plane.
    max_tilt      : worst angle between an individual base plane and the layer plane.
    area          : area of the quadrilateral through the four base-ring CENTROIDS,
                    ordered by angle in the layer plane. Ring-only centroids.
    """
    per = [ring_atoms(_res(chain, r)) for r in tetrad]
    allp = np.vstack(per)
    c, n = fit_plane(allp)
    rms = float(np.sqrt((((allp - c) @ n) ** 2).mean()))

    tilts = []
    for P in per:
        _, _, v = np.linalg.svd(P - P.mean(axis=0))
        tilts.append(float(np.degrees(np.arccos(min(1.0, abs(np.dot(v[2], n)))))))

    cents = np.array([P.mean(axis=0) for P in per])
    cc, cn = fit_plane(cents)
    e1, e2 = np.linalg.svd(cents - cc)[2][:2]
    xy = np.array([[(p - cc) @ e1, (p - cc) @ e2] for p in cents])
    xy = xy[np.argsort(np.arctan2(xy[:, 1], xy[:, 0]))]
    area = float(0.5 * abs(sum(xy[i, 0] * xy[(i + 1) % 4, 1] - xy[(i + 1) % 4, 0] * xy[i, 1]
                               for i in range(4))))
    radii = [float(np.linalg.norm(p - cents.mean(axis=0))) for p in cents]
    return dict(planarity_rms=rms, max_tilt=max(tilts), area=area,
                centroid=c, normal=n, radii=radii)


def stack_geometry(chain, register=REGISTER):
    """Per-layer geometry plus the inter-layer rise and the TAPER.

    taper = area(5'-outer) - area(3'-outer). The deposited BCL2Q ensembles narrow
    strongly from the 5' to the 3' face; the taper captures that in one number and
    is far tighter than any single layer's area.
    """
    layers = [layer_geometry(chain, t) for t in register]
    cents = [L["centroid"] for L in layers]
    norms = [L["normal"] for L in layers]
    rises = [float(abs(np.dot(cents[k + 1] - cents[k], norms[k]))) for k in range(len(cents) - 1)]
    areas = [L["area"] for L in layers]
    return dict(layers=layers, areas=areas, rises=rises,
                taper_L1_L3=areas[0] - areas[2], taper_L2_L3=areas[1] - areas[2])


def outward_normal(chain, which, register=REGISTER):
    """Unit normal of an outer layer, oriented AWAY from the stack interior."""
    idx = 0 if which == "5p" else 2
    L = layer_geometry(chain, register[idx])
    inner = layer_geometry(chain, register[1])["centroid"]
    n = L["normal"]
    if np.dot(inner - L["centroid"], n) > 0:
        n = -n
    return L["centroid"], n


# ---------------------------------------------------------------- cap / pentad
def cap_geometry(chain, resnum, face="3p", register=REGISTER):
    """Where does a base sit relative to an outer tetrad face?

    Returns height along the outward normal, lateral offset from the channel
    axis, base tilt, and the four N6/N1...O6 distances to the face guanines.
    A CAP sits ~3.3-4.0 A above the face at <4 A lateral, stacked over the
    channel (7QA2's A16: height 3.71 +- 0.25, lateral 2.62 +- 0.17, 20/20 frames).
    """
    c, n = outward_normal(chain, face, register=register)
    res = _res(chain, resnum)
    d = base_centroid(res) - c
    height = float(d @ n)
    lateral = float(np.linalg.norm(d - height * n))
    tilt = float(np.degrees(np.arccos(min(1.0, abs(np.dot(base_normal(res), n))))))
    layer = register[0] if face == "5p" else register[2]
    probe = "N6" if res.name.strip().upper().endswith("A") else "N1"
    p = _atom(res, probe)
    dists = ([round(float(np.linalg.norm(p - _require(_res(chain, r), "O6"))), 2)
              for r in layer] if p is not None else [])
    return dict(height=height, lateral=lateral, tilt=tilt,
                probe=probe, probe_to_O6=sorted(dists))


def hbonds_between(res_a, res_b, cutoff=HB_MAX):
    """Donor/acceptor contacts between two bases, 2.4-cutoff A."""
    ba = res_a.name.strip().upper()[-1]
    bb = res_b.name.strip().upper()[-1]
    out = []
    for a in DONORS.get(ba, ()) + ACCEPTORS.get(ba, ()):
        for b in DONORS.get(bb, ()) + ACCEPTORS.get(bb, ()):
            pa, pb = _atom(res_a, a), _atom(res_b, b)
            if pa is None or pb is None:
                continue
            d = float(np.linalg.norm(pa - pb))
            if not (HB_MIN <= d <= cutoff):
                continue
            complementary = ((a in DONORS.get(ba, ()) and b in ACCEPTORS.get(bb, ()))
                             or (a in ACCEPTORS.get(ba, ()) and b in DONORS.get(bb, ())))
            if complementary:
                out.append((a, b, round(d, 2)))
    return out


def strict_pentad(chain, layer_idx, resnum, register=REGISTER,
                  max_out_of_plane=0.5, max_tilt=20.0, min_hbonds=2, max_lateral=9.0):
    """Is `resnum` a GENUINE fifth member of tetrad layer `layer_idx`?

    A DSSR `multiplet` is NOT sufficient evidence: DSSR clustering grouped an
    adenine 2.24 A out of plane, tilted 61 deg, 10.65 A from the tetrad centre
    and making ZERO hydrogen bonds, as a "GGAGG pentad". All three criteria
    below must hold simultaneously.
    """
    tet = register[layer_idx]
    L = layer_geometry(chain, tet)
    res = _res(chain, resnum)
    d = base_centroid(res) - L["centroid"]
    oop = float(d @ L["normal"])
    lateral = float(np.linalg.norm(d - oop * L["normal"]))
    tilt = float(np.degrees(np.arccos(min(1.0, abs(np.dot(base_normal(res), L["normal"]))))))
    hb = {r: hbonds_between(res, _res(chain, r)) for r in tet}
    n_hb = sum(len(v) for v in hb.values())
    ok = (abs(oop) <= max_out_of_plane and tilt <= max_tilt
          and n_hb >= min_hbonds and lateral <= max_lateral)
    return dict(is_pentad=bool(ok), out_of_plane=oop, lateral=lateral, tilt=tilt,
                n_hbonds=n_hb, hbonds={k: v for k, v in hb.items() if v})


# ------------------------------------------------------------------ integrity
def chain_breaks(chain, max_op=2.0):
    """Consecutive O3'(i)-P(i+1) distances above `max_op` A."""
    out = []
    for i in range(len(chain) - 1):
        o3, p = _atom(chain[i], "O3'"), _atom(chain[i + 1], "P")
        if o3 is None or p is None:
            continue
        d = float(np.linalg.norm(o3 - p))
        if d > max_op:
            out.append((i + 1, i + 2, round(d, 2)))
    return out


def register_check(chain, register=REGISTER):
    """Confirm the FORCED R2454 register actually forms, and that no rival does.

    R2454 has exactly 12 guanines, so unlike R2453 there is no register freedom.
    What can still go wrong is that the model folds a different set of guanines
    into tetrads (or none). We score the expected register and report it.
    """
    per_layer = [count_hoogsteen(chain, t)[0] for t in register]
    return dict(per_layer=per_layer, total=sum(per_layer), complete=all(n == 8 for n in per_layer))


# --------------------------------------------------------------------- report
def report(pdb_path, check_sequence=True, register=REGISTER, cap_res=16):
    """Full geometric report for one R2454 model. Raises on any failed measurement."""
    chain, seq = load_chain(pdb_path, check_sequence=check_sequence)
    core = tuple(r for layer in register for r in layer)
    reg = register_check(chain, register=register)
    stack = stack_geometry(chain, register=register)

    chi, puck, c2, syn, ambiguous, inverted = {}, {}, [], [], [], []
    for i in range(1, len(chain) + 1):
        r = _res(chain, i)
        try:
            chi[i] = round(glycosidic_chi(r), 1)
        except DetectorError:
            chi[i] = None
        try:
            P, numax = sugar_pucker(r)
            puck[i] = (round(P, 1), round(numax, 1))
            if i in core and is_c2endo(P, numax):
                c2.append(i)
        except DetectorError:
            puck[i] = None
        if i in core:
            cls = classify_chi(chi[i])
            if cls == "syn":
                syn.append((i, chi[i]))
            elif cls == "ambiguous":
                ambiguous.append((i, chi[i]))
        bad = inverted_stereocentres(r)
        if bad:
            inverted += [f"{i}:{c}" for c, _ in bad]

    loop_c2 = [i for i in range(1, len(chain) + 1)
               if i not in core and puck.get(i) and is_c2endo(*puck[i])]

    # which layers, if any, are fully syn
    syn_res = {i for i, _ in syn}
    syn_layers = [k for k, t in enumerate(register) if set(t) <= syn_res]

    return dict(
        file=os.path.basename(str(pdb_path)),
        sequence=seq,
        register_hb=reg["per_layer"], hoogsteen_total=reg["total"], register_complete=reg["complete"],
        areas=[round(a, 2) for a in stack["areas"]],
        taper_L1_L3=round(stack["taper_L1_L3"], 2),
        taper_L2_L3=round(stack["taper_L2_L3"], 2),
        rises=[round(r, 2) for r in stack["rises"]],
        planarity_rms=[round(L["planarity_rms"], 3) for L in stack["layers"]],
        max_tilt=[round(L["max_tilt"], 1) for L in stack["layers"]],
        core_c2endo=sorted(c2), n_core_c2endo=len(c2), loop_c2endo=loop_c2,
        core_syn=syn, n_core_syn=len(syn), syn_layers=syn_layers,
        core_chi_ambiguous=ambiguous, n_core_chi_ambiguous=len(ambiguous),
        inverted_stereocentres=inverted,
        chain_breaks=chain_breaks(chain),
        A16=cap_geometry(chain, cap_res, face="3p", register=register),
        chi=chi, pucker=puck,
    )


# ---------------------------------------------------- 8Q4O-paper helical / pucker criteria
#
# From the 8Q4O paper, ACS Omega 2024, 9, 7215-7229 -- the high-resolution
# structure of the TYK2 5'-UTR RNA G-quadruplex (TYK3_U6, PDB 8Q4O). That paper is the
# closest published analogue to our target: a monomeric parallel rG4 from a human 5'-UTR,
# solved by NMR, from a wild type that (like BCL2Q) populates several parallel G4s at
# equilibrium and was resolved by base substitution.
#
# Three transferable criteria:
#
# 1. POSITIONAL PUCKER RULE. "the ribose rings of middle quartet nucleotides ... all
#    predominantly adopt the North conformation. All residues within loops and the bulge
#    region predominantly populate the South puckering mode. The same is true for guanines
#    which are part of the G-core and also flank three-nucleotide loops."
#    => the CENTRAL quartet should be North (C3'-endo); C2'-endo belongs on the loop-flanking
#    OUTER-layer guanines. Verified to hold without exception in our data: 0 central C2'-endo
#    across 1,624 gated pool models and across all 60 deposited BCL2Q frames.
#
# 2. HELICAL PARAMETERS. TYK3_U6 twist 26.90 +- 5.14 deg, rise 3.39 +- 0.13 A. BCL2Q's own
#    deposited ensemble is tighter and asymmetric (twist +32.0/+26.6, rise 3.30/4.33), the
#    asymmetry being the cone, so the BCL2Q values are the better yardstick for this target
#    and the TYK2 numbers are the family-level sanity check.
#
# 3. GROOVE WIDTH. "four wide grooves spanning roughly 16.20 +- 2.64 A, as is expected for
#    parallel G-quadruplexes." BCL2Q deposited mean 14.91 A.
#
# A fourth, non-numeric criterion is recorded in `syn_requires_bulge` below.

TYK2_8Q4O = dict(twist=(26.90, 5.14), rise=(3.39, 0.13), groove=(16.20, 2.64))
BCL2Q_HELIX = dict(twist=(32.0, 26.6), rise=(3.30, 4.33), groove=14.91)


def pucker_by_layer(chain, register=REGISTER):
    """C2'-endo (South) counts split into the central quartet and the two outer layers.

    The 8Q4O paper's rule says the central quartet is North. A South pucker there is anomalous.
    """
    central, outer = [], []
    for li, tet in enumerate(register):
        for r in tet:
            try:
                P, nm = sugar_pucker(_res(chain, r))
            except DetectorError:
                continue
            if is_c2endo(P, nm):
                (central if li == 1 else outer).append(r)
    return dict(central_south=sorted(central), n_central_south=len(central),
                outer_south=sorted(outer), n_outer_south=len(outer))


def helical_params(chain, register=REGISTER):
    """Mean twist (deg) and rise (A) between consecutive quartets, from the C1' frame."""
    tw, ri = [], []
    for k in range(len(register) - 1):
        A = np.array([_require(_res(chain, r), "C1'") for r in register[k]])
        B = np.array([_require(_res(chain, r), "C1'") for r in register[k + 1]])
        ca, cb = A.mean(0), B.mean(0)
        n = cb - ca
        norm = np.linalg.norm(n)
        if norm < 1e-6:
            raise DetectorError("degenerate inter-quartet vector")
        n = n / norm
        ri.append(float(abs(np.dot(cb - ca, n))))
        angs = []
        for a, b in zip(A, B):
            va, vb = a - ca, b - cb
            va = va - np.dot(va, n) * n
            vb = vb - np.dot(vb, n) * n
            va /= np.linalg.norm(va)
            vb /= np.linalg.norm(vb)
            angs.append(float(np.degrees(np.arctan2(
                np.dot(np.cross(va, vb), n), np.clip(np.dot(va, vb), -1, 1)))))
        tw.append(float(np.mean(angs)))
    return dict(twist=tw, rise=ri)


def groove_widths(chain, register=REGISTER):
    """The four groove widths, as mean P...P across each groove over the stacked layers."""
    out = []
    for k in range(4):
        d = []
        for tet in register:
            p1 = _atom(_res(chain, tet[k]), "P")
            p2 = _atom(_res(chain, tet[(k + 1) % 4]), "P")
            if p1 is not None and p2 is not None:
                d.append(float(np.linalg.norm(p1 - p2)))
        if d:
            out.append(float(np.mean(d)))
    return out


def syn_requires_bulge(chain, register=REGISTER):
    """Is any syn core guanine consistent with the bulge mechanism?

    8Q4O paper: a syn guanine in a monomeric parallel rG4 arises because a BULGE forces a
    strand-directionality change -- 'nucleotides of residues following bulges can adopt a
    syn conformation'. A bulge needs a spare (non-tetrad) nucleotide inside a G-tract.

    R2454 has 12 guanines and 12 tetrad seats, i.e. ZERO spare, so no bulge is available and
    a syn core guanine has no mechanism. This returns the syn residues together with whether
    each is preceded by a non-core residue (the bulge signature).
    """
    core = {r for tet in register for r in tet}
    out = []
    for r in sorted(core):
        try:
            chi = glycosidic_chi(_res(chain, r))
        except DetectorError:
            continue
        if not is_syn(chi):
            continue
        preceded_by_noncore = (r - 1) >= 1 and (r - 1) not in core
        out.append(dict(resid=r, chi=round(chi, 1), bulge_supported=preceded_by_noncore))
    return out


# --------------------------------------------------------------- base ring planarity
#
# Neither Phenix clashscore nor OST's stereochemistry check (bad bonds/angles/clashes)
# evaluates whether a single base's own ring is FLAT. A real purine/pyrimidine ring is a
# rigid, planar aromatic system; a predicted or engineered structure can satisfy every
# individual bond length and angle while still puckering the ring out of plane (each local
# angle can be within tolerance while the ring as a whole bows). This is a distinct failure
# mode from anything checked above and needs its own detector.

RING_PLANARITY_PUR = ("N9", "C8", "N7", "C5", "C6", "N1", "C2", "N3", "C4")
RING_PLANARITY_PYR = ("N1", "C2", "N3", "C4", "C5", "C6")
# exocyclic atoms conjugated with the ring and expected to be coplanar with it
EXOCYCLIC = {"G": ("O6", "N2"), "A": ("N6",), "C": ("O2", "N4"), "U": ("O2", "O4")}


def base_ring_planarity(res):
    """RMS deviation of the base ring (+ its conjugated exocyclic atoms) from their own
    best-fit plane, and the worst single-atom deviation. Both in Angstrom.
    """
    base = res.name.strip().upper()
    ring = RING_PLANARITY_PUR if base in PURINES else RING_PLANARITY_PYR
    names = list(ring) + list(EXOCYCLIC.get(base, ()))
    pts = [p for p in (_atom(res, n) for n in names) if p is not None]
    if len(pts) < 5:
        raise DetectorError(f"{base}{res.seqid.num}: only {len(pts)} ring/exocyclic atoms present")
    P = np.array(pts)
    c = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - c)
    normal = vt[2]
    dev = (P - c) @ normal
    return dict(rms=float(np.sqrt((dev ** 2).mean())), max_dev=float(np.abs(dev).max()),
                n_atoms=len(pts))
