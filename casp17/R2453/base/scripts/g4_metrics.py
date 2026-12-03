#!/usr/bin/env python3
"""G-quadruplex geometry detector for the BCL2 rG4 pair.

Exact metrics only:
  - tetrad identity comes from DSSR's own G4 module (`G4tetrads` / `num_G4tetrads`),
    the domain-standard caller, NOT from a home-made distance proxy;
  - the cyclic Hoogsteen H-bond network is counted with explicit donor/acceptor atom
    pairs (N1-H...O6 and N2-H...N7 around the cycle), not centroid distances;
  - glycosidic chi and sugar pseudorotation phase are computed from atoms.

DISCIPLINE: every DSSR call RAISES on failure. A detector that returns a default-False
when the tool did not run manufactures negative results (M1439 iter04 failure mode).

Public entry point: `g4_report(pdb_path, expected_tetrads=None) -> dict`
"""
from __future__ import annotations
import json, os, shutil, subprocess, tempfile
import numpy as np
import gemmi

DSSR = os.environ.get("DSSR_BIN") or shutil.which("x3dna-dssr") or "x3dna-dssr"
PURINES = {"A", "G", "DA", "DG"}


class DetectorError(RuntimeError):
    """Raised when a tool did not run. NEVER swallow this into a False."""


# ----------------------------------------------------------------------------- DSSR
def run_dssr(pdb_path):
    """Run DSSR in an isolated cwd; return parsed JSON. Raises DetectorError on failure."""
    if not os.path.exists(pdb_path):
        raise DetectorError(f"input does not exist: {pdb_path}")
    tmp = tempfile.mkdtemp(prefix="dssr_")
    try:
        p = subprocess.run([DSSR, f"-i={os.path.abspath(pdb_path)}", "--json", "--more"],
                           cwd=tmp, capture_output=True, text=True, timeout=300)
        if not p.stdout.strip():
            raise DetectorError(f"DSSR produced no stdout for {pdb_path}: rc={p.returncode} "
                                f"stderr={p.stderr[:300]}")
        try:
            return json.loads(p.stdout)
        except json.JSONDecodeError as e:
            raise DetectorError(f"DSSR emitted unparseable JSON for {pdb_path}: {e}")
    except subprocess.TimeoutExpired:
        raise DetectorError(f"DSSR timed out on {pdb_path}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _ids_from_nt_field(v):
    """DSSR nt fields come as 'A.G1,A.G9,...' or a list. Return sorted 1-based ints."""
    import re
    if v is None:
        return []
    if isinstance(v, (list, tuple)):
        items = v
    else:
        items = str(v).split(",")
    out = []
    for it in items:
        m = re.search(r"[ACGUTacgut](-?\d+)\s*$", str(it).strip())
        if m:
            out.append(int(m.group(1)))
        else:
            m2 = re.findall(r"(-?\d+)", str(it))
            if m2:
                out.append(int(m2[-1]))
    return sorted(out)


def dssr_tetrads(js):
    """List of tetrads as sorted 4-tuples of residue numbers, from DSSR's G4 module."""
    out = []
    for key in ("G4tetrads", "g4tetrads", "tetrads"):
        for t in (js.get(key) or []):
            ids = _ids_from_nt_field(t.get("nts_long") or t.get("nts_short") or t.get("index_list"))
            if len(ids) == 4:
                out.append(tuple(ids))
    return out


def dssr_pairs(js):
    out = set()
    for p in (js.get("pairs") or []):
        a = _ids_from_nt_field(p.get("nt1"))
        b = _ids_from_nt_field(p.get("nt2"))
        if a and b:
            out.add((min(a[0], b[0]), max(a[0], b[0])))
    return out


# ----------------------------------------------------------------------------- geometry
def _torsion(p0, p1, p2, p3):
    b0 = np.asarray(p0) - np.asarray(p1)
    b1 = np.asarray(p2) - np.asarray(p1)
    b2 = np.asarray(p3) - np.asarray(p2)
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return float(np.degrees(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w))))


def _xyz(res, name):
    a = res.find_atom(name, "*")
    return None if a is None else np.array([a.pos.x, a.pos.y, a.pos.z])


def chi_and_pucker(res):
    base = res.name.strip().upper()
    names = ("O4'", "C1'", "N9", "C4") if base in PURINES else ("O4'", "C1'", "N1", "C2")
    pts = [_xyz(res, n) for n in names]
    chi = None if any(p is None for p in pts) else _torsion(*pts)
    s = [_xyz(res, n) for n in ("C1'", "C2'", "C3'", "C4'", "O4'")]
    P = None
    if not any(x is None for x in s):
        c1, c2, c3, c4, o4 = s
        nu = [_torsion(c4, o4, c1, c2), _torsion(o4, c1, c2, c3), _torsion(c1, c2, c3, c4),
              _torsion(c2, c3, c4, o4), _torsion(c3, c4, o4, c1)]
        den = 2.0 * nu[2] * (np.sin(np.radians(36.0)) + np.sin(np.radians(72.0)))
        if abs(den) > 1e-9:
            # atan2 ONLY. The textbook Altona-Sundaralingam form is
            #     P = arctan(num/den)            (2-quadrant, -90..90)
            #     if nu2 < 0: P += 180
            # `den` already carries the sign of nu2, so atan2(num, den) performs that
            # correction itself. Adding the +180 as well DOUBLE-corrects, and it does so
            # ONLY when nu2 < 0 -- i.e. exactly on the C2'-endo (South) sugars, pushing them
            # from ~162 deg into the C2'-exo range ~342 deg. That silently reported ZERO
            # C2'-endo guanines everywhere, including in 7Q48 where the source paper
            # (Wang 2025) states G11 IS C2'-endo. Verified after the fix: 7Q48 G11 = 161.8 deg,
            # every other core guanine 8-38 deg, exactly as published.
            P = float(np.degrees(np.arctan2((nu[4] + nu[1]) - (nu[3] + nu[0]), den))) % 360.0
    return chi, P


def chiral_volume_c3(res):
    """v = (C2'-C3') x (C4'-C3') . (O3'-C3'). Canonical ribose is NEGATIVE (median ~ -2.6)."""
    c3 = _xyz(res, "C3'")
    pts = [_xyz(res, n) for n in ("C2'", "C4'", "O3'")]
    if c3 is None or any(p is None for p in pts):
        return None
    a, b, c = (p - c3 for p in pts)
    return float(np.dot(np.cross(a, b), c))


# A ribose has FOUR stereocentres. Checking only C3' misses the others entirely — a shipped model
# (R2453 BASE rank_02, G9) carried an inverted C1' ANOMERIC centre, i.e. an alpha-anomer, and
# reached the CASP file with n_inverted_ribose = 0, OST 0/0/0 and Phenix 1.39. It also cost that
# model a Hoogsteen bond (G2 N1...G9 O6, 3.17 A raw -> 3.55 A shipped).
# Signs verified over all 60 deposited NMR frames: zero violations of any of the four.
CHIRAL_CENTRES = {
    #  centre : (three substituents, expected sign)
    "C1'": (("O4'", "C2'", "GLYCO"), +1),     # GLYCO = N9 (purine) / N1 (pyrimidine)
    "C2'": (("C1'", "C3'", "O2'"), -1),
    "C3'": (("C2'", "C4'", "O3'"), -1),
    "C4'": (("C3'", "O4'", "C5'"), +1),
}


def chiral_volumes(res):
    """All four ribose chiral volumes. Returns {centre: (value, ok)}; ok=False means INVERTED."""
    base = res.name.strip().upper()
    glyco = "N9" if base in PURINES else "N1"
    out = {}
    for centre, (subs, sign) in CHIRAL_CENTRES.items():
        c = _xyz(res, centre)
        names = [glyco if s == "GLYCO" else s for s in subs]
        pts = [_xyz(res, n) for n in names]
        if c is None or any(p is None for p in pts):
            out[centre] = (None, True)      # absent atoms are not evidence of inversion
            continue
        a, b, d = (p - c for p in pts)
        v = float(np.dot(np.cross(a, b), d))
        out[centre] = (v, (v > 0) if sign > 0 else (v < 0))
    return out


def base_plane(res):
    base = res.name.strip().upper()
    ring = ("N9", "C8", "N7", "C5", "C6", "N1", "C2", "N3", "C4") if base in PURINES \
        else ("N1", "C2", "N3", "C4", "C5", "C6")
    pts = [p for p in (_xyz(res, n) for n in ring) if p is not None]
    if len(pts) < 5:
        return None
    P = np.array(pts)
    c = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - c)
    return c, vt[2], float(np.abs((P - c) @ vt[2]).mean())


def hoogsteen_hbonds(chain, tetrad, cutoff=3.4):
    """Count cyclic Hoogsteen donor-acceptor contacts for one G-tetrad.

    A complete tetrad has 8: for each of the 4 ordered neighbour pairs (i -> j),
    N1(i)...O6(j) and N2(i)...N7(j).  We do not know the cycle order a priori, so we
    score every ordered pair and keep the best 4-cycle by greedy nearest-neighbour.
    Returns (n_hbonds, mean_dist, cycle) with cycle the ordered residue list.
    """
    res = {r: chain[r - 1] for r in tetrad}
    if any(x is None for x in res.values()):
        return 0, None, None

    # A LOWER bound is required. With an upper cutoff only, physically impossible contacts
    # count as hydrogen bonds and let a model clear the 24-bond gate: three pool models scored
    # bonds at 1.97, 1.74 and 1.65 A (shorter than a covalent bond). Reference minimum over the
    # 1440 Hoogsteen bonds in the 60 deposited NMR frames is 2.73 A, so 2.4 A is a safe floor
    # that excludes none of them.
    MIN_HB = 2.4

    def pair_score(i, j):
        n1, n2 = _xyz(res[i], "N1"), _xyz(res[i], "N2")
        o6, n7 = _xyz(res[j], "O6"), _xyz(res[j], "N7")
        if any(v is None for v in (n1, n2, o6, n7)):
            return 0, []
        d1, d2 = np.linalg.norm(n1 - o6), np.linalg.norm(n2 - n7)
        n = int(MIN_HB <= d1 <= cutoff) + int(MIN_HB <= d2 <= cutoff)
        return n, [d1, d2]

    best = (-1, None, None)
    t = list(tetrad)
    # enumerate the 3 distinct 4-cycles on 4 labelled nodes, both directions
    import itertools
    for perm in itertools.permutations(t[1:]):
        cyc = [t[0]] + list(perm)
        tot, dists = 0, []
        for k in range(4):
            n, d = pair_score(cyc[k], cyc[(k + 1) % 4])
            tot += n
            dists += [x for x in d if x <= cutoff]
        if tot > best[0]:
            best = (tot, float(np.mean(dists)) if dists else None, cyc)
    return best


# ----------------------------------------------------------------------------- report
def g4_report(pdb_path, expected_tetrads=None):
    """Full G4 geometry report for one model. `expected_tetrads` = list of 4-tuples."""
    js = run_dssr(pdb_path)                     # raises if DSSR did not run
    st = gemmi.read_structure(pdb_path)
    st.setup_entities()
    chain = st[0][0]

    tets = dssr_tetrads(js)
    pairs = dssr_pairs(js)

    rep = {
        "file": os.path.basename(pdb_path),
        "dssr_ok": True,
        "n_tetrads": len(tets),
        "tetrads": ["+".join(map(str, t)) for t in tets],
        "n_pairs": len(pairs),
    }

    # Hoogsteen network on the DSSR-called tetrads
    hb, planarity, areas = [], [], []
    for t in tets:
        n, md, _ = hoogsteen_hbonds(chain, t)
        hb.append(n)
        bp = [base_plane(chain[r - 1]) for r in t]
        if all(b is not None for b in bp):
            cs = np.array([b[0] for b in bp])
            cen = cs.mean(axis=0)
            _, _, vt = np.linalg.svd(cs - cen)
            planarity.append(float(np.abs((cs - cen) @ vt[2]).mean()))
            e1, e2 = vt[0], vt[1]
            xy = np.array([[(c - cen) @ e1, (c - cen) @ e2] for c in cs])
            xy = xy[np.argsort(np.arctan2(xy[:, 1], xy[:, 0]))]
            areas.append(float(0.5 * abs(sum(xy[i, 0] * xy[(i + 1) % 4, 1] -
                                             xy[(i + 1) % 4, 0] * xy[i, 1] for i in range(4)))))
    rep["hoogsteen_hbonds"] = hb
    rep["hoogsteen_total"] = int(sum(hb))
    rep["tetrad_planarity"] = [round(p, 3) for p in planarity]
    rep["tetrad_area"] = [round(a, 1) for a in areas]

    # inter-tetrad rise (tetrads ordered along the stack)
    if len(tets) >= 2:
        cens, nrms = [], []
        for t in tets:
            bp = [base_plane(chain[r - 1]) for r in t]
            if all(b is not None for b in bp):
                cs = np.array([b[0] for b in bp])
                cen = cs.mean(axis=0)
                _, _, vt = np.linalg.svd(cs - cen)
                cens.append(cen); nrms.append(vt[2])
        rises = [float(abs(np.dot(cens[k + 1] - cens[k], nrms[k]))) for k in range(len(cens) - 1)]
        rep["rise"] = [round(r, 2) for r in rises]

    # per-residue chi / pucker / chirality
    chi, puck, chir, inv = {}, {}, {}, []
    for i, r in enumerate(chain, start=1):
        c, P = chi_and_pucker(r)
        chi[i] = None if c is None else round(c, 1)
        puck[i] = None if P is None else round(P, 1)
        v = chiral_volume_c3(r)
        chir[i] = None if v is None else round(v, 2)
        # ALL FOUR stereocentres, not just C3'
        for centre, (val, ok) in chiral_volumes(r).items():
            if not ok:
                inv.append(f"{i}:{centre}:{val:.2f}")
    rep["chi"] = chi
    rep["pucker_P"] = puck
    rep["chiral_c3"] = chir
    rep["n_syn"] = sum(1 for v in chi.values() if v is not None and -90 <= v <= 90)
    rep["syn_residues"] = [i for i, v in chi.items() if v is not None and -90 <= v <= 90]
    rep["n_inverted_ribose"] = len(inv)
    rep["inverted_ribose"] = inv

    # register agreement with a hypothesis
    if expected_tetrads:
        exp = {tuple(sorted(t)) for t in expected_tetrads}
        got = {tuple(sorted(t)) for t in tets}
        rep["register_hit"] = len(exp & got)
        rep["register_n"] = len(exp)
        rep["register_exact"] = (exp == got)
    return rep


if __name__ == "__main__":
    import argparse, sys
    ap = argparse.ArgumentParser()
    ap.add_argument("pdbs", nargs="+")
    ap.add_argument("--expect", default=None,
                    help="semicolon-separated tetrads, e.g. '1,8,13,20;2,9,14,21;3,10,15,22'")
    a = ap.parse_args()
    exp = None
    if a.expect:
        exp = [tuple(int(x) for x in g.split(",")) for g in a.expect.split(";")]
    for p in a.pdbs:
        try:
            r = g4_report(p, exp)
        except DetectorError as e:
            print(f"{os.path.basename(p)}\tDETECTOR_ERROR\t{e}", file=sys.stderr)
            continue
        print(json.dumps(r, default=str))
