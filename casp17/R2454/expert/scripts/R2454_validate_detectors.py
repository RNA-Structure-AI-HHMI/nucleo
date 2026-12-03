#!/usr/bin/env python3
"""Validate every R2454_g4 detector convention BEFORE it is used to score anything.

Each check is an assertion against an external authority -- deposited coordinates,
a published assignment, or DSSR -- not against our own expectations. A convention
that cannot be validated must not be used to gate a submission.

Run:  python3 R2454_validate_detectors.py
"""
from __future__ import annotations
import glob, json, os, subprocess, sys, tempfile
import numpy as np, gemmi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import R2454_g4 as G

PROJ = "$NUCLEO_REPO/projects/CAMPAIGN"
MODELS = f"{PROJ}/expert_review/models"
DONORS = f"{PROJ}/templates/donors"
DSSR = os.environ.get("DSSR_BIN", "x3dna-dssr")

# The three deposited BCL2Q siblings fold tract 2 = G9-G10-G11 (no 11A), so their
# register differs from R2454's by one position in tract 2.
SIB_REGISTER = ((1, 9, 13, 20), (2, 10, 14, 21), (3, 11, 15, 22))
SIBLINGS = ("7Q6L", "7Q48", "7QA2")

FAILURES, CHECKS = [], []


def check(name, ok, detail=""):
    CHECKS.append((name, ok, detail))
    if not ok:
        FAILURES.append(name)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))


def sibling_frames():
    """Yield (pdb_id, model_index, chain) for all 60 deposited NMR frames."""
    for pid in SIBLINGS:
        st = gemmi.read_structure(f"{MODELS}/{pid}.cif")
        st.setup_entities()
        for i, m in enumerate(st, 1):
            yield pid, i, m[0]


def run_dssr(path):
    with tempfile.TemporaryDirectory() as d:
        p = subprocess.run([DSSR, f"-i={os.path.abspath(path)}", "--json", "--more"],
                           cwd=d, capture_output=True, text=True, timeout=300)
        if not p.stdout.strip():
            raise RuntimeError(f"DSSR produced no output for {path}: {p.stderr[:200]}")
        return json.loads(p.stdout)


# ---------------------------------------------------------------------------
def v1_sequence_guard():
    print("\n1. Sequence guard -- an R2453 model must be REJECTED, not measured")
    r53 = f"{MODELS}/R2453_expert_rank_01.pdb"
    r54 = f"{MODELS}/R2454_expert_rank_01.pdb"
    try:
        G.load_chain(r53)
        check("R2453 model rejected by sequence guard", False, "it was ACCEPTED")
    except G.DetectorError:
        check("R2453 model rejected by sequence guard", True)
    try:
        _, seq = G.load_chain(r54)
        check("R2454 model accepted", seq == G.TARGET_SEQ, seq)
    except G.DetectorError as e:
        check("R2454 model accepted", False, str(e)[:80])


def v2_chi_convention():
    print("\n2. Glycosidic chi -- syn window calibrated on published syn/anti guanines")
    syn_chi = []
    path = f"{DONORS}/syn_bases.cif"
    if os.path.exists(path):
        st = gemmi.read_structure(path)
        st.setup_entities()
        for m in st:
            for ch in m:
                for r in ch:
                    try:
                        syn_chi.append(G.glycosidic_chi(r))
                    except G.DetectorError:
                        pass
    anti_chi = []
    for pid, mi, ch in sibling_frames():
        for r in (3, 11, 15, 22):
            anti_chi.append(G.glycosidic_chi(G._res(ch, r)))
    pos = [c for c in syn_chi if c >= 0]
    neg = [c for c in syn_chi if c < 0]
    check(f"donor bases with positive chi (n={len(pos)}) classified syn",
          bool(pos) and all(G.is_syn(c) for c in pos),
          f"range [{min(pos):.0f},{max(pos):.0f}]" if pos else "NO DONOR FILE")
    check(f"donor bases with negative chi (n={len(neg)}) flagged AMBIGUOUS, not syn",
          bool(neg) and all(G.is_ambiguous_chi(c) for c in neg),
          f"range [{min(neg):.0f},{max(neg):.0f}] -- DSSR calls these anti; "
          f"the R2453 library calls them syn. We refuse to decide." if neg else "")
    ok_anti = all(G.classify_chi(c) == "anti" for c in anti_chi)
    gap_lo = max([c for c in anti_chi if c < 0], default=float("-inf"))
    check(f"deposited core guanines (n={len(anti_chi)}) all classified anti", ok_anti,
          f"closest to any non-anti window: {gap_lo:.0f} deg")


def v3_pucker_convention():
    print("\n3. Sugar pucker -- 7Q48 G11 is published C2'-endo; all other core G are not")
    counts, which, g11 = [], {}, []
    for pid, mi, ch in sibling_frames():
        core = [r for t in SIB_REGISTER for r in t]
        n = 0
        for r in core:
            P, nm = G.sugar_pucker(G._res(ch, r))
            if G.is_c2endo(P, nm):
                n += 1
                which[r] = which.get(r, 0) + 1
            if r == 11:
                g11.append(P)
        counts.append(n)
    check("every deposited frame has exactly ONE core C2'-endo guanine",
          set(counts) == {1}, f"counts observed: {sorted(set(counts))}")
    check("and it is G11 in all 60 frames", which == {11: 60}, str(which))
    check("G11 phase P is in the C2'-endo domain", all(144 <= p < 180 for p in g11),
          f"P = {np.mean(g11):.1f} +- {np.std(g11):.1f}")
    # amplitude sanity
    numax = [G.sugar_pucker(G._res(ch, r))[1]
             for pid, mi, ch in sibling_frames() for r in (3, 11, 15, 22)]
    check("no degenerate (flat) sugar rings in the reference",
          min(numax) >= G.NUMAX_MIN, f"nu_max range [{min(numax):.1f},{max(numax):.1f}]")


def v4_hoogsteen():
    print("\n4. Hoogsteen network -- every deposited frame must close all 24 bonds")
    tot, mind = [], []
    for pid, mi, ch in sibling_frames():
        n = 0
        for t in SIB_REGISTER:
            c, cyc, mean_d = G.count_hoogsteen(ch, t)
            n += c
            res = {r: G._res(ch, r) for r in t}
            for k in range(4):
                i, j = cyc[k], cyc[(k + 1) % 4]
                for a, b in (("N1", "O6"), ("N2", "N7")):
                    pa, pb = G._atom(res[i], a), G._atom(res[j], b)
                    if pa is not None and pb is not None:
                        d = float(np.linalg.norm(pa - pb))
                        if d <= G.HB_MAX:
                            mind.append(d)
        tot.append(n)
    check("all 60 deposited frames give 24/24", set(tot) == {24}, f"observed {sorted(set(tot))}")
    check(f"lower bound {G.HB_MIN} A excludes no real bond",
          min(mind) >= G.HB_MIN, f"shortest deposited bond {min(mind):.2f} A")


def v5_areas_and_taper():
    print("\n5. Tetrad area / taper -- reproduce the deposited reference envelope")
    A = []
    for pid, mi, ch in sibling_frames():
        A.append(G.stack_geometry(ch, register=SIB_REGISTER)["areas"])
    A = np.array(A)
    exp = (52.87, 50.23, 42.25)
    ok = all(abs(A[:, i].mean() - exp[i]) < 0.05 for i in range(3))
    check("layer areas reproduce the published reference",
          ok, f"measured {A[:,0].mean():.2f}/{A[:,1].mean():.2f}/{A[:,2].mean():.2f} "
              f"vs {exp[0]}/{exp[1]}/{exp[2]}")
    taper = A[:, 0] - A[:, 2]
    check("taper envelope is tight enough to gate on",
          taper.std() < 1.0, f"L1-L3 = {taper.mean():.2f} +- {taper.std():.2f} "
                             f"[{taper.min():.2f},{taper.max():.2f}]")
    global REF
    REF = dict(areas=[float(A[:, i].mean()) for i in range(3)],
               areas_sd=[float(A[:, i].std()) for i in range(3)],
               taper_mean=float(taper.mean()), taper_sd=float(taper.std()),
               taper_min=float(taper.min()), taper_max=float(taper.max()))


def v6_planarity_envelope():
    print("\n6. Planarity envelope -- measured, not assumed")
    rms, tilt = [], []
    for pid, mi, ch in sibling_frames():
        for L in G.stack_geometry(ch, register=SIB_REGISTER)["layers"]:
            rms.append(L["planarity_rms"]); tilt.append(L["max_tilt"])
    check("36-atom ring RMS envelope established", True,
          f"max {max(rms):.3f} A (mean {np.mean(rms):.3f})")
    check("base-tilt envelope established", True,
          f"max {max(tilt):.1f} deg (mean {np.mean(tilt):.1f})")
    REF["planarity_rms_max"] = float(max(rms))
    REF["max_tilt_max"] = float(max(tilt))


def v7_stereochemistry():
    print("\n7. Ribose stereochemistry -- zero inversions in deposited coordinates")
    bad = []
    for pid, mi, ch in sibling_frames():
        for i in range(1, len(ch) + 1):
            b = G.inverted_stereocentres(G._res(ch, i))
            if b:
                bad.append((pid, mi, i, b))
    check("all four stereocentres correct in all 60 frames x 22 residues",
          not bad, f"{len(bad)} violations" if bad else "0 violations / 1320 residues")


def v8_strict_pentad_rejects_artifact():
    print("\n8. Strict pentad check -- must REJECT the two DSSR multiplet artifacts")
    sp = "$SCRATCH_DIR"
    ch, _ = G.load_chain(f"{sp}/ahs/base_rank5.pdb")
    r = G.strict_pentad(ch, 0, 11)
    check("A11 in base_rank5 is NOT a pentad", not r["is_pentad"],
          f"out-of-plane {r['out_of_plane']:+.2f} A, tilt {r['tilt']:.0f} deg, "
          f"lateral {r['lateral']:.2f} A, {r['n_hbonds']} H-bonds")
    st = gemmi.read_structure(f"{MODELS}/7QA2.cif"); st.setup_entities()
    ch2 = st[0][0]
    r2 = G.strict_pentad(ch2, 2, 16, register=SIB_REGISTER)
    check("A16 in 7QA2 is NOT a pentad (it is a cap)", not r2["is_pentad"],
          f"out-of-plane {r2['out_of_plane']:+.2f} A, tilt {r2['tilt']:.0f} deg, "
          f"{r2['n_hbonds']} H-bonds")
    cap = G.cap_geometry(ch2, 16, face="3p", register=SIB_REGISTER)
    check("...and IS detected as a 3'-face cap", cap["height"] > 3.0 and cap["lateral"] < 4.0,
          f"height {cap['height']:+.2f} A, lateral {cap['lateral']:.2f} A")


def v9_dssr_crosscheck():
    print("\n9. DSSR cross-check -- independent tool must agree on tetrads/syn/pucker")
    sp = "$SCRATCH_DIR"
    files = sorted(glob.glob(f"{sp}/ahs/*.pdb"))
    if not files:
        check("DSSR cross-check", False, "no staged AHS models found")
        return
    dis_t, dis_s, dis_p, n = [], [], [], 0
    for f in files:
        ch, _ = G.load_chain(f)
        js = run_dssr(f)
        dt = set()
        for t in js.get("G4tetrads", []):
            nts = t.get("nts_long") or t.get("nts_short") or ""
            ids = tuple(sorted(int("".join(c for c in tok.split(".")[-1] if c.isdigit()))
                               for tok in str(nts).split(",") if tok.strip()))
            if len(ids) == 4:
                dt.add(ids)
        if dt != {tuple(sorted(t)) for t in G.REGISTER}:
            dis_t.append((os.path.basename(f), sorted(dt)))
        for nt in js.get("nts", []):
            num = nt.get("nt_resnum")
            if num is None or not 1 <= num <= 22:
                continue
            res = G._res(ch, num)
            n += 1
            # `form` is BASE-PAIR form (A/B/Z), NOT the glycosidic state -- consulting it
            # here was a bug. Only `glyco_bond` carries DSSR's syn/anti call.
            chi_v = G.glycosidic_chi(res)
            ours = G.classify_chi(chi_v)
            theirs = (nt.get("glyco_bond") or "").strip().lower()
            if theirs in ("syn", "anti") and ours != "ambiguous" and ours != theirs:
                dis_s.append((os.path.basename(f), num, round(chi_v, 1), theirs, ours))
            P, nm = G.sugar_pucker(res)
            theirs_p = (nt.get("puckering") or "").strip()
            ours_p = "C2'-endo" if G.is_c2endo(P, nm) else None
            if ours_p and theirs_p and theirs_p != "C2'-endo":
                dis_p.append((os.path.basename(f), num, round(P, 1), theirs_p))
    check(f"tetrad/register agrees with DSSR on all {len(files)} models", not dis_t, str(dis_t)[:160])
    check(f"syn/anti agrees with DSSR on all {n} non-ambiguous residues", not dis_s, str(dis_s)[:200])
    check(f"our C2'-endo calls are a subset of DSSR's", not dis_p, str(dis_p)[:160])


if __name__ == "__main__":
    REF = {}
    print("=" * 78)
    print("R2454 detector validation")
    print("=" * 78)
    v1_sequence_guard()
    v2_chi_convention()
    v3_pucker_convention()
    v4_hoogsteen()
    v5_areas_and_taper()
    v6_planarity_envelope()
    v7_stereochemistry()
    v8_strict_pentad_rejects_artifact()
    v9_dssr_crosscheck()
    print("\n" + "=" * 78)
    print(f"{len(CHECKS) - len(FAILURES)}/{len(CHECKS)} checks passed")
    if FAILURES:
        print("FAILED: " + "; ".join(FAILURES))
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "..", "research", "R2454_reference_envelope.json")
    json.dump(REF, open(out, "w"), indent=1)
    print(f"reference envelope -> {os.path.normpath(out)}")
    sys.exit(1 if FAILURES else 0)
