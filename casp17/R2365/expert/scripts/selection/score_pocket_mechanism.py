#!/usr/bin/env python3
"""Unified abstract-clause pre-screen for R2365 (10-10 GTP aptamer) holo predictions.

Turns the four clauses of the Wohnert-lab 10-10 abstract into per-prediction scores
so a large holo pool collapses to a mechanistically-consistent shortlist for expert
review. All scores run on a HOLO prediction (RNA chain A + GTP chain B res 1, with the
GTP guanine base atoms present). They are NECESSARY-NOT-SUFFICIENT geometric signatures
(consistency with the abstract, not GT correctness).

  #1  WC G.C pair  (GATE)        -- GTP guanine WC-edge -> a cytosine WC-edge,
                                    >=2 of 3 H-bonds (G.N1-C.N3, G.N2-C.O2, G.O6-C.N4) < 3.4 A.
                                    Pure geometry. The published recognition crux.
  #2  Hoogsteen/N7  (near-GATE)  -- a base donor/acceptor H-bonds the GTP guanine
                                    Hoogsteen edge (N7, O6), partner != the WC cytosine
                                    => a base TRIPLE. Class I: 7-methyl-GTP drops binding
                                    >1000x, so N7 engagement is functionally essential.
  #3  triplets/quartets +        -- DSSR multiplets (triplets/quartets) involving GTP or
      non-canonical (RANK)          in the pocket, + non-canonical LW pairs in the pocket,
                                    weighted by type DIVERSITY ("a variety of").
  #4  protonated adenine (FLAG)  -- NOT directly computable from static heavy-atom coords.
                                    Proxy only: pocket adenines whose N1 sits as an H-bond
                                    DONOR to a base acceptor (the A+.C / A+.G signature,
                                    geometrically satisfiable only if N1 is protonated).
                                    Reported as a column; never gates.

Funnel: gate on #1 -> rank survivors by #2 + alpha*(#3) -> #4 as a soft flag.

Pocket = RNA residues whose nearest atom is within POCKET_A (8 A) of any GTP base atom.

Usage:
  python score_pocket_mechanism.py                 # full holo pool, with DSSR
  python score_pocket_mechanism.py --no-dssr       # geometric clauses only (fast)
  python score_pocket_mechanism.py --glob '<glob>' # score an explicit set of PDBs
"""
import argparse
import glob
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

PROJ = "$NUCLEO_REPO/projects/CAMPAIGN"
DSSR = "x3dna-dssr"
OUT_TSV = "$NUCLEO_REPO/projects/CAMPAIGN/analysis/pocket_mechanism.tsv"

HB = 3.4          # H-bond heavy-atom cutoff (A)
POCKET_A = 8.0    # pocket radius around the GTP base (A)
ALPHA = 0.5       # weight of the DSSR (#3) term in the composite rank score

# GTP guanine WC edge / Hoogsteen edge atom names
GTP_WC = ("N1", "N2", "O6")      # WC-edge: donor N1, donor N2, acceptor O6
GTP_HOOG = ("N7", "O6")          # Hoogsteen edge: acceptor N7 (essential), acceptor O6
C_WC = ("N3", "O2", "N4")        # cytosine WC edge

# GTP base atoms (the recognition moiety); pocket measured against these
GTP_BASE = {"N9", "C8", "N7", "C5", "C6", "O6", "N1", "C2", "N2", "N3", "C4"}

# nucleobase polar atoms per residue (the H-bonding face; excludes sugar/phosphate)
BASE_POLAR = {
    "A": ("N1", "N3", "N6", "N7"),
    "G": ("N1", "N2", "N3", "N7", "O6"),
    "C": ("N3", "N4", "O2"),
    "U": ("N3", "O2", "O4"),
}


def parse_pdb(pdb):
    """Return (rna, gtp): rna = {resid:int -> {'res':name,'atoms':{atom:xyz},'b':[bf]}},
    gtp = {atom -> xyz}, gtp_b = list of GTP B-factors."""
    rna = {}
    gtp = {}
    gtp_b = []
    rna_b = []
    for l in open(pdb):
        if not l.startswith(("ATOM", "HETATM")):
            continue
        nm = l[12:16].strip()
        res = l[17:20].strip()
        rid = int(l[22:26])
        xyz = np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])
        bf = float(l[60:66])
        if res == "GTP":
            gtp[nm] = xyz
            gtp_b.append(bf)
        else:
            e = rna.setdefault(rid, {"res": res, "atoms": {}})
            e["atoms"][nm] = xyz
            rna_b.append(bf)
    return rna, gtp, gtp_b, rna_b


def d(a, b):
    return float(np.linalg.norm(a - b))


def base_polar_atoms(entry):
    """{atom -> xyz} for the nucleobase polar atoms of one RNA residue."""
    res = entry["res"]
    keep = BASE_POLAR.get(res, ())
    return {a: xyz for a, xyz in entry["atoms"].items() if a in keep}


# ring atoms for the base-plane fit (coplanarity of the GTP.C pair)
G_RING = ("N9", "C8", "N7", "C5", "C6", "N1", "C2", "N3", "C4")   # guanine (GTP)
C_RING = ("N1", "C2", "N3", "C4", "C5", "C6")                     # cytosine


def _plane_normal(atoms, names):
    P = np.array([atoms[n] for n in names if n in atoms])
    if len(P) < 3:
        return None
    return np.linalg.svd(P - P.mean(0))[2][-1]


def coplanarity_deg(gtp, cyt_atoms):
    """Angle (deg) between the GTP-guanine and cytosine ring planes. 0 = coplanar
    (ideal WC); a clean WC pair is < ~15 deg. Distorted/buckled pairs read higher."""
    ng = _plane_normal(gtp, G_RING)
    nc = _plane_normal(cyt_atoms, C_RING)
    if ng is None or nc is None:
        return 99.0
    return round(float(np.degrees(np.arccos(min(1.0, abs(float(np.dot(ng, nc))))))), 1)


def canon_wc_hbonds(gtp, cyt_atoms):
    """# of the 3 canonical WC H-bonds (G.N1-C.N3, G.N2-C.O2, G.O6-C.N4 < HB) + min dist,
    for a SPECIFIC cytosine. Used to describe the gate partner consistently."""
    if not all(k in gtp for k in GTP_WC) or not all(k in cyt_atoms for k in C_WC):
        return 0, 9e9
    d1 = d(gtp["N1"], cyt_atoms["N3"])
    d2 = d(gtp["N2"], cyt_atoms["O2"])
    d3 = d(gtp["O6"], cyt_atoms["N4"])
    return sum(x < HB for x in (d1, d2, d3)), round(min(d1, d2, d3), 2)


# ---------- clause #1: WC G.C pair (gate) ----------
def clause1_wc(rna, gtp):
    """Best cytosine WC partner for the GTP guanine WC edge."""
    if not all(k in gtp for k in GTP_WC):
        return None
    best = None  # (nhb, mind, cyt_resid, (d1,d2,d3))
    for rid, e in rna.items():
        if e["res"] != "C":
            continue
        at = e["atoms"]
        if not all(k in at for k in C_WC):
            continue
        d1 = d(gtp["N1"], at["N3"])
        d2 = d(gtp["N2"], at["O2"])
        d3 = d(gtp["O6"], at["N4"])
        nhb = sum(x < HB for x in (d1, d2, d3))
        mind = min(d1, d2, d3)
        if best is None or nhb > best[0] or (nhb == best[0] and mind < best[1]):
            best = (nhb, mind, rid, (d1, d2, d3))
    return best


# ---------- clause #2: Hoogsteen/N7 (near-gate) ----------
def clause2_hoogsteen(rna, gtp, wc_cyt):
    """Closest non-WC base polar atom to GTP N7 and O6; count Hoogsteen H-bonds.
    Returns (hoog_nhb, n7_partner, n7_dist, o6_partner, o6_dist)."""
    if "N7" not in gtp:
        return 0, "-", 99.0, "-", 99.0
    best = {"N7": (99.0, "-"), "O6": (99.0, "-")}
    for rid, e in rna.items():
        if rid == wc_cyt:                 # exclude the WC cytosine partner
            continue
        for a, xyz in base_polar_atoms(e).items():
            for hatom in GTP_HOOG:
                if hatom not in gtp:
                    continue
                dd = d(gtp[hatom], xyz)
                if dd < best[hatom][0]:
                    best[hatom] = (dd, f"{e['res']}{rid}.{a}")
    n7_d, n7_p = best["N7"]
    o6_d, o6_p = best["O6"]
    hoog_nhb = int(n7_d < HB) + int(o6_d < HB)
    return hoog_nhb, n7_p, round(n7_d, 2), o6_p, round(o6_d, 2)


# ---------- pocket ----------
def pocket_resids(rna, gtp):
    """RNA resids whose nearest atom is within POCKET_A of any GTP base atom."""
    gbase = np.array([gtp[a] for a in GTP_BASE if a in gtp])
    if len(gbase) == 0:
        return set()
    out = set()
    for rid, e in rna.items():
        ats = np.array(list(e["atoms"].values()))
        # min pairwise distance residue-atoms <-> GTP base atoms
        dmin = np.min(np.linalg.norm(ats[:, None, :] - gbase[None, :, :], axis=-1))
        if dmin < POCKET_A:
            out.add(rid)
    return out


# ---------- clause #4: protonated-A proxy (flag) ----------
def clause4_protonated_a(rna, pocket):
    """Pocket adenines whose N1 acts as an H-bond donor to a base acceptor on
    another residue (A+.C / A+.G signature). Returns (count, [resids])."""
    # acceptor atoms by residue type (lone-pair bearers)
    acc = {"A": ("N1", "N3", "N7"), "G": ("O6", "N3", "N7"),
           "C": ("O2", "N3"), "U": ("O2", "O4")}
    hits = []
    for rid in pocket:
        e = rna.get(rid)
        if not e or e["res"] != "A" or "N1" not in e["atoms"]:
            continue
        n1 = e["atoms"]["N1"]
        donor_ok = False
        for rid2, e2 in rna.items():
            if rid2 == rid:
                continue
            for a in acc.get(e2["res"], ()):
                if a in e2["atoms"] and d(n1, e2["atoms"][a]) < HB:
                    donor_ok = True
                    break
            if donor_ok:
                break
        if donor_ok:
            hits.append(rid)
    return len(hits), sorted(hits)


# ---------- constraint satisfaction (steered preds): did the GTP go where steered? ----------
CANDIDATE_CYT = (13, 14, 17, 19, 42, 43, 46)


def constraint_satisfaction(rna, gtp, target_site):
    """Did the GTP guanine BASE actually land on the steered cytosine C_k?

    Mirrors the imposed +1 contact (GTP base atoms <-> cytosine centre/C1'). For each
    candidate cytosine, take the min distance from any GTP base atom to its C1'; the
    target is "satisfied" when C_k is the closest candidate (the model obeyed the steer).
    Returns (realized_site, target_d, nearest_d, constraint_ok) where:
      realized_site = candidate cytosine the GTP base is actually closest to
      target_d      = GTP-base -> C_k.C1' distance (the steered target)
      nearest_d     = GTP-base -> realized_site distance
      constraint_ok = 1 iff realized_site == target_site
    """
    gbase = [gtp[a] for a in GTP_BASE if a in gtp]
    if not gbase:
        return "", 99.0, 99.0, 0
    dists = {}
    for c in CANDIDATE_CYT:
        e = rna.get(c)
        if e is None or e["res"] != "C":
            continue
        ref = e["atoms"].get("C1'")
        if ref is not None:
            dists[c] = min(d(g, ref) for g in gbase)
        elif e["atoms"]:
            atoms = list(e["atoms"].values())
            dists[c] = min(min(d(g, a) for a in atoms) for g in gbase)
    if not dists:
        return "", 99.0, 99.0, 0
    realized = min(dists, key=dists.get)
    target_d = round(dists.get(target_site, 99.0), 2)
    nearest_d = round(dists[realized], 2)
    return realized, target_d, nearest_d, int(realized == target_site)


# ---------- clause #3: DSSR multiplets + non-canonical ----------
def run_dssr(pdb):
    pdb = os.path.abspath(pdb)   # DSSR runs with cwd=tempdir; relative input would not resolve
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "out.txt")
        try:
            subprocess.run([DSSR, f"-i={pdb}", f"-o={out}", "--more"],
                           cwd=td, capture_output=True, timeout=180)
            return open(out).read() if os.path.exists(out) else ""
        except Exception as e:
            return f"(DSSR error: {e})"


def _nt_resid(tok):
    """'A.G22' / 'B.GTP1' -> ('A', 'G', 22) ; GTP -> chain 'B'."""
    m = re.match(r"([A-Za-z0-9]+)\.([A-Za-z]+)(\d+)", tok)
    if not m:
        return None
    return m.group(1), m.group(2), int(m.group(3))


def clause3_dssr(txt, pocket):
    """Parse DSSR text. pocket = set of RNA resids (chain A). Returns dict of #3 features."""
    # --- multiplets ---
    mults = []  # (size, [tokens], gtp_in)
    m = re.search(r"List of (\d+) multiplets", txt)
    if m:
        block = txt[m.end():]
        for line in block.splitlines():
            mm = re.match(r"\s*\d+\s+nts=(\d+)\s+\S+\s+([\w.,]+)", line)
            if mm:
                size = int(mm.group(1))
                toks = mm.group(2).split(",")
                gtp_in = any("GTP" in t for t in toks)
                mults.append((size, toks, gtp_in))
            elif line.startswith("****") and mults:
                break

    def mult_in_pocket(toks):
        for t in toks:
            p = _nt_resid(t)
            if p and ("GTP" in t or (p[0] == "A" and p[2] in pocket)):
                return True
        return False

    n_mult_pocket = sum(1 for s, t, g in mults if mult_in_pocket(t))
    gtp_mults = [(s, t) for s, t, g in mults if g]
    gtp_in_mult = len(gtp_mults) > 0
    gtp_mult_size = max((s for s, t in gtp_mults), default=0)

    # --- base pairs: non-canonical (LW/name) + the authoritative GTP.C call ---
    noncanon = []   # (token1, token2, lw, name)
    gtp_bps = []    # every base pair DSSR forms with the GTP: (partner, name, saenger, lw)
    m = re.search(r"List of (\d+) base pairs", txt)
    if m:
        block = txt[m.end():]
        for line in block.splitlines():
            if line.startswith("****"):
                break
            # "   1 A.G1           A.C60          G-C WC          19-XIX    cWW  cW-W"
            mm = re.match(r"\s*\d+\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)", line)
            if not mm:
                continue
            t1, t2, bp, name, saenger, lw, dssr = mm.groups()
            if "GTP" in t1 or "GTP" in t2:
                partner = t2 if "GTP" in t1 else t1
                gtp_bps.append((partner, name, saenger, lw))
            is_canon = name.upper() in ("WC",) or "WOBBLE" in name.upper() or lw == "cWW"
            if is_canon:
                continue
            # in pocket if either partner is GTP or a pocket RNA residue
            def in_pk(t):
                p = _nt_resid(t)
                return p is not None and ("GTP" in t or (p[0] == "A" and p[2] in pocket))
            if in_pk(t1) or in_pk(t2):
                noncanon.append((t1, t2, lw, name))

    n_noncanon_pocket = len(noncanon)
    noncanon_div = len(set(lw for _, _, lw, _ in noncanon))

    # authoritative WC gate (#1): DSSR calls a cWW pair between GTP and a cytosine.
    # quality flag = DSSR's geometric sub-class (WC = clean Saenger-XIX, ~Wobble/-- = distorted).
    dssr_wc_cyt, dssr_wc_lw, dssr_wc_quality = 0, "na", "na"
    for partner, name, saenger, lw in gtp_bps:
        p = _nt_resid(partner)
        if p and p[1] == "C" and lw == "cWW":
            dssr_wc_cyt = p[2]
            dssr_wc_lw = lw
            dssr_wc_quality = "WC" if name.upper() == "WC" else (
                "wobble" if "WOBBLE" in name.upper() else "distorted")
            break

    return dict(n_mult_pocket=n_mult_pocket, gtp_in_mult=int(gtp_in_mult),
                gtp_mult_size=gtp_mult_size, n_noncanon_pocket=n_noncanon_pocket,
                noncanon_div=noncanon_div, dssr_wc_cyt=dssr_wc_cyt,
                dssr_wc_lw=dssr_wc_lw, dssr_wc_quality=dssr_wc_quality)


# ---------- per-prediction driver ----------
def parse_meta(pdb):
    """Extract (pool, site, msa, repel, ckpt, seed, sample) from a prediction path.
    Handles both the new steered pool and the legacy 20260601 holo pool."""
    seed = (re.search(r"seed_(\d+)", pdb) or [None, "?"])
    seed = seed.group(1) if hasattr(seed, "group") else "?"
    samp = (re.search(r"sample_(\d+)", pdb) or [None, "?"])
    samp = samp.group(1) if hasattr(samp, "group") else "?"
    ma = re.search(r"/R2365_C(\d+)_(GC|CG)/", pdb)
    if ma:                                   # atom-template pool (repel field reused for GC/CG)
        return dict(pool="atomtpl", site=int(ma.group(1)), msa="on", repel=ma.group(2),
                    ckpt="ITT_contact", seed=seed, sample=samp)
    mi = re.search(r"/infer(_tpl)?_outputs/C(\d+)", pdb)
    if mi:                                   # ITT pool (per-site overfit, MSA on; +/- atom tpl)
        tpl = "_tpl" if mi.group(1) else ""
        return dict(pool="itt", site=int(mi.group(2)), msa="on", repel=tpl.strip("_"),
                    ckpt=f"ITT_C{mi.group(2)}{tpl}", seed=seed, sample=samp)
    ms = re.search(r"/R2365_C(\d+)_msa(on|off)_(repel|norepel)/", pdb)
    if ms:                                   # steered pool
        site, msa, repel = ms.group(1), ms.group(2), ms.group(3)
        mck = re.search(r"/(ITT_contact|A1_complex_no_tpl|A2_complex_tpl)/R2365/seed", pdb)
        ck = (mck.group(1) if mck else "?").replace("_complex", "")
        return dict(pool="steered", site=int(site), msa=msa, repel=repel,
                    ckpt=ck, seed=seed, sample=samp)
    # legacy 20260601 pool (no steering, site/repel undefined)
    mck = re.search(r"/(A\d_complex[^/]*)/R2365/seed", pdb)
    ck = (mck.group(1) if mck else "?").replace("_complex", "")
    return dict(pool="existing", site="", msa=("on" if "msaon" in pdb else "off"),
                repel="", ckpt=ck, seed=seed, sample=samp)


def pred_id(pdb):
    m = parse_meta(pdb)
    if m["pool"] == "atomtpl":
        return f"atpl/C{m['site']}/{m['repel']}/s{m['seed']}/x{m['sample']}"
    if m["pool"] == "itt":
        suf = "+tpl" if m["repel"] == "tpl" else ""
        return f"itt{suf}/C{m['site']}/s{m['seed']}/x{m['sample']}"
    if m["pool"] == "steered":
        return f"C{m['site']}/{m['repel']}/msa{m['msa']}/{m['ckpt']}/s{m['seed']}/x{m['sample']}"
    return f"msa{m['msa']}/{m['ckpt']}/s{m['seed']}/x{m['sample']}"


def score_one(pdb, do_dssr=True):
    rna, gtp, gtp_b, rna_b = parse_pdb(pdb)
    if not all(k in gtp for k in GTP_WC):
        return None  # apo / missing GTP base
    c1 = clause1_wc(rna, gtp)
    if c1 is None:
        return None
    g_nhb, g_mind, wc_cyt, _ = c1            # geometric-best cytosine (companion)

    pocket = pocket_resids(rna, gtp)
    n_protA, protA = clause4_protonated_a(rna, pocket)

    feat = dict(n_mult_pocket=0, gtp_in_mult=0, gtp_mult_size=0, n_noncanon_pocket=0,
                noncanon_div=0, dssr_wc_cyt=0, dssr_wc_lw="na", dssr_wc_quality="na")
    if do_dssr:
        feat = clause3_dssr(run_dssr(pdb), pocket)

    # GATE (#1): intersect the two detectors -- more robust than either alone.
    #  DSSR cWW-to-a-cytosine  : validates a coplanar WC-oriented G.C, recognizes GTP,
    #                            rejects G.G/Hoogsteen mis-pairs and non-cytosine partners.
    #  geometric wc_nhb >= 1   : requires >=1 real WC H-bond, killing DSSR's orientation-
    #                            only over-calls (its "distorted" cWW with d(C1'-C1')~12 A
    #                            and only a questionable donor-donor contact, no WC H-bond).
    # Without DSSR, fall back to the geometric test alone (>=2 of 3 H-bonds).
    # candidate gate partner = DSSR's cytosine (if it called one), else geometric-best.
    cand = feat["dssr_wc_cyt"] if (do_dssr and feat["dssr_wc_cyt"] > 0) else wc_cyt
    # describe THAT partner consistently (wc_nhb/wc_mind/coplanar all on wc_cyt_gate, not
    # the geometric-best one, which can differ when DSSR and geometry disagree).
    if cand in rna and rna[cand]["res"] == "C":
        wc_nhb, wc_mind = canon_wc_hbonds(gtp, rna[cand]["atoms"])
        coplanar = coplanarity_deg(gtp, rna[cand]["atoms"])
    else:
        wc_nhb, wc_mind, coplanar = g_nhb, g_mind, 99.0
    if do_dssr:
        gate = int(feat["dssr_wc_cyt"] > 0 and wc_nhb >= 1)  # DSSR cWW + a real WC H-bond
        wc_cyt_gate = cand
    else:
        gate = int(wc_nhb >= 2)
        wc_cyt_gate = wc_cyt

    # clause #2 excludes the WC cytosine partner from the Hoogsteen search
    hoog_nhb, n7_p, n7_d, o6_p, o6_d = clause2_hoogsteen(rna, gtp, wc_cyt_gate)

    # clean WC (Saenger-XIX) is the published recognition mode; reward it over a wobble.
    qbonus = {"WC": 1.0, "wobble": 0.3, "distorted": 0.0, "na": 0.0}[feat["dssr_wc_quality"]]
    # composite rank score (only meaningful for gated preds; computed for all)
    rank = hoog_nhb + qbonus + ALPHA * (feat["n_mult_pocket"] + feat["noncanon_div"]) \
        + feat["gtp_in_mult"]

    meta = parse_meta(pdb)
    # constraint satisfaction (steered preds only): did the GTP base land on the steered C_k?
    realized_site, target_d, nearest_d, constraint_ok = "", "", "", ""
    if meta["site"] != "":
        realized_site, target_d, nearest_d, constraint_ok = \
            constraint_satisfaction(rna, gtp, meta["site"])
    return dict(
        pred_id=pred_id(pdb),
        site=meta["site"], repel=meta["repel"], msa=meta["msa"], ckpt=meta["ckpt"],
        # constraint_ok = GTP base actually closest to the steered C_k (model obeyed the steer)
        realized_site=realized_site, target_d=target_d, nearest_d=nearest_d,
        constraint_ok=constraint_ok,
        # on_target = the steered run committed a genuine GTP-WC pair to its INTENDED cytosine
        on_target=int(gate == 1 and meta["site"] != "" and wc_cyt_gate == meta["site"]),
        pdb=pdb,
        plddt_rna=round(float(np.mean(rna_b)), 1) if rna_b else 0.0,
        plddt_gtp=round(float(np.mean(gtp_b)), 1) if gtp_b else 0.0,
        gate=gate,
        wc_cyt=wc_cyt_gate,
        wc_qual=feat["dssr_wc_quality"],
        dssr_wc_cyt=feat["dssr_wc_cyt"],
        geom_cyt=wc_cyt,
        wc_nhb=wc_nhb,            # # of 3 canonical WC H-bonds (<3.4 A)
        coplanar=coplanar,       # guanine/cytosine ring-plane angle (deg); <15 = clean
        # clean_wc = a geometrically clean WC pair: all 3 canonical H-bonds AND near-planar
        clean_wc=int(wc_nhb >= 3 and coplanar < 20),
        wc_mind=round(wc_mind, 2),
        hoog_nhb=hoog_nhb,
        n7_partner=n7_p,
        n7_d=n7_d,
        o6_partner=o6_p,
        o6_d=o6_d,
        gtp_in_mult=feat["gtp_in_mult"],
        gtp_mult_size=feat["gtp_mult_size"],
        n_mult_pocket=feat["n_mult_pocket"],
        n_noncanon=feat["n_noncanon_pocket"],
        noncanon_div=feat["noncanon_div"],
        n_protA=n_protA,
        protA=";".join(map(str, protA)),
        rank=round(rank, 2),
    )


def default_glob():
    pats = []
    for pool in ("fleet_outputs_ahs_msaon", "fleet_outputs_ahs"):
        for ck in ("A1_complex_no_tpl", "A2_complex_tpl"):
            pats += glob.glob(
                f"{PROJ}/{pool}/R2365/{ck}/R2365/seed_*/predictions/*_sample_*.pdb")
    return sorted(set(pats))


STEERED = "$NUCLEO_REPO/projects/CAMPAIGN/fleet_outputs"


def steered_glob():
    return sorted(set(glob.glob(
        f"{STEERED}/R2365_C*_msa*_*/R2365/*/R2365/seed_*/predictions/*_sample_*.pdb")))


COLS = ["pred_id", "site", "repel", "msa", "ckpt", "realized_site", "target_d",
        "nearest_d", "constraint_ok", "on_target", "gate", "clean_wc", "coplanar",
        "wc_cyt", "wc_qual", "geom_cyt", "wc_nhb", "wc_mind", "hoog_nhb", "n7_partner",
        "n7_d", "o6_partner", "o6_d", "gtp_in_mult", "gtp_mult_size", "n_mult_pocket",
        "n_noncanon", "noncanon_div", "n_protA", "protA", "plddt_rna", "plddt_gtp",
        "rank", "pdb"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default=None, help="explicit PDB glob (default: legacy holo pool)")
    ap.add_argument("--steered", action="store_true",
                    help="score the new 7-site steered pool (fleet_outputs/R2365_C*_msa*_*)")
    ap.add_argument("--both", action="store_true", help="score steered + legacy pools together")
    ap.add_argument("--no-dssr", action="store_true", help="skip DSSR clause #3 (fast)")
    ap.add_argument("--out", default=OUT_TSV)
    ap.add_argument("--workers", type=int, default=min(48, os.cpu_count() or 8))
    args = ap.parse_args()

    if args.glob:
        files = sorted(glob.glob(args.glob))
    elif args.both:
        files = sorted(set(steered_glob()) | set(default_glob()))
    elif args.steered:
        files = steered_glob()
    else:
        files = default_glob()
    do_dssr = not args.no_dssr
    print(f"scoring {len(files)} predictions (DSSR={'on' if do_dssr else 'off'}, "
          f"workers={args.workers})", file=sys.stderr)

    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(score_one, f, do_dssr): f for f in files}
        for fu in as_completed(futs):
            r = fu.result()
            if r is not None:
                rows.append(r)
    print(f"{len(rows)} holo predictions scored", file=sys.stderr)

    # rank: gated first, then by composite rank, then plddt
    rows.sort(key=lambda r: (-r["gate"], -r["rank"], -r["plddt_rna"]))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        fh.write("\t".join(COLS) + "\n")
        for r in rows:
            fh.write("\t".join(str(r[c]) for c in COLS) + "\n")

    # console summary
    n_gate = sum(r["gate"] for r in rows)
    by_c = {}
    for r in rows:
        if r["gate"]:
            by_c[r["wc_cyt"]] = by_c.get(r["wc_cyt"], 0) + 1
    gate_auth = "DSSR cWW" if not args.no_dssr else "geometric >=2 H-bonds"
    print(f"\n=== {n_gate}/{len(rows)} holo preds pass the WC gate (#1; authority: {gate_auth}) ===")
    print(f"WC partner cytosine -> # gated preds: "
          f"{sorted(by_c.items(), key=lambda x: -x[1])}")
    qc = {}
    for r in rows:
        if r["gate"]:
            qc[r["wc_qual"]] = qc.get(r["wc_qual"], 0) + 1
    print(f"WC geometry quality among gated: {qc}\n")
    disp = ["pred_id", "wc_cyt", "wc_qual", "wc_nhb", "wc_mind", "hoog_nhb", "n7_partner",
            "n7_d", "gtp_in_mult", "gtp_mult_size", "n_mult_pocket", "n_noncanon",
            "noncanon_div", "n_protA", "plddt_rna", "rank"]
    w = {c: max(len(c), max((len(str(r[c])) for r in rows), default=0)) for c in disp}
    print(" ".join(f"{c:>{w[c]}}" for c in disp))
    print("-" * (sum(w.values()) + len(disp)))
    prev_gate = 1
    shown = 0
    for r in rows:
        if prev_gate and not r["gate"]:
            print("- - - WC gate boundary (below: not gated) - - -")
        prev_gate = r["gate"]
        print(" ".join(f"{str(r[c]):>{w[c]}}" for c in disp))
        shown += 1
        if shown >= 45 and not r["gate"]:
            print(f"... ({len(rows) - shown} more non-gated rows in TSV)")
            break
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
