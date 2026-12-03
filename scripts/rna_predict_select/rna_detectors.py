#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Stanford University and Howard Hughes Medical Institute. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""rna_detectors: a reusable RNA geometric-feature detector library.

The primitives behind per-target scorers (pseudoknot / A-minor, quadruplex, ligand stacking and
pocket), so a per-target scorer is a thin clause SPEC instead of a copy with hardcoded residue lists.

Design principle: **detectors combine DSSR (authoritative pair/multiplet/stack annotation) with direct
geometry (register-specific, transparent).** The pair, A-minor and multiplet detectors accept either
source (DSSR catches non-canonical pairings the geometric WC table misses), stacked_pair is geometric,
and ligand_sandwich reads DSSR's stack list. Detectors take feature positions as ARGUMENTS, so check
that a clause fires on a reference structure before you trust it on the pool.

Numbering: detectors use the prediction's own residue numbering (1-based author resid). The caller
supplies positions in that numbering (the brief's clause spec). A structure with one RNA chain is
keyed by resid; one with several RNA chains is keyed (chain, resid), and its positions must be
written [chain, resid] (a bare resid raises, since it would be ambiguous). DSSR results use the same
keys.

Dependencies: numpy (required); x3dna-dssr binary (optional: without it the DSSR-backed detectors use
geometry alone and ligand_sandwich finds no stacks).
No network, no GPU. CPU-only, parallel-safe (DSSR runs in an isolated temp cwd).
"""

from __future__ import annotations
import os, re, shutil, subprocess, tempfile
import numpy as np

# x3dna-dssr binary (authoritative pair/multiplet/stack caller). If missing, DSSR-backed
# detectors fall back to pure geometry and set 'dssr': 'unavailable'.
DSSR_BIN = os.environ.get("DSSR_BIN") or shutil.which("x3dna-dssr") or "x3dna-dssr"

# ----------------------------- geometry constants -----------------------------
HB = 3.4  # H-bond heavy-atom cutoff (A)
C1C1_LO, C1C1_HI = 8.0, 12.8  # plausible WC/wobble C1'-C1' span (A)
BREAK_C1 = 9.0  # consecutive C1'-C1' above this = chain break (A)
STACK_SEP = 4.5  # base-base ring-centroid separation for stacking (A)
STACK_ANG = 30.0  # max angle (deg) between ring normals for stacking
COPLANAR_TETRAD = 1.5  # ring-atom RMSD-to-plane (A) below which 4 bases are ~coplanar

# canonical WC / wobble H-bonds, keyed by ordered (base1, base2): (atom_on_base1, atom_on_base2)
WC_HB = {
    ("A", "U"): [("N1", "N3"), ("N6", "O4")],
    ("G", "C"): [("N1", "N3"), ("N2", "O2"), ("O6", "N4")],
    ("G", "U"): [("N1", "O2"), ("O6", "N3")],  # wobble
}
# nucleobase polar (H-bonding-face) atoms
BASE_POLAR = {
    "A": ("N1", "N3", "N6", "N7"),
    "G": ("N1", "N2", "N3", "N7", "O6"),
    "C": ("N3", "N4", "O2"),
    "U": ("N3", "O2", "O4"),
}
# minor-groove edge acceptors (the A-minor receptor atoms), per base
MINOR_ACC = {"A": ("N3",), "G": ("N3",), "C": ("O2",), "U": ("O2",)}
# adenine minor-groove / sugar edge atoms used to read a minor groove (A-minor donor side)
A_MINOR_EDGE = ("N1", "N3", "C2")
# base ring atoms for plane fits / stacking
RING = {
    "A": ("N9", "C8", "N7", "C5", "C6", "N1", "C2", "N3", "C4"),
    "G": ("N9", "C8", "N7", "C5", "C6", "N1", "C2", "N3", "C4"),
    "C": ("N1", "C2", "N3", "C4", "C5", "C6"),
    "U": ("N1", "C2", "N3", "C4", "C5", "C6"),
}
RNA_RES = ("A", "C", "G", "U")


def d(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


# ----------------------------- PDB parsing ------------------------------------
def key(rna, p):
    """Residue key of position p in a parsed rna dict: a resid, or (chain, resid) given as a list or tuple."""
    multi = bool(rna) and isinstance(next(iter(rna)), tuple)
    if isinstance(p, (list, tuple)):
        k = (str(p[0]), int(p[1]))
        if not multi and k[1] in rna and rna[k[1]]["chain"] == k[0]:
            return k[1]
        return k
    if multi:
        raise ValueError(
            f"position {p!r} has no chain but the structure has several RNA chains; write it as [chain, resid]"
        )
    return p


def _chain_res(k):
    return k if isinstance(k, tuple) else (None, k)


def rna_chain_ids(pdb):
    """Ordered chain ids that carry RNA (A/C/G/U) residues."""
    out = []
    for ln in open(pdb):
        if ln.startswith(("ATOM", "HETATM")) and ln[17:20].strip() in RNA_RES:
            ch = ln[21].strip()
            if ch not in out:
                out.append(ch)
    return out


def parse_pdb(pdb, rna_chain=None, lig_resnames=None):
    """Parse a prediction PDB.

    Returns (rna, lig, rna_b, lig_b):
      rna : {resid -> {'res','chain','atoms':{name:xyz}}}   (RNA A/C/G/U), keyed (chain, resid)
            instead when the file has several RNA chains and rna_chain is not given
      lig : {atom_name -> xyz}                              (first ligand matching lig_resnames)
      rna_b, lig_b : per-atom B-factor lists (pLDDT lives in B-factor for Nucleo predictions)
    If rna_chain is given, keep only that chain.
    """
    lig_resnames = set(lig_resnames or ())
    rna, lig, rna_b, lig_b = {}, {}, [], []
    for ln in open(pdb):
        if not ln.startswith(("ATOM", "HETATM")):
            continue
        nm, res, ch = ln[12:16].strip(), ln[17:20].strip(), ln[21].strip()
        try:
            rid = int(ln[22:26])
            xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
            bf = float(ln[60:66]) if ln[60:66].strip() else 0.0
        except ValueError:
            continue
        if res in lig_resnames:
            lig[nm] = xyz
            lig_b.append(bf)
        elif res in RNA_RES:
            if rna_chain is not None and ch != rna_chain:
                continue
            e = rna.setdefault((ch, rid), {"res": res, "chain": ch, "atoms": {}})
            e["atoms"][nm] = xyz
            rna_b.append(bf)
    if len({c for c, _ in rna}) <= 1:
        rna = {r: e for (_, r), e in rna.items()}
    return rna, lig, rna_b, lig_b


def parse_pdb_multi(pdb):
    """Multichain parse: {(chain,resid) -> {'res','chain','atoms'}}. Use for dimers."""
    rna = {}
    for ln in open(pdb):
        if not ln.startswith(("ATOM", "HETATM")):
            continue
        nm, res, ch = ln[12:16].strip(), ln[17:20].strip(), ln[21].strip()
        if res not in RNA_RES:
            continue
        try:
            rid = int(ln[22:26])
            xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
        except ValueError:
            continue
        e = rna.setdefault((ch, rid), {"res": res, "chain": ch, "atoms": {}})
        e["atoms"][nm] = xyz
    return rna


def base_centroid(e):
    P = [e["atoms"][a] for a in RING.get(e["res"], ()) if a in e["atoms"]]
    return np.mean(P, axis=0) if len(P) >= 3 else None


def ring_plane(atoms, names):
    """(centroid, unit normal) of a ring from its atom dict; (None,None) if <3 atoms."""
    P = np.array([atoms[n] for n in names if n in atoms])
    if len(P) < 3:
        return None, None
    c = P.mean(0)
    n = np.linalg.svd(P - c)[2][-1]
    nn = np.linalg.norm(n)
    return c, (n / nn if nn else n)


# ----------------------------- base-pair detectors ----------------------------
def pair_hbonds(rna, i, j):
    """(# canonical WC/wobble H-bonds < HB, C1'-C1' dist, min H-bond dist) for resids i,j."""
    i, j = key(rna, i), key(rna, j)
    if i not in rna or j not in rna:
        return 0, 99.0, 99.0
    ei, ej = rna[i], rna[j]
    bi, bj, ai, aj = ei["res"], ej["res"], ei["atoms"], ej["atoms"]
    if (bi, bj) in WC_HB:
        hbs, A, B = WC_HB[(bi, bj)], ai, aj
    elif (bj, bi) in WC_HB:
        hbs, A, B = WC_HB[(bj, bi)], aj, ai
    else:
        return 0, 99.0, 99.0
    dists = [d(A[x], B[y]) for x, y in hbs if x in A and y in B]
    nhb = sum(x < HB for x in dists)
    c1 = d(ai["C1'"], aj["C1'"]) if "C1'" in ai and "C1'" in aj else 99.0
    return nhb, round(c1, 2), round(min(dists), 2) if dists else 99.0


def is_paired(rna, i, j) -> bool:
    """True if i,j form a plausible WC/wobble pair (>=1 canonical H-bond + sane C1'-C1')."""
    nhb, c1, _ = pair_hbonds(rna, i, j)
    return nhb >= 1 and C1C1_LO < c1 < C1C1_HI


def count_pairs(rna, pairs, dssr_pairs=None):
    """Count how many of a list of (i,j) pairs are formed (helix / pseudoknot / kissing loop).

    A pair counts if geometry says paired OR DSSR lists it (union: DSSR catches non-WC pairings
    geometry's WC table misses). Returns (n_formed, total, detail_str).
    """
    dssr_pairs = dssr_pairs or set()
    formed, detail = 0, []
    for i, j in pairs:
        nhb, c1, _ = pair_hbonds(rna, i, j)
        geo = nhb >= 1 and C1C1_LO < c1 < C1C1_HI
        ki, kj = key(rna, i), key(rna, j)
        ds = (min(ki, kj), max(ki, kj)) in dssr_pairs
        ok = geo or ds
        formed += int(ok)
        detail.append(f"{i}-{j}:{nhb}hb/{c1}A{'*' if ok else ''}{'[dssr]' if ds and not geo else ''}")
    return formed, len(pairs), ";".join(detail)


# ----------------------------- A-minor / triplex ------------------------------
def a_minor(rna, a_list, dssr_multi=None):
    """Count adenines in a_list engaging a distal minor groove (A-minor) OR in a DSSR multiplet.

    Geometric proxy: an adenine edge atom (N1/N3/C2) within HB of a distal residue's minor-groove
    acceptor (purine N3 / pyrimidine O2 / sugar O2'), |k - a| >= 4. Returns (n_engaged, detail).
    """
    dssr_multi = dssr_multi or set()
    engaged, detail = 0, []
    for a in a_list:
        a = key(rna, a)
        e = rna.get(a)
        if not e or e["res"] != "A":
            continue
        edge = [e["atoms"][x] for x in A_MINOR_EDGE if x in e["atoms"]]
        partner = None
        ca, ra = _chain_res(a)
        for k, ek in rna.items():
            ck, rk = _chain_res(k)
            if ck == ca and abs(rk - ra) < 4:
                continue
            accs = [ek["atoms"][x] for x in MINOR_ACC.get(ek["res"], ()) if x in ek["atoms"]]
            if "O2'" in ek["atoms"]:
                accs.append(ek["atoms"]["O2'"])
            if any(d(p, q) < HB for p in edge for q in accs):
                partner = k
                break
        in_multi = a in dssr_multi
        if partner is not None or in_multi:
            engaged += 1
            tag = ([f"mg{partner}"] if partner is not None else []) + (["dssr"] if in_multi else [])
            detail.append(f"A{a}:{'+'.join(tag)}")
    return engaged, ";".join(detail)


# ----------------------------- base triple / quartet --------------------------
def interbase_hbonds(rna, ids):
    """List (i,j,atom_i,atom_j,dist) base-polar H-bonds (<HB) among the given resids."""
    ids = [key(rna, i) for i in ids]
    out = []
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            i, j = ids[a], ids[b]
            if i not in rna or j not in rna:
                continue
            ei, ej = rna[i], rna[j]
            for ni in BASE_POLAR.get(ei["res"], ()):
                for nj in BASE_POLAR.get(ej["res"], ()):
                    if ni in ei["atoms"] and nj in ej["atoms"]:
                        dd = d(ei["atoms"][ni], ej["atoms"][nj])
                        if dd < HB:
                            out.append((i, j, ni, nj, round(dd, 2)))
    return out


def coplanarity_rmsd(rna, ids):
    """RMSD (A) of all ring atoms of the present bases to their best-fit plane (tetrad ~coplanar)."""
    P = []
    for i in ids:
        e = rna.get(key(rna, i))
        if not e:
            continue
        P += [e["atoms"][a] for a in RING.get(e["res"], ()) if a in e["atoms"]]
    if len(P) < 4:
        return None
    P = np.array(P)
    c = P.mean(0)
    n = np.linalg.svd(P - c)[2][-1]
    return float(np.sqrt(np.mean(((P - c) @ n) ** 2)))


def multiplet(rna, ids, dssr_multi=None, want_coplanar=False):
    """Score a base triple/quartet/multiplet over `ids`.

    Returns dict: n_present, n_hb (interbase H-bonds), n_hb_pairs (distinct bonded pairs),
    coplanarity_rmsd, dssr_hit (the ids are a subset of one DSSR multiplet), formed (bool).
    `formed` = DSSR multiplet hit OR (>= len(ids)-1 distinct bonded pairs [+ coplanar if asked]).
    """
    dssr_multi = dssr_multi or []
    ids = [key(rna, i) for i in ids]
    present = [i for i in ids if i in rna]
    hbs = interbase_hbonds(rna, ids)
    bonded_pairs = {(i, j) for i, j, *_ in hbs}
    cop = coplanarity_rmsd(rna, ids)
    dssr_hit = any(set(ids).issubset(s) for s in dssr_multi)
    geo_ok = len(bonded_pairs) >= max(1, len(ids) - 1)
    if want_coplanar and cop is not None:
        geo_ok = geo_ok and cop < COPLANAR_TETRAD
    return dict(
        n_present=len(present),
        n_hb=len(hbs),
        n_hb_pairs=len(bonded_pairs),
        coplanarity_rmsd=round(cop, 2) if cop is not None else None,
        dssr_hit=dssr_hit,
        formed=bool(dssr_hit or geo_ok),
    )


# ----------------------------- stacking ---------------------------------------
def stacked_pair(rna, i, j) -> bool:
    """Geometric base-base stacking: ring centroids < STACK_SEP and normals within STACK_ANG."""
    i, j = key(rna, i), key(rna, j)
    if i not in rna or j not in rna:
        return False
    ci, ni = ring_plane(rna[i]["atoms"], RING.get(rna[i]["res"], ()))
    cj, nj = ring_plane(rna[j]["atoms"], RING.get(rna[j]["res"], ()))
    if ci is None or cj is None:
        return False
    ang = np.degrees(np.arccos(min(1.0, abs(float(np.dot(ni, nj))))))
    return d(ci, cj) < STACK_SEP and ang < STACK_ANG


def ligand_sandwich(pdb, lig_resname, lig_ring_atoms, dssr_txt=None):
    """Two-sided ligand stacking ("engulfment"): DSSR decides what stacks the ligand; geometry
    assigns each stacking base to the top/bottom face by the sign of its offset along the ligand
    ring normal. Returns dict(n_stack, above, below, sandwich). DSSR-backed (needs the ligand in
    the stack list); finds no stacks (n_stack 0) when DSSR is unavailable.
    """
    rna, lig, _, _ = parse_pdb(pdb, lig_resnames={lig_resname})
    gc, gn = ring_plane(lig, lig_ring_atoms)
    if gc is None:
        return dict(n_stack=0, above=[], below=[], sandwich=False, status="no_ligand_ring")
    txt = dssr_txt if dssr_txt is not None else run_dssr(pdb)
    stacks = parse_dssr_stacks(txt)
    nbrs = set()
    for st in stacks:
        if any(lig_resname in t for t in st):
            nbrs.update(t for t in st if lig_resname not in t)
    above, below = [], []
    multi = bool(rna) and isinstance(next(iter(rna)), tuple)
    for tok in nbrs:
        m = re.match(r"(?:(\w+)\.)?([A-Za-z]+)(\d+)", tok)
        if not m:
            continue
        rid = (m.group(1) or "", int(m.group(3))) if multi else int(m.group(3))
        if rid not in rna:
            continue
        c, _ = ring_plane(rna[rid]["atoms"], RING.get(rna[rid]["res"], ()))
        if c is None:
            continue
        lab = f"{rid[0]}.{rna[rid]['res']}{rid[1]}" if multi else f"{rna[rid]['res']}{rid}"
        (above if float(np.dot(c - gc, gn)) > 0 else below).append(lab)
    return dict(
        n_stack=len(nbrs), above=sorted(above), below=sorted(below), sandwich=bool(above and below), status="ok"
    )


def ligand_pocket(rna, lig, ring_atoms, amide_atoms=(), pocket_a=8.0):
    """Generic small-molecule pocket detector: pocket residues (any atom < pocket_a of the named
    ligand recognition group), # H-bonds from `amide_atoms` to pocket base-polar atoms, and whether
    the ligand ring stacks a pocket base. Returns (n_pocket, n_hb, stacked, pocket_ids).
    """
    grp = [lig[a] for a in (list(ring_atoms) + list(amide_atoms)) if a in lig]
    if len(grp) < 3:
        return 0, 0, 0, []
    grp = np.array(grp)
    pocket = []
    for rid, e in rna.items():
        ats = np.array(list(e["atoms"].values()))
        if ats.size and np.min(np.linalg.norm(ats[:, None] - grp[None], axis=-1)) < pocket_a:
            pocket.append(rid)
    amide = {a: lig[a] for a in amide_atoms if a in lig}
    n_hb = 0
    for rid in pocket:
        for a in BASE_POLAR.get(rna[rid]["res"], ()):
            if a in rna[rid]["atoms"] and amide and any(d(amide[x], rna[rid]["atoms"][a]) < HB for x in amide):
                n_hb += 1
    rc, rn = ring_plane(lig, ring_atoms)
    stacked = 0
    if rc is not None:
        for rid in pocket:
            bc, bn = ring_plane(rna[rid]["atoms"], RING.get(rna[rid]["res"], ()))
            if (
                bc is not None
                and d(rc, bc) < STACK_SEP
                and np.degrees(np.arccos(min(1.0, abs(float(np.dot(rn, bn)))))) < STACK_ANG
            ):
                stacked = 1
                break
    return len(pocket), n_hb, stacked, sorted(pocket)


# ----------------------------- validity ---------------------------------------
def validity(rna):
    """(# chain breaks [consecutive resids with C1'-C1' > BREAK_C1], # missing interior resids).

    A global-fold sanity gate: pLDDT-confident models can still have broken backbones.
    On a (chain, resid)-keyed dict both counts are summed over chains (breaks are within-chain).
    """
    if not rna:
        return 99, 0
    by_chain = {}
    for k, e in rna.items():
        c, r = _chain_res(k)
        by_chain.setdefault(c, {})[r] = e
    breaks = missing = 0
    for res in by_chain.values():
        ids = sorted(res)
        for i in range(ids[0], ids[-1]):
            if i in res and i + 1 in res and "C1'" in res[i]["atoms"] and "C1'" in res[i + 1]["atoms"]:
                if d(res[i]["atoms"]["C1'"], res[i + 1]["atoms"]["C1'"]) > BREAK_C1:
                    breaks += 1
        missing += (ids[-1] - ids[0] + 1) - len(ids)
    return breaks, missing


# ----------------------------- DSSR -------------------------------------------
def run_dssr(pdb):
    """Run x3dna-dssr in an isolated temp cwd (parallel-safe). Returns stdout text, or '' on error
    / DSSR-unavailable. Detectors that take a dssr_* arg degrade to geometry-only when this is ''.
    """
    if not os.path.exists(DSSR_BIN):
        return ""
    td = tempfile.mkdtemp(prefix="dssr_")
    out = os.path.join(td, "out.txt")
    try:
        subprocess.run(
            [DSSR_BIN, f"-i={os.path.abspath(pdb)}", f"-o={out}", "--more"], cwd=td, capture_output=True, timeout=180
        )
        return open(out).read() if os.path.exists(out) else ""
    except Exception:
        return ""
    finally:
        shutil.rmtree(td, ignore_errors=True)


def _resid(tok, chains=False):
    """(chain, resid) if chains, else the bare resid of an A/C/G/U residue only (as parse_pdb keys a single RNA
    chain): a DNA or nucleotide-ligand token (B.DC12, B.GTP1) would otherwise collide with an RNA residue number."""
    m = re.match(r"([\w]+)\.([A-Za-z]+)(\d+)", tok)
    if not m:
        return None
    if chains:
        return (m.group(1), int(m.group(3)))
    return int(m.group(3)) if m.group(2) in RNA_RES else None


def parse_dssr_pairs(txt, chains=False):
    """{(min,max)} base-pair set from the DSSR base-pairs section (keys (chain, resid) if chains)."""
    pairs = set()
    m = re.search(r"List of (\d+) base pair", txt)
    if not m:
        return pairs
    for line in txt[m.end() :].splitlines():
        if line.startswith("List of") or line.startswith("****"):
            break
        toks = re.findall(r"[\w]+\.[A-Za-z]+\d+", line)
        if len(toks) >= 2:
            a, b = _resid(toks[0], chains), _resid(toks[1], chains)
            if a and b:
                pairs.add((min(a, b), max(a, b)))
    return pairs


def parse_dssr_pairs_lw(txt, chains=False):
    """{(min,max): LW_type} (cWW/tHW/tWW/...) from the DSSR base-pairs section."""
    out = {}
    m = re.search(r"List of (\d+) base pair", txt)
    if not m:
        return out
    for line in txt[m.end() :].splitlines():
        if line.startswith("List of") or line.startswith("****"):
            break
        toks = re.findall(r"[\w]+\.[A-Za-z]+\d+", line)
        if len(toks) < 2:
            continue
        a, b = _resid(toks[0], chains), _resid(toks[1], chains)
        lw = re.findall(r"\b[ct][WHS\.][WHS\.]\b", line)
        if a and b:
            out[(min(a, b), max(a, b))] = lw[0] if lw else "?"
    return out


def parse_dssr_multiplets(txt, chains=False):
    """List of multiplets, each a set of resids."""
    out = []
    m = re.search(r"List of (\d+) multiplet", txt)
    if not m:
        return out
    for line in txt[m.end() :].splitlines():
        if line.startswith("****"):
            break
        toks = re.findall(r"[\w]+\.[A-Za-z]+\d+", line)
        s = {_resid(t, chains) for t in toks}
        s.discard(None)
        if len(set(toks)) >= 3 and s:
            out.append(s)
    return out


def parse_dssr_stacks(txt):
    """List of stacks, each an ordered list of nt tokens (e.g. ['A.G12','B.GTP1'])."""
    stacks = []
    m = re.search(r"List of \d+ stacks", txt)
    if not m:
        return stacks
    for line in txt[m.end() :].splitlines():
        if line.startswith("****") or "Nucleotides not involved" in line:
            break
        mm = re.match(r"\s*\d+\s+nts=\d+\s+\S+\s+([\w.,]+)", line)
        if mm:
            stacks.append(mm.group(1).split(","))
    return stacks


def dssr_all(pdb, chains=None):
    """Convenience: run DSSR once and return dict(pairs, pairs_lw, multiplets, stacks, available).

    Residue keys match parse_pdb: (chain, resid) when the file has several RNA chains (chains=None),
    or as forced by chains=True / False.
    """
    txt = run_dssr(pdb)
    if chains is None:
        chains = len(rna_chain_ids(pdb)) > 1
    return dict(
        pairs=parse_dssr_pairs(txt, chains),
        pairs_lw=parse_dssr_pairs_lw(txt, chains),
        multiplets=parse_dssr_multiplets(txt, chains),
        stacks=parse_dssr_stacks(txt),
        available=bool(txt),
        raw=txt,
    )
