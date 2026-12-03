#!/usr/bin/env python3
"""Quartet / base-tetrad analysis for R2387 (feature from the research agent's brief, 2026-06-16).

The brief's hypothesis (Ren-lab minimization PMID 36610789; Breaker 2026 mini-NAD+-II):
the ribozyme core forms a base QUARTET of
    U8 . A36   (Watson-Crick pair, the anchor)
    + A19      -> triple   (U8.A36.A19)   -- the brief: likely formed
    + G15      -> quartet  (U8.A36.A19.G15) -- the brief: unsure

This measures, per structure, with the EXACT domain-standard call (DSSR multiplet)
backed by transparent geometry:
  - U8.A36 WC H-bonds + C1'-C1'
  - inter-base H-bond network among the 4 bases (which pairs bond)
  - coplanarity RMSD of the 4 base rings (a tetrad is ~coplanar)
  - pairwise base-centroid spread (compactness)
  - DSSR: is {8,36,19} one multiplet (triple)? is {8,36,19,15} one multiplet (quartet)?

Works on our predictions (R2387 numbering, no map) and on reference structures
(8HBA/8GXB/8HB3, native numbering -> R2387 by per-chain alignment).

Usage:
  python analyze_quadruplex.py --pred '<glob>' [--label tag]
  python analyze_quadruplex.py --ref analysis/refs/8GXB.cif --name 8GXB
  python analyze_quadruplex.py --threaded templates/cif/R2387_thread_from_8GXB.pdb
"""
from __future__ import annotations
import argparse, glob, os, re, sys, tempfile, subprocess
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mechanism_score as M
from Bio.Align import PairwiseAligner


def build_aligner():
    a = PairwiseAligner()
    a.mode = "global"
    a.match_score, a.mismatch_score = 2, -1.5
    a.open_gap_score, a.extend_gap_score = -8, -0.4
    for side in ("left", "right"):
        for who in ("query", "target"):
            setattr(a, f"{who}_{side}_open_gap_score", -8)
            setattr(a, f"{who}_{side}_extend_gap_score", -0.4)
    return a

# quartet positions in R2387 numbering.
# NOTE (2026-06-16): the brief described the anchor as U8.A36, but DSSR on the
# brief's own threaded 8GXB template AND deposited 8GXB/8HB3 show the core tetrad is
# U8.G15.A19.A38 (multiplet "UGAA"), with U8.A38 a REVERSE-WC pair (tWW), U8.G15 tHW,
# G15.A19 tSW. A36 sits in a separate C14.A36.G39 triple. We target the DSSR-confirmed
# residues (A38), and also report A36's environment for cross-checking the brief.
U8, A38, A19, G15 = 8, 38, 19, 15
QUARTET = [U8, A38, A19, G15]
TRIPLE = [U8, A38, A19]   # the triple before G15 "completes" the quartet
A36 = 36                  # the brief's stated 4th base; reported separately as a check
HB = M.HB  # 3.4 A


def base_centroid(e):
    P = [e["atoms"][a] for a in M.RING.get(e["res"], ()) if a in e["atoms"]]
    return np.mean(P, axis=0) if len(P) >= 3 else None


def interbase_hbonds(rna, ids):
    """List (i,j,atom_i,atom_j,dist) H-bonds (<HB) between base polar atoms of the given resids."""
    out = []
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            i, j = ids[a], ids[b]
            if i not in rna or j not in rna:
                continue
            ei, ej = rna[i], rna[j]
            for ni in M.BASE_POLAR.get(ei["res"], ()):
                for nj in M.BASE_POLAR.get(ej["res"], ()):
                    if ni in ei["atoms"] and nj in ej["atoms"]:
                        dd = M.d(ei["atoms"][ni], ej["atoms"][nj])
                        if dd < HB:
                            out.append((i, j, ni, nj, round(dd, 2)))
    return out


def coplanarity_rmsd(rna, ids):
    """RMSD (A) of all ring atoms of the present bases to their best-fit plane."""
    P = []
    for i in ids:
        e = rna.get(i)
        if not e:
            continue
        P += [e["atoms"][a] for a in M.RING.get(e["res"], ()) if a in e["atoms"]]
    if len(P) < 4:
        return None
    P = np.array(P)
    c = P.mean(0)
    n = np.linalg.svd(P - c)[2][-1]
    return float(np.sqrt(np.mean((((P - c) @ n)) ** 2)))


def parse_dssr_multiplets(txt):
    """List of multiplets, each a set of resids (native numbering)."""
    out = []
    m = re.search(r"List of (\d+) multiplet", txt)
    if not m:
        return out
    for line in txt[m.end():].splitlines():
        if line.startswith("****"):
            break
        toks = re.findall(r"[\w]+\.[A-Za-z]+\d+", line)
        s = {M._resid(t) for t in toks}
        s.discard(None)
        if len(s) >= 3:
            out.append(s)
    return out


def parse_dssr_pairs_lw(txt):
    """{(min,max): LW_type} from the base-pairs section (cWW/tHW/...)."""
    pairs = {}
    m = re.search(r"List of (\d+) base pair", txt)
    if not m:
        return pairs
    for line in txt[m.end():].splitlines():
        if line.startswith("List of") or line.startswith("****"):
            break
        toks = re.findall(r"[\w]+\.[A-Za-z]+\d+", line)
        if len(toks) < 2:
            continue
        a, b = M._resid(toks[0]), M._resid(toks[1])
        lw = re.findall(r"\b[ct][WHS\.][WHS\.]\b", line)
        if a and b:
            pairs[(min(a, b), max(a, b))] = lw[0] if lw else "?"
    return pairs


def partners_of(r_native, lw_pairs, n2r):
    """List of '(partner_r2387)res:LW' for a native resid."""
    out = []
    for (a, b), lw in lw_pairs.items():
        if r_native in (a, b):
            p = b if a == r_native else a
            out.append(f"{n2r.get(p, p)}:{lw}")
    return out


def quartet_report(rna, dssr_txt, inv_map=None):
    """rna keyed by R2387 resid. inv_map: R2387->native for translating DSSR multiplets."""
    present = [r for r in QUARTET if r in rna]
    nhb_wc, c1_wc, mind_wc = M.pair_hbonds(rna, U8, A36)
    hbs = interbase_hbonds(rna, QUARTET)
    hbs_tri = interbase_hbonds(rna, TRIPLE)
    cop = coplanarity_rmsd(rna, QUARTET)
    # centroid spread
    cents = {r: base_centroid(rna[r]) for r in present if base_centroid(rna[r]) is not None}
    maxd = 0.0
    for a in cents:
        for b in cents:
            if a < b:
                maxd = max(maxd, M.d(cents[a], cents[b]))
    # DSSR multiplet membership (translate native->R2387 if needed)
    multis = parse_dssr_multiplets(dssr_txt)
    if inv_map is not None:
        native_of = {r2387: nat for r2387, nat in inv_map.items()}
        want_tri = {native_of[r] for r in TRIPLE if r in native_of}
        want_quad = {native_of[r] for r in QUARTET if r in native_of}
    else:
        want_tri, want_quad = set(TRIPLE), set(QUARTET)
    tri_multi = any(want_tri and want_tri <= s for s in multis)
    quad_multi = any(want_quad and want_quad <= s for s in multis)
    # which multiplet(s) contain any quartet base
    involved = [sorted(s) for s in multis if (want_quad & s)]
    # DSSR pair types for U8 / A36 / A38 (translated to R2387 numbering)
    lw_pairs = parse_dssr_pairs_lw(dssr_txt)
    n2r = ({nat: r for r, nat in inv_map.items()} if inv_map else None)
    nat_of = (lambda r: inv_map[r]) if inv_map else (lambda r: r)
    n2r_get = n2r if n2r is not None else {}

    def part(r2387):
        if inv_map is not None and r2387 not in inv_map:
            return ""
        return ",".join(partners_of(nat_of(r2387), lw_pairs, n2r_get)) or "none"
    u8_p, a36_p, a38_p = part(U8), part(A36), part(A38)
    return dict(
        present="".join(f"{rna[r]['res']}{r}" for r in present),
        n_present=len(present),
        wc_u8a36_nhb=nhb_wc, wc_u8a36_c1=c1_wc,
        n_interbase_hb=len(hbs), n_triple_hb=len(hbs_tri),
        coplan_rmsd=round(cop, 2) if cop is not None else None,
        centroid_maxspread=round(maxd, 2),
        dssr_triple=int(tri_multi), dssr_quartet=int(quad_multi),
        u8_pairs=u8_p, a36_pairs=a36_p, a38_pairs=a38_p,
        hb_detail=";".join(f"{i}{rna[i]['res']}.{ai}-{j}{rna[j]['res']}.{aj}:{dd}" for i, j, ai, aj, dd in hbs),
        dssr_multiplets=str(involved),
    )


# ---------- reference structure loading (CIF/PDB, native numbering -> R2387) ----------
def load_native(path):
    """Return {chain: {resid: {'res','atoms'}}} for RNA residues from a CIF or PDB."""
    import biotite.structure.io.pdbx as pdbx
    import biotite.structure.io.pdb as biopdb
    if path.endswith(".cif"):
        f = pdbx.CIFFile.read(path)
        arr = pdbx.get_structure(f, model=1)
    else:
        f = biopdb.PDBFile.read(path)
        arr = biopdb.get_structure(f, model=1)
    arr = arr[np.isin(arr.res_name, ["A", "C", "G", "U"])]
    out = {}
    for a in arr:
        ch = out.setdefault(a.chain_id, {})
        e = ch.setdefault(int(a.res_id), {"res": str(a.res_name), "atoms": {}})
        e["atoms"][a.atom_name] = a.coord
    return out


def remap_to_r2387(native_chains):
    """Align R2387 to each chain; build rna keyed by R2387 resid + inv_map R2387->native."""
    aligner = build_aligner()
    aligner.mode = "local"
    rna, inv_map = {}, {}
    best_cov = -1
    for ch, residues in native_chains.items():
        resids = sorted(residues)
        seq = "".join(residues[r]["res"] for r in resids)
        if len(seq) < 4:
            continue
        aln = next(iter(aligner.align(M.SEQ, seq)))
        cov = sum(qe - qs for (qs, qe), _ in zip(*aln.aligned))
        for (qs, qe), (ts, te) in zip(*aln.aligned):
            for k in range(qe - qs):
                r2387 = qs + k + 1
                nat = resids[ts + k]
                # only fill if base identity matches (guards bad alignments)
                if residues[nat]["res"] == M.SEQ[r2387 - 1]:
                    rna[r2387] = residues[nat]
                    inv_map[r2387] = nat
    return rna, inv_map


def _score_pred(pdb):
    rna, _, _, _ = M.parse_pdb(pdb, rna_chain=None)
    if len(rna) < 5:
        return None
    rep = quartet_report(rna, M.run_dssr(pdb))
    rep["id"] = pdb
    return rep


def run():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", help="glob of prediction PDBs (R2387 numbering)")
    ap.add_argument("--ref", help="reference CIF/PDB (native numbering)")
    ap.add_argument("--threaded", help="hand-threaded template (R2387 numbering)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = []
    if args.threaded:
        rna, _, _, _ = M.parse_pdb(args.threaded)
        rep = quartet_report(rna, M.run_dssr(args.threaded))
        rep["id"] = args.name or "threaded_8GXB"
        rows.append(rep)
    if args.ref:
        native = load_native(args.ref)
        rna, inv = remap_to_r2387(native)
        # write a temp R2387-renumbered single-chain PDB for DSSR (native-numbered DSSR + inv map)
        rep = quartet_report(rna, M.run_dssr(args.ref), inv_map=inv)
        rep["id"] = args.name or Path(args.ref).stem
        rows.append(rep)
    if args.pred:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        files = sorted(glob.glob(args.pred))
        print(f"scoring {len(files)} predictions for the quartet...", file=sys.stderr)
        with ProcessPoolExecutor(max_workers=min(48, os.cpu_count() or 8)) as ex:
            futs = {ex.submit(_score_pred, f): f for f in files}
            for fu in as_completed(futs):
                r = fu.result()
                if r is not None:
                    rows.append(r)
        rows.sort(key=lambda r: (-r["dssr_quartet"], -r["dssr_triple"],
                                 -r["n_interbase_hb"], r["coplan_rmsd"] or 9))

    cols = ["id", "present", "n_interbase_hb", "coplan_rmsd", "centroid_maxspread",
            "dssr_triple", "dssr_quartet", "u8_pairs", "a36_pairs", "a38_pairs",
            "hb_detail", "dssr_multiplets"]
    disp = ["id", "present", "n_interbase_hb", "coplan_rmsd", "dssr_triple",
            "dssr_quartet", "u8_pairs", "a36_pairs", "a38_pairs"]
    print("\t".join(disp))
    for r in rows:
        print("\t".join(str(r.get(c, "")) for c in disp))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as fh:
            fh.write("\t".join(cols) + "\n")
            for r in rows:
                fh.write("\t".join(str(r.get(c, "")) for c in cols) + "\n")
        print(f"\nwrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    run()
