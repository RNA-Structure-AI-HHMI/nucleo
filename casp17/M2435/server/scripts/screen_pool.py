#!/usr/bin/env python3
"""Screen every M2435 prediction for the features the biology says matter.

Emits one TSV row per prediction. Columns fall into four groups:

  confidence   plddt, ptm, iptm, gpde, ranking_score, and the interface channels
               (global pLDDT is known to mis-rank protein-heavy RNPs, so the interface
               channels are carried explicitly rather than derived later)
  RNA          DSSR-annotated triple-helix content, in TARGET numbering
  obedience    C1' TM of the predicted RNA against the fed 4PLX template
  interface    protein<->RNA contact counts, and specifically whether the protein reads a
               *base* atom of the C+.G-C identity element rather than its backbone

🚨 THE GATE IS DSSR'S OWN ANNOTATION, not an H-bond distance. A distance proxy passes a model whose
C12 is coplanar with the adjacent C.G7-C.C38 doublet instead of its own pair -- the exact failure an
expert caught in a shipped bundle. `cgc_pair` therefore requires DSSR to call a B.C12 / C.G37 pair
whose Leontis-Westhof class is Hoogsteen-family (cWH), and `cgc_wrong_c38` records the impostor.

🚨 DSSR IS RUN ON A GEMMI-WRITTEN FILE, never on a column-sliced one. Slicing fixed-column PDB out of
a .cif hands DSSR an empty file, and the screen then reports a confident row of zeros that is
indistinguishable from "the feature is absent". Every DSSR call asserts non-empty input AND non-empty
output, and RAISES otherwise -- a failed detector must never look like a negative result.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import gemmi
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DSSR = os.environ.get("DSSR_BIN") or shutil.which("x3dna-dssr") or "x3dna-dssr"
USALIGN = os.environ.get("USALIGN") or "$MAMBA_ROOT_PREFIX/envs/nucleo/bin/USalign"

# --- the reference triple-helix map, derived by scripts/derive_triplex_map.py from 4PLX ---
# (third-strand nt in chain B)  (WC pair, both in chain C)
TRIPLES = [
    (("B", 5),  ("C", 17), ("C", 30)),   # junction
    (("B", 6),  ("C", 16), ("C", 31)),   # junction
    (("B", 7),  ("C", 13), ("C", 32)),
    (("B", 8),  ("C", 12), ("C", 33)),
    (("B", 9),  ("C", 11), ("C", 34)),
    (("B", 10), ("C", 10), ("C", 35)),
    (("B", 11), ("C", 9),  ("C", 36)),
    (("B", 12), ("C", 8),  ("C", 37)),   # <-- the C+.G-C identity element
    (("B", 13), ("C", 6),  ("C", 39)),
    (("B", 14), ("C", 5),  ("C", 40)),
    (("B", 15), ("C", 4),  ("C", 41)),
    (("B", 16), ("C", 3),  ("C", 42)),
]
UAU = [t for t in TRIPLES if t[0][1] not in (5, 6, 12)]
CGC_THIRD, CGC_WC1, CGC_WC2 = ("B", 12), ("C", 8), ("C", 37)
DOUBLET = (("C", 7), ("C", 38))
# Mut3 mutated five nucleotides: the triple proper plus the adjacent reset doublet. The experiment
# cannot say which the protein reads, so the readout metric is reported for both scopes.
MUT3_SITE = [("B", 12), ("C", 37), ("C", 8), ("C", 7), ("C", 38)]
TRIPLE_PROPER = [("B", 12), ("C", 37), ("C", 8)]
# The full readout face the biochemistry implicates, which is WIDER than the Mut3 site:
#   Mut3 (C+.G-C + reset doublet -> U.A-U + A-U)            abolishes binding
#   Mut4 (the four UPPER U.A-U triples -> four C+.G-C)      abolishes binding  => B.U13-U16
#   Psi / m1Psi (major-groove chemistry at U, triplex STABILISED) cost >99x / >23x
#   Warda 2017 UV-CRAC crosslinks fall on the HOOGSTEEN strand (~B.U7,U9,U11,U13) and the A-tract,
#     while chain C's Watson-Crick U strand is clean -- an asymmetry base composition cannot explain.
# So the protein should read the major-groove face of chain B's third strand, B residues 7-16.
HOOGSTEEN_STRAND = [("B", i) for i in range(7, 17)]
ATRACT = [("C", i) for i in range(34, 37)]      # ~4PLX A68-A70, the one crosslinked A run

# NPPF catalytic motif, verified by string search on the target sequence: N184-P185-P186-F187.
# MALAT1 is BOUND but NOT methylated (three orthogonal negatives, Breger & Brown 2023 Fig 3), the RNA
# lacks the UACAGAGA consensus, and m6A on the third strand would destroy the Hoogsteen bond that
# needs adenine N6. So a model that docks the triplex INTO the active site as a substrate is
# mechanistically wrong. This is a NEGATIVE check: report the closest RNA-base approach to the pocket
# and let selection penalise substrate poses. (Suggested by external expert 1; adopted as a measured
# gate rather than prose.)
NPPF = [("A", i) for i in range(184, 188)]

BASE_ATOMS = {"N1", "C2", "O2", "N2", "N3", "C4", "O4", "N4", "C5", "C6", "O6", "N6",
              "N7", "C8", "N9", "C7"}


def parse_nt(s: str):
    parts = s.split(".")
    chain = parts[0] if len(parts) > 1 else "?"
    m = re.match(r"([A-Za-z]+)(-?\d+)", parts[-1])
    return (chain, int(m.group(2))) if m else (chain, -10**6)


def run_dssr(pdb: Path) -> dict:
    if pdb.stat().st_size == 0:
        raise RuntimeError(f"empty input handed to DSSR: {pdb}")
    tmp = Path(tempfile.mkdtemp(prefix="dssr_scr_"))
    try:
        jf = tmp / "o.json"
        r = subprocess.run([DSSR, f"--input={pdb.resolve()}", f"--output={jf}", "--json"],
                           cwd=tmp, capture_output=True, text=True, timeout=300)
        if not jf.exists() or jf.stat().st_size == 0:
            raise RuntimeError(f"DSSR produced no output for {pdb.name} (rc={r.returncode}); "
                               f"stderr={r.stderr[-400:]}")
        return json.loads(jf.read_text())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def split_structure(src: Path, workdir: Path):
    """Write RNA-only (B,C) and protein-only (A) PDBs; return (rna_path, st)."""
    st = gemmi.read_structure(str(src))
    st.setup_entities()
    st.remove_ligands_and_waters()
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    new = gemmi.Structure()
    m = gemmi.Model("1")
    n = 0
    for ch in st[0]:
        if ch.name not in ("B", "C"):
            continue
        nc = gemmi.Chain(ch.name)
        for r in ch:
            nc.add_residue(r.clone())
            n += 1
        m.add_chain(nc)
    if n == 0:
        raise RuntimeError(f"no RNA chains B/C in {src}")
    new.add_model(m)
    new.setup_entities()
    rna = workdir / "rna.pdb"
    rna.write_text(new.make_pdb_string())
    return rna, st


def _concat_chains(src: Path, out: Path) -> int:
    """Merge chains B and C into ONE pseudo-chain with continuous numbering (B 1-18 -> 1-18,
    C 1-42 -> 19-60).

    🚨 Without this, USalign aligns only the FIRST chain of a two-chain RNA: the raw call returned
    a median TM of 0.289 and a maximum of 0.435, and 18/60 = 0.30 is exactly the ceiling you get
    from matching chain B alone against a 60-residue reference. The chain correspondence here is
    unambiguous (B<->B, C<->C by sequence and length), so concatenation is sufficient and no
    chain-permutation search is needed.
    """
    st = gemmi.read_structure(str(src))
    st.setup_entities()
    new = gemmi.Structure()
    m = gemmi.Model("1")
    nc = gemmi.Chain("A")
    n = 0
    for cname, off in (("B", 0), ("C", 18)):
        try:
            ch = st[0][cname]
        except Exception:
            continue
        for r in ch:
            rr = r.clone()
            rr.seqid = gemmi.SeqId(r.seqid.num + off, " ")
            nc.add_residue(rr)
            n += 1
    m.add_chain(nc)
    new.add_model(m)
    new.setup_entities()
    out.write_text(new.make_pdb_string())
    return n


def usalign_tm(mobile: Path, ref: Path, workdir: Path) -> float:
    """C1' TM of the predicted RNA vs the fed template, normalised by the TEMPLATE."""
    mm, rr = workdir / "m_cat.pdb", workdir / "r_cat.pdb"
    _concat_chains(mobile, mm)
    _concat_chains(ref, rr)
    r = subprocess.run([USALIGN, str(mm), str(rr), "-atom", " C1'", "-ter", "0"],
                       capture_output=True, text=True, timeout=300)
    tms = [float(l.split("=")[1].split()[0]) for l in r.stdout.splitlines()
           if l.startswith("TM-score=")]
    return tms[1] if len(tms) > 1 else float("nan")   # normalised by the reference


def screen_one(args) -> dict:
    pdb_path, arm, ckpt, seed, sample, ref_rna = args
    pdb_path = Path(pdb_path)
    out = {"file": str(pdb_path), "arm": arm, "ckpt": ckpt, "seed": seed, "sample": sample}

    # ---- confidence ----
    cj = pdb_path.parent / f"{pdb_path.name.split('_sample_')[0]}_summary_confidence_sample_{sample}.json"
    if cj.exists():
        d = json.loads(cj.read_text())
        for k in ("plddt", "ptm", "iptm", "gpde", "ranking_score", "has_clash", "disorder"):
            out[k] = d.get(k)
        cpi = d.get("chain_pair_iptm") or []
        cpg = d.get("chain_pair_gpde") or []
        try:                                    # chains ordered A,B,C -> protein/RNA pairs
            out["iptm_A_B"] = cpi[0][1]; out["iptm_A_C"] = cpi[0][2]
            out["gpde_A_B"] = cpg[0][1]; out["gpde_A_C"] = cpg[0][2]
        except Exception:
            pass
        cp = d.get("chain_plddt") or []
        if len(cp) >= 3:
            out["plddt_A"], out["plddt_B"], out["plddt_C"] = cp[0], cp[1], cp[2]
    else:
        out["conf_missing"] = True

    work = Path(tempfile.mkdtemp(prefix="scr_"))
    try:
        rna, st = split_structure(pdb_path, work)
        d = run_dssr(rna)

        pairs = {}
        for p in d.get("pairs", []) or []:
            a, b = parse_nt(p.get("nt1", "")), parse_nt(p.get("nt2", ""))
            key = tuple(sorted([a, b]))
            pairs[key] = (p.get("LW", "?"), p.get("name", "?"))

        def has_pair(x, y):
            return tuple(sorted([x, y])) in pairs

        # --- THE GATE: DSSR must call a Hoogsteen-family B.C12 / C.G37 pair ---
        k = tuple(sorted([CGC_THIRD, CGC_WC2]))
        lw, nm = pairs.get(k, ("", ""))
        out["cgc_lw"] = lw
        out["cgc_name"] = nm
        out["cgc_pair"] = int(k in pairs and "H" in lw.upper()[1:])   # cWH / tWH family
        out["cgc_wrong_c38"] = int(has_pair(CGC_THIRD, ("C", 38)))
        out["cgc_wc"] = int(has_pair(CGC_WC1, CGC_WC2))
        out["doublet_g7c38"] = int(has_pair(*DOUBLET))

        mults = []
        for m in d.get("multiplets", []) or []:
            nts = (m.get("nts_long") or m.get("nts_short") or "").split(",")
            mults.append(frozenset(parse_nt(x.strip()) for x in nts if x.strip()))
        msets = set(mults)
        out["n_multiplets"] = len(mults)
        out["n_triples"] = sum(1 for t in TRIPLES if frozenset(t) in msets)
        out["n_uau"] = sum(1 for t in UAU if frozenset(t) in msets)
        out["cgc_multiplet"] = int(frozenset(TRIPLES[7]) in msets)

        # --- obedience: RNA C1' TM to the fed template ---
        out["obed_rna_tm"] = usalign_tm(rna, Path(ref_rna), work)

        # --- interface / readout / NPPF, computed DIRECTLY on coordinates ---
        # gemmi.NeighborSearch was used here first and gave a median protein-RNA closest
        # approach of 0.711 A across 2,215 models -- physically impossible. It builds its grid
        # from the file's CRYST1 cell, and these predictions carry a dummy cell, so periodic
        # images collapse onto the asymmetric unit. Everything below is plain Euclidean geometry
        # over raw coordinates with a KD-tree, no cell, no symmetry.
        from scipy.spatial import cKDTree

        prot, rna_pts, rna_key = [], [], []
        for ch in st[0]:
            for r in ch:
                for at in r:
                    v = (at.pos.x, at.pos.y, at.pos.z)
                    if ch.name == "A":
                        prot.append(v)
                    else:
                        rna_pts.append(v)
                        rna_key.append((ch.name, r.seqid.num, at.name))
        if not prot or not rna_pts:
            raise RuntimeError(f"missing protein or RNA atoms in {pdb_path}")
        P = np.asarray(prot, dtype=float)
        R = np.asarray(rna_pts, dtype=float)
        tp = cKDTree(P)
        dmin, _ = tp.query(R, k=1)
        out["iface_contacts_4A"] = int((dmin < 4.0).sum())
        out["iface_min_dist"] = round(float(dmin.min()), 3)

        base_idx = {}
        for i, (c, rn, an) in enumerate(rna_key):
            if an in BASE_ATOMS:
                base_idx.setdefault((c, rn), []).append(i)
        prot_elem = [a.element.name for ch in st[0] if ch.name == "A" for r in ch for a in r]

        for label, scope in (("triple", TRIPLE_PROPER), ("mut3", MUT3_SITE),
                             ("hoog", HOOGSTEEN_STRAND), ("atract", ATRACT)):
            idx = [i for key in scope for i in base_idx.get(key, [])]
            if not idx:
                out[f"readout_{label}_mind"] = 99.0
                out[f"readout_{label}_polar"] = 0
                continue
            sub = R[idx]
            dd, jj = tp.query(sub, k=1)
            out[f"readout_{label}_mind"] = round(float(dd.min()), 3)
            npolar = 0
            for k, i in enumerate(idx):
                if dd[k] <= 3.5:
                    an = rna_key[i][2]
                    if an[0] in ("N", "O") and prot_elem[int(jj[k])] in ("N", "O"):
                        npolar += 1
            out[f"readout_{label}_polar"] = npolar

        # NEGATIVE gate: closest approach of any RNA BASE atom to the NPPF catalytic pocket.
        res_by = {(ch.name, rr.seqid.num): rr for ch in st[0] for rr in ch}
        np_pts = [(a.pos.x, a.pos.y, a.pos.z) for key in NPPF
                  if (nr := res_by.get(key)) is not None for a in nr]
        if np_pts:
            allbase = [i for v in base_idx.values() for i in v]
            dd, _ = cKDTree(np.asarray(np_pts, dtype=float)).query(R[allbase], k=1)
            out["nppf_min_dist"] = round(float(dd.min()), 3)
        else:
            out["nppf_min_dist"] = 99.0
    except Exception as e:
        out["ERROR"] = f"{type(e).__name__}: {e}"
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return out


def collect(pool: Path):
    jobs = []
    for pdb in pool.rglob("*/predictions/*.pdb"):
        parts = pdb.parts
        try:
            i = parts.index("predictions")
        except ValueError:
            continue
        seed = parts[i - 1]
        ckpt = parts[i - 3]
        arm = parts[i - 4]
        m = re.search(r"_sample_(\d+)\.pdb$", pdb.name)
        if not m:
            continue
        jobs.append((str(pdb), arm, ckpt, seed.replace("seed_", ""), m.group(1)))
    return jobs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=Path, default=ROOT / "pool")
    ap.add_argument("--ref-rna", type=Path, default=ROOT / "analysis" / "M2435_rna_template.pdb")
    ap.add_argument("--out", type=Path, default=ROOT / "analysis" / "pool_screen.tsv")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()

    if not a.ref_rna.exists():
        raise SystemExit(f"reference RNA missing: {a.ref_rna} (run derive_triplex_map.py first)")
    jobs = [(f, arm, c, s, smp, str(a.ref_rna)) for f, arm, c, s, smp in collect(a.pool)]
    if not jobs:
        raise SystemExit(f"no predictions found under {a.pool}")
    print(f"screening {len(jobs)} predictions with {a.workers} workers ...", file=sys.stderr)

    rows = []
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, r in enumerate(ex.map(screen_one, jobs, chunksize=2), 1):
            rows.append(r)
            if i % 50 == 0:
                print(f"  {i}/{len(jobs)}", file=sys.stderr)

    errs = [r for r in rows if r.get("ERROR")]
    if errs:
        print(f"\n🚨 {len(errs)} predictions ERRORED (not silently zeroed):", file=sys.stderr)
        for r in errs[:5]:
            print(f"   {Path(r['file']).name}: {r['ERROR']}", file=sys.stderr)
    ok = [r for r in rows if not r.get("ERROR")]
    if not ok:
        raise SystemExit("every prediction errored — refusing to emit a table of zeros")

    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            fh.write("\t".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + "\n")
    print(f"wrote {a.out}  ({len(rows)} rows, {len(errs)} errors)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
