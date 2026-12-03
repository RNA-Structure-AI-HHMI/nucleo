#!/usr/bin/env python3
"""Score + select for M1435 (METTL16 : MALAT1 triple helix).

Implements scorer_spec.json. The stock scripts/rna_predict_select/score_pool.py
cannot express this target: its clauses are single-chain and RNA-only, whereas
every third-strand contact here is INTER-chain and half the scoring is a
protein-RNA interface.

POLICY (follows the skill's benchmark verdict, deliberately):
  * The scorer's job is HARD GATES + the diversity hedge, NOT motif-rank selection
    (motif-aware selection benchmarked <= 0 over confidence).
  * Confidence does the ranking. But for THIS target the confidence channel is
    chain_pair_iptm(protein <-> RNA), not global pLDDT: the docking is the blind
    part, and pLDDT over a 622-token complex is dominated by the 562-aa protein,
    which the MSA already folds well (KA-1 TM 0.83) and which therefore carries
    no information about the quantity actually being predicted.
  * The diversity hedge is Claude-GATED and SEMANTIC -- it spans only the brief's
    NAMED fold_uncertainty_axes (does the MTD touch the RNA; where on the triplex),
    never a blanket geometric max-min (retired: net -0.014 on the rich fleet).

Outputs picks/base (frozen pLDDT policy, the cross-check) and picks/expert.

Usage:
  python3 score_pool_m1435.py --pool pool --spec scorer_spec.json --out-dir . [--top-n 5]
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

import gemmi
import numpy as np

DSSR = "x3dna-dssr"
ROOT = Path(__file__).resolve().parent.parent
RNA_SET = {"A", "C", "G", "U"}


# ---------------------------------------------------------------- parsing
def load(cif: Path):
    st = gemmi.read_structure(str(cif)); st.setup_entities()
    st.remove_alternative_conformations(); st.remove_hydrogens(); st.remove_waters()
    prot, rna, hets = {}, {}, set()
    for ch in st[0]:
        names = {r.name for r in ch}
        if not names:
            continue
        if names <= RNA_SET and len(names) <= 4:
            for r in ch:
                rna[(ch.name, r.seqid.num)] = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in r])
        else:
            for r in ch:
                if r.name in ("SAM", "SAH"):
                    hets.add(r.name)
                prot[r.seqid.num] = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in r])
    return st, prot, rna, hets


def write_rna_pdb(cif: Path, out: Path) -> None:
    st = gemmi.read_structure(str(cif)); st.setup_entities()
    st.remove_alternative_conformations(); st.remove_hydrogens(); st.remove_waters()
    o = gemmi.Structure(); o.spacegroup_hm = "P 1"; m = gemmi.Model("1")
    for ch in st[0]:
        names = {r.name for r in ch}
        if names and names <= RNA_SET and len(names) <= 4:
            c = gemmi.Chain(ch.name)
            for r in ch:
                c.add_residue(r)
            m.add_chain(c)
    o.add_model(m); o.setup_entities(); o.write_pdb(str(out))


def dssr_pairs(pdb: Path) -> set:
    with tempfile.TemporaryDirectory() as td:
        r = subprocess.run([DSSR, f"-i={pdb}", "--idstr=long"], capture_output=True,
                           text=True, cwd=td)
    out = set()
    for line in r.stdout.splitlines():
        m = re.findall(r"\.\.([A-Z])\.[ACGU]\.(\d+)\.", line)
        if len(m) == 2:
            lw = "cWW" if "cWW" in line else ("cWH" if "cWH" in line else None)
            if lw:
                (c1, r1), (c2, r2) = m
                out.add((c1, int(r1), c2, int(r2), lw))
                out.add((c2, int(r2), c1, int(r1), lw))
    return out


# ---------------------------------------------------------------- clauses
def frac_pairs(pairs: set, positions, lw: str):
    hit = 0
    for p in positions:
        (c1, r1), (c2, r2) = p[0], p[1]
        if (c1, r1, c2, r2, lw) in pairs:
            hit += 1
    return hit, len(positions)


def frac_triples(pairs: set, positions):
    """A third-strand contact = the Hoogsteen (cWH) pair between the third base and the A."""
    hit = 0
    for p in positions:
        (c1, r1), (c2, r2) = p[0], p[1]
        if (c1, r1, c2, r2, "cWH") in pairs:
            hit += 1
    return hit, len(positions)


def contacts(prot: dict, rna: dict, cutoff=4.5) -> dict:
    R = np.vstack(list(rna.values()))
    out = {}
    for resid, P in prot.items():
        d = np.linalg.norm(P[:, None, :] - R[None, :, :], axis=-1).min()
        if d <= cutoff:
            out[resid] = float(d)
    return out


def zone_contact(prot: dict, rna: dict, keys, cutoff=4.5) -> int:
    pts = [rna[tuple(k)] for k in keys if tuple(k) in rna]
    if not pts:
        return 0
    Z = np.vstack(pts)
    return sum(1 for P in prot.values()
               if np.linalg.norm(P[:, None, :] - Z[None, :, :], axis=-1).min() <= cutoff)


def nppf_flip(cif: Path, nppf=(184, 187), cutoff=4.5) -> int:
    """Count ADENINE BASE atoms buried in the NPPF catalytic pocket.

    EXACT metric, per the repo CLAUDE.md rule -- not the coarse proxy "any RNA
    atom near NPPF". The mechanism being rejected is specifically a target
    adenosine flipped into the m6A active site, so the test is:
      adenine BASE atoms (N1/C2/N3/C4/C5/C6/N6/N7/C8/N9 -- NOT backbone)
      within `cutoff` of an NPPF residue's atoms.
    Backbone-only proximity is the triplex merely lying against the domain
    surface, which is allowed (and is what H2 predicts).
    """
    ADE_BASE = {"N1", "C2", "N3", "C4", "C5", "C6", "N6", "N7", "C8", "N9"}
    st = gemmi.read_structure(str(cif)); st.setup_entities()
    st.remove_alternative_conformations(); st.remove_hydrogens(); st.remove_waters()
    P = []
    for ch in st[0]:
        names = {r.name for r in ch}
        if names and names <= RNA_SET and len(names) <= 4:
            continue
        for r in ch:
            if nppf[0] <= r.seqid.num <= nppf[1]:
                P += [[a.pos.x, a.pos.y, a.pos.z] for a in r]
    if not P:
        return 0
    P = np.array(P)
    n = 0
    for ch in st[0]:
        names = {r.name for r in ch}
        if not (names and names <= RNA_SET and len(names) <= 4):
            continue
        for r in ch:
            if r.name != "A":
                continue
            B = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in r
                          if a.name.strip() in ADE_BASE])
            if len(B) and np.linalg.norm(B[:, None, :] - P[None, :, :], axis=-1).min() <= cutoff:
                n += 1
    return n


# ---------------------------------------------------------------- confidence
def conf_for(cif: Path) -> dict:
    """Find the per-sample confidence JSON that belongs to this CIF."""
    m = re.search(r"sample_(\d+)", cif.name)
    if not m:
        return {}
    idx = m.group(1)
    for j in cif.parent.glob(f"*summary_confidence_sample_{idx}.json"):
        try:
            return json.loads(j.read_text())
        except Exception:
            return {}
    return {}


def iface_iptm(c: dict) -> float | None:
    """chain_pair_iptm between the protein (chain 0) and the RNA chains (1,2).

    Chain order follows the input JSON: A=protein, B=RNA18, C=RNA42.
    """
    cp = c.get("chain_pair_iptm")
    if not cp or len(cp) < 3:
        return None
    try:
        return float(max(cp[0][1], cp[0][2]))
    except Exception:
        return None


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--spec", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--top-n", type=int, default=5)
    args = ap.parse_args()
    spec = json.loads(args.spec.read_text())
    cl = {c["name"]: c for c in spec["clauses"]}
    tmp = ROOT / "research" / "score_tmp"; tmp.mkdir(parents=True, exist_ok=True)

    rows = []
    for cif in sorted(args.pool.rglob("*.cif")):
        if "fleet_top" in str(cif) or "_inputs" in str(cif):
            continue
        try:
            st, prot, rna, hets = load(cif)
        except Exception as e:
            print(f"  skip {cif.name}: {e}")
            continue
        if not prot:
            continue  # rnaonly cell -- protein deleted; unusable for an M-target
        rp = tmp / "r.pdb"; write_rna_pdb(cif, rp)
        pr = dssr_pairs(rp)

        d_hit, d_tot = frac_pairs(pr, cl["duplex"]["positions"], "cWW")
        t_hit, t_tot = frac_triples(pr, cl["triples"]["positions"])
        ct = contacts(prot, rna)
        c = conf_for(cif)

        row = {
            "file": str(cif.relative_to(args.pool)),
            "cell": next((p for p in cif.parts if p.startswith(("A1_","A2_","contactspec"))), "?"),
            "seed": (re.search(r"seed_(\d+)", str(cif)) or [None, "?"])[1],
            "duplex_hit": d_hit, "triple_hit": t_hit,
            "duplex_frac": round(d_hit / d_tot, 3), "triple_frac": round(t_hit / t_tot, 3),
            "nppf_ade": nppf_flip(cif),
            "has_sam": int(bool(hets)),
            "n_contact": len(ct),
            "n_rrr": sum(1 for r in ct if 382 <= r <= 388),
            "n_mtd": sum(1 for r in ct if 1 <= r <= 291),
            "n_ka1": sum(1 for r in ct if 310 <= r <= 410 or 509 <= r <= 562),
            "n_idr": sum(1 for r in ct if 411 <= r <= 508),
            "z_centre": zone_contact(prot, rna, cl["reads_triplex_centre"]["rna_positions"]),
            "plddt": c.get("plddt"), "gpde": c.get("gpde"), "ptm": c.get("ptm"),
            "iptm": c.get("iptm"), "iface_iptm": iface_iptm(c),
        }
        # --- GATES ---
        g = []
        if d_hit < cl["duplex"]["threshold"]:
            g.append(f"duplex<{cl['duplex']['threshold']}")
        if t_hit < cl["triples"]["threshold"]:
            g.append(f"triples<{cl['triples']['threshold']}")
        if row["nppf_ade"] > 0:
            g.append("catalytic_pose")
        if row["has_sam"]:
            g.append("SAM_present")
        row["gate_fail"] = ",".join(g)
        row["gate_pass"] = int(not g)
        # --- semantic docking mode (the named uncertainty axis) ---
        row["mode"] = ("MTD_contact" if row["n_mtd"] >= 10 else "KA1_only")
        rows.append(row)

    if not rows:
        print("NO PREDICTIONS SCORED"); return 1
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0])
    scored = args.out_dir / "scored.tsv"
    with scored.open("w") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + "\n")

    n_pass = sum(r["gate_pass"] for r in rows)
    print(f"scored {len(rows)} predictions -> {scored}")
    print(f"gate PASS: {n_pass}/{len(rows)} ({n_pass/len(rows):.0%})")
    from collections import Counter
    print("gate failures:", Counter(x for r in rows for x in r["gate_fail"].split(",") if x))
    print("docking modes (gated):", Counter(r["mode"] for r in rows if r["gate_pass"]))

    # ---------------- validate the confidence channel BEFORE ranking by it -------
    # The A2_complex_tpl_msaon_0424 cell has a QUANTIZED ptm/iptm head (4-8 unique
    # values across 15 samples, while its plddt/gpde vary 15/15). re0512 exists
    # precisely because 0424's confidence heads are stale (INV-54 / v6 recal).
    # Ranking by a quantized channel silently ties and mis-orders, so detect it
    # automatically rather than hard-coding a cell name.
    from collections import defaultdict
    per_cell = defaultdict(list)
    for r in rows:
        if r["iface_iptm"] is not None:
            per_cell[r["cell"]].append(round(r["iface_iptm"], 6))
    degenerate = set()
    print("\nconfidence-channel validation (iface_iptm):")
    for cell, v in sorted(per_cell.items()):
        ratio = len(set(v)) / len(v)
        bad = ratio < 0.5
        if bad:
            degenerate.add(cell)
        print(f"  {cell[:34]:34s} n={len(v):3d} unique={len(set(v)):3d} "
              f"({ratio:.0%}) {'<-- QUANTIZED, excluded from iptm ranking' if bad else 'ok'}")
    for r in rows:
        r["iptm_trustworthy"] = int(r["cell"] not in degenerate and r["iface_iptm"] is not None)

    # ---------------- BASE: frozen policy, global pLDDT top-N (the cross-check)
    base = sorted([r for r in rows if r["plddt"] is not None],
                  key=lambda r: -r["plddt"])[:args.top_n]

    # ---------------- EXPERT: gate -> interface confidence -> semantic hedge
    ok = [r for r in rows if r["gate_pass"] and r["iptm_trustworthy"]]
    if not ok:
        print("\n!! no gated predictions with interface confidence; EXPERT falls back to BASE")
        ok = base
    ok.sort(key=lambda r: -(r["iface_iptm"] or 0))
    expert = ok[:max(0, args.top_n - 1)]
    # Reserve exactly ONE slot for the opposite docking mode -- the brief's named
    # axis (does the MTD touch the RNA: H1 p~0.40 vs H2 p~0.30). Reserve-1 bounds
    # the downside to a single slot, mirroring the validated de-novo reserve-1 logic.
    have = {r["mode"] for r in expert}
    alt = next((r for r in ok if r["mode"] not in have), None)
    if alt is not None:
        expert.append(alt)
        print(f"\nhedge: reserved 1 slot for docking mode '{alt['mode']}' "
              f"(top-{args.top_n-1} were all '{list(have)[0] if len(have)==1 else have}')")
    else:
        expert = ok[:args.top_n]
        print("\nhedge: pool is single-mode; no alternative-mode pred to reserve")

    for nm, picks in (("base", base), ("expert", expert)):
        d = args.out_dir / "picks" / nm
        d.mkdir(parents=True, exist_ok=True)
        with (d / "manifest.tsv").open("w") as f:
            f.write("\t".join(["rank"] + cols) + "\n")
            for i, r in enumerate(picks, 1):
                f.write("\t".join([str(i)] + ["" if r.get(c) is None else str(r.get(c)) for c in cols]) + "\n")
        for i, r in enumerate(picks, 1):
            src = args.pool / r["file"]
            st = gemmi.read_structure(str(src)); st.setup_entities()
            st.write_pdb(str(d / f"rank_{i:02d}.pdb"))
        print(f"\n{nm.upper()} top-{len(picks)} -> {d}")
        for i, r in enumerate(picks, 1):
            print(f"  {i}. {r['cell'][:24]:24s} plddt={r['plddt'] or 0:5.1f} "
                  f"iface_iptm={r['iface_iptm'] or 0:.3f} dup={r['duplex_frac']:.0%} "
                  f"tri={r['triple_frac']:.0%} mode={r['mode']:11s} rrr={r['n_rrr']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
