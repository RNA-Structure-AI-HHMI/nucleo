#!/usr/bin/env python3
"""Build the R2429 template from 9KGG -- the same molecule, at 100 % identity.

9KGG = cryo-EM (3.12 A) structure of the LINEAR td intron of bacteriophage T4 (deposited
2024-11-08, RELEASED 2025-11-12, RNA 267-mer, monomer). It is BEYOND the v341 training horizon
(library gates on RELEASE date; 9KGG/9KGH both absent, verified) and is used here as a template only -- legitimate for a blind CASP
target.

The correspondence is EXACT (no alignment uncertainty -- both blocks are 100.0 % identical):

    construct  22-188  ->  9KGG 101-267   intron 3'-portion, ends at omega-G (construct 188 = 9KGG 267)
    construct 189-226  ->  none            exon cargo (E2 + E1)
    construct 227-229  ->  9KGG   1-  3
    construct      230 ->  none            single-nt insertion relative to 9KGG
    construct 231-322  ->  9KGG   4- 95    intron 5'-portion
    construct   1- 21  ->  none            5' leader + designed clamp arm
    construct 323-345  ->  none            clamp partner + 3' tail

The two intron portions are ~42 nt apart in the construct but covalently continuous in 9KGG, so
mapping them here IS the permuted-reassembly constraint we want the model to reproduce.

NOT templated but NOT unconstrained: construct 12-30 forms a 19-bp clamp with 314-332 (16 WC +
3 G.U, verified by DSSR on predictions at 19/19 cWW). Its 13-21 x 323-331 half is a designed
homology arm absent from 9KGG; it is a coaxial extension of the templated P6a helix, and the fleet
forms it spontaneously.

Usage:
  python3 scripts/build_9kgh_template.py --out fleet_inputs/R2429_9kgg/A.templates.csv
  python3 scripts/build_9kgh_template.py --out ... --extra 1Y0Q 7XD5     # add family slots
"""
import argparse
import csv
import sys
from pathlib import Path

import gemmi

HERE = Path(__file__).parent
SEQ = (HERE.parent / "R2429.fasta").read_text().split("\n")[1].strip()
CIF = HERE.parent / "templates" / "cif" / "9KGG.cif"

# 9KGG auth numbering starts at 1, so entity position == auth resid.
# (9KGH, the CIRCULAR form, is exactly 9KGG minus its first 3 nt and uses AUTH_OFFSET = 3.)
AUTH_OFFSET = 0

# (construct_start, construct_end, kgh_entity_start)  -- 1-based inclusive, exact 1:1 runs
# (construct_start, construct_end, 9KGG_entity_start) -- 1-based inclusive, exact 1:1, 100 % identity.
# 9KGG (LINEAR intron, 3.12 A, 267-mer) is preferred over 9KGH (circular, 3.3 A, 264-mer): better
# resolution, and its 3 extra 5' residues extend coverage.
# NB construct 230 is a single-nucleotide INSERTION relative to 9KGG (construct 227-229 = 9KGG 1-3,
# construct 231 = 9KGG 4). It is deliberately left unmapped rather than absorbed, so every mapped
# position stays an exact 1:1 identity match.
# 9KGG 1-2 are a vector "GG" (T7) start; 9KGG 3 is intron nucleotide 1. Anchored to GenBank
# M12742.1: td intron = genome 764-1779, and construct 230-322 = genome 764-856 = intron 1-93.
BLOCKS = [
    (22, 188, 101),   # intron 3'-portion -> 9KGG 101-267, ends at omega-G (construct 188 = 9KGG 267)
    (230, 322, 3),    # intron 5'-portion -> 9KGG   3- 95, construct 230 = intron nt 1
]
# DO NOT add a (227,229,1) block. It looks valid -- construct 227-229 = "GGU" and 9KGG 1-3 = "GGU",
# so the base-identity assertion below PASSES -- but construct 227-229 are the last 3 nt of exon E1
# (genome 761-763), while 9KGG 1-2 are vector and 9KGG 3 is intron nt 1. A 3-residue coincidental
# base match defeated the assertion; only the genomic anchor resolves it. Identity assertions are
# necessary, not sufficient, on short blocks.


def load_ref():
    """auth_resid -> (resname, (x,y,z) of C1')."""
    st = gemmi.read_structure(str(CIF))
    st.setup_entities()
    out = {}
    for ch in st[0]:
        for r in ch:
            if r.name.strip() not in ("A", "C", "G", "U"):
                continue
            c1 = r.find_atom("C1'", "*")
            if c1:
                out[r.seqid.num] = (r.name.strip(), (c1.pos.x, c1.pos.y, c1.pos.z))
    return out


def build_ref_slot(kgh):
    """construct index (0-based) -> (x,y,z), verifying base identity at every position."""
    mapping, mismatches = {}, []
    for c_lo, c_hi, k_lo in BLOCKS:
        for off in range(c_hi - c_lo + 1):
            c = c_lo + off                      # 1-based construct
            k_auth = k_lo + off + AUTH_OFFSET   # auth resid in 9KGH
            if k_auth not in kgh:
                continue
            name, xyz = kgh[k_auth]
            if name != SEQ[c - 1]:
                mismatches.append((c, SEQ[c - 1], k_auth, name))
            mapping[c - 1] = xyz
    return mapping, mismatches


def family_slot(pdb_id):
    """Fallback family template via the permuted aligner (kept for extra slots)."""
    sys.path.insert(0, str(HERE))
    from build_permuted_template import load_template, align_map
    tseq, txyz = load_template(pdb_id)
    if not tseq:
        raise SystemExit(f"{pdb_id} not in the v341 C1' library")
    # rejoin in NATURAL intron order using the corrected boundaries: 5'-portion then 3'-portion
    five = SEQ[230:322]     # construct 231-322
    three = SEQ[21:188]     # construct  22-188
    rejoined = five + three
    q2t, ni = align_map(rejoined, tseq)
    mapping = {}
    for r, t in q2t.items():
        c = (231 + r) if r < len(five) else (22 + r - len(five))   # 1-based construct
        mapping[c - 1] = txyz[t]
    return mapping, ni


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra", nargs="*", default=[], help="additional family PDB IDs as extra slots")
    a = ap.parse_args()

    kgh = load_ref()
    print(f"9KGG: {len(kgh)} residues with C1' (auth resid {min(kgh)}..{max(kgh)})")

    m0, mism = build_ref_slot(kgh)
    print(f"  slot 1 (9KGG): {len(m0)}/345 construct residues mapped ({100*len(m0)/345:.0f}%)")
    if mism:
        print(f"  !! {len(mism)} BASE MISMATCHES -- the block mapping is wrong:")
        for c, cb, k, kb in mism[:10]:
            print(f"     construct {c} ({cb}) vs 9KGG auth {k} ({kb})")
        raise SystemExit("aborting: 9KGG mapping must be exact")
    print("  base-identity check: all mapped positions agree (exact 1:1 mapping verified)")

    slots = [("9KGG", m0)]
    for pid in a.extra:
        m, ni = family_slot(pid)
        print(f"  extra slot ({pid}): {len(m)}/345 mapped, {ni} identical")
        slots.append((pid, m))

    # segment report
    segs = [("5' leader", 1, 11), ("clamp arm 12-21", 12, 21), ("intron 3'-portion", 22, 188),
            ("cargo E2+E1", 189, 226), ("5' extra", 227, 230),
            ("intron 5'-portion", 231, 322), ("clamp partner", 323, 332), ("3' tail", 333, 345)]
    print("\n  slot-1 coverage by segment:")
    for name, lo, hi in segs:
        c = sum(1 for i in range(lo - 1, hi) if i in m0)
        print(f"    {name:<20} {lo:>4}-{hi:<4} {c:>4}/{hi-lo+1:<4} ({100*c/(hi-lo+1):>3.0f}%)")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["ID", "resname", "resid"]
    for n in range(1, len(slots) + 1):
        cols += [f"x_{n}", f"y_{n}", f"z_{n}"]
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for i, base in enumerate(SEQ):
            row = {"ID": f"q_{i+1}", "resname": base, "resid": i + 1}
            for n, (_, m) in enumerate(slots, 1):
                p = m.get(i)
                row[f"x_{n}"] = f"{p[0]:.3f}" if p else ""
                row[f"y_{n}"] = f"{p[1]:.3f}" if p else ""
                row[f"z_{n}"] = f"{p[2]:.3f}" if p else ""
            w.writerow(row)
    print(f"\nwrote {out}  ({len(slots)} slots: {', '.join(s[0] for s in slots)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
