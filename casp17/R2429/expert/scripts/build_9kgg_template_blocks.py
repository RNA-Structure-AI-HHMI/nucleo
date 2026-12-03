#!/usr/bin/env python3
"""R2429 9KGG token-3D template builder with a CLI-settable block list.

Identical logic to projects/CAMPAIGN/scripts/build_9kgh_template.py
(same CIF, same AUTH_OFFSET=0, same per-position base-identity assertion, same CSV schema),
except BLOCKS is supplied on the command line so a new P1 register can be emitted without
editing the staged campaign.

Block syntax:  construct_start:construct_end:kgg_start   (1-based inclusive, exact 1:1 run)

Name arms by the BLOCK STRING, never by a letter -- A/B labels were swapped between two
analyses. The block string goes in the gitstate and in the METHOD.

  T0 (as submitted)  --blocks 22:188:101 230:322:3        260 rows
  T1 (primary)       --blocks 22:188:101 227:229:1 237:322:10   256 rows, linker 230-236 blanked
  T2 (contiguous)    --blocks 22:188:101 227:229:1 231:322:4    262 rows -- see the caveat below
  T3 (removal-only)  --blocks 22:188:101 231:322:4              259 rows, no P1 rows

Why T1 and not T2: T2 pins construct 229 -> 9KGG 3 AND 231 -> 9KGG 4, which are 4.82 A apart,
so it demands an i,i+2 C1' distance in the bottom 0.38 % of real RNA (9KGG's own median is
10.49 A) and no prediction is within 4 A of it. T1 blanks the linker instead, because an 8-nt
loop cannot be 1:1 registered onto 9KGG's 7-nt one.
T3 is the control that falsifies the whole idea: if T3 == T1 on every metric, the benefit was
removing the mis-registered 230 -> 9KGG 3 row and the P1 block added nothing.

Two guards this script adds over the campaign's build_9kgh_template.py, both of which the
base-identity assertion alone cannot catch:
  * overlapping construct blocks;
  * one 9KGG residue backing TWO construct residues (identical xyz). `227:229:1 230:322:3`
    double-books 9KGG residue 3 and passes identity, since both construct 229 and 230 are U.
"""
import argparse
import csv
import sys
from pathlib import Path

import gemmi

PROJ = Path("$NUCLEO_REPO/projects/CAMPAIGN")
SEQ = (PROJ / "R2429.fasta").read_text().split("\n")[1].strip()
CIF = PROJ / "templates" / "cif" / "9KGG.cif"
AUTH_OFFSET = 0


def load_ref():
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


def build(kgg, blocks):
    mapping, mism, collide, reused = {}, [], [], []
    used_kgg = {}
    for c_lo, c_hi, k_lo in blocks:
        for off in range(c_hi - c_lo + 1):
            c = c_lo + off
            k_auth = k_lo + off + AUTH_OFFSET
            if k_auth not in kgg:
                continue
            name, xyz = kgg[k_auth]
            if name != SEQ[c - 1]:
                mism.append((c, SEQ[c - 1], k_auth, name))
            if (c - 1) in mapping:
                collide.append(c)
            # a 9KGG residue used twice would place two construct residues at the
            # SAME xyz -- a register conflict the base-identity check cannot see
            if k_auth in used_kgg:
                reused.append((k_auth, used_kgg[k_auth], c))
            used_kgg[k_auth] = c
            mapping[c - 1] = xyz
    return mapping, mism, collide, reused


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--blocks", nargs="+", required=True,
                    help="cstart:cend:kggstart triples, 1-based inclusive")
    a = ap.parse_args()

    blocks = []
    for b in a.blocks:
        lo, hi, k = (int(v) for v in b.split(":"))
        if hi < lo:
            raise SystemExit(f"bad block {b}: end < start")
        blocks.append((lo, hi, k))

    kgg = load_ref()
    print(f"9KGG: {len(kgg)} residues with C1' (auth {min(kgg)}..{max(kgg)})")

    m, mism, collide, reused = build(kgg, blocks)
    print(f"  slot 1: {len(m)}/345 construct residues mapped ({100*len(m)/345:.0f}%)")
    if collide:
        raise SystemExit(f"aborting: overlapping blocks at construct {sorted(set(collide))}")
    if reused:
        for k, c1, c2 in reused[:10]:
            print(f"     REUSE 9KGG {k} claimed by construct {c1} and {c2} (same xyz)")
        raise SystemExit("aborting: a 9KGG residue may back only ONE construct residue")
    if mism:
        for c, cb, k, kb in mism[:10]:
            print(f"     MISMATCH construct {c} ({cb}) vs 9KGG {k} ({kb})")
        raise SystemExit("aborting: 9KGG mapping must be exact")
    print("  base-identity check: all mapped positions agree (exact 1:1)")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["ID", "resname", "resid", "x_1", "y_1", "z_1"])
        w.writeheader()
        for i, base in enumerate(SEQ):
            p = m.get(i)
            w.writerow({"ID": f"q_{i+1}", "resname": base, "resid": i + 1,
                        "x_1": f"{p[0]:.3f}" if p else "",
                        "y_1": f"{p[1]:.3f}" if p else "",
                        "z_1": f"{p[2]:.3f}" if p else ""})

    runs, filled = [], sorted(i + 1 for i in m)
    s = prev = filled[0]
    for v in filled[1:]:
        if v != prev + 1:
            runs.append((s, prev))
            s = v
        prev = v
    runs.append((s, prev))
    print(f"  contiguous mapped runs (construct): {runs}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
