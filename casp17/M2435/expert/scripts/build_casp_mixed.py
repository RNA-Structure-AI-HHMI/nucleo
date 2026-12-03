#!/usr/bin/env python3
"""Build an M1435 CASP TS bundle whose models may differ in stoichiometry.

The campaign builder (projects/CAMPAIGN/scripts/build_casp_m1435.py) has
CHAIN_MAP as a module constant applied to all 5 ranks, so it cannot express "models 1-4
are 1:1:1 and model 5 is 2:1:1" -- widening the constant to cover the 2:1 model makes
ranks 1-4 emit the 18-nt RNA as alphabetic chain 'B' and then die on a missing chain D.
Everything else (5'-phosphate NeRF rebuild, pLDDT restoration, ATOM/TER formatting) is
imported from that script rather than duplicated.

Chain rule for an M-target: protein ALPHABETIC, RNA NUMERIC, protein first.
  1:1:1 model  prediction A,B,C     -> submission A , 0 , 1
  2:1:1 model  prediction A,B,C,D   -> submission A , B , 0 , 1
The second protein copy is renumbered 1-562 like the first, NOT 563-1124: CASP's
"no target residue may be repeated" is applied per chain ID, and the residue-numbering
variant fails the template atom-set check (verified).

STOICH is a per-MODEL record ("should be placed after the MODEL keyword and correspond
to the stoichiometry of model coordinates"), which is the one place the format lets a
bundle say its models differ. A1B1C1 / A2B1C1 with A=protein, B=18-nt RNA, C=42-nt RNA.

Usage:
  build_casp_mixed.py --relaxed DIR --raw DIR --author CODE --method FILE --out FILE
                      [--stoich]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

CAMPAIGN = Path("$NUCLEO_REPO/projects/CAMPAIGN/scripts")
sys.path.insert(0, str(CAMPAIGN))
from build_casp_m1435 import atom_line, parse_model, plddt_lookup, ter_line  # noqa: E402
from phosphate_geom import rebuild_phosphate  # noqa: E402

RNA_CHAINS = {"B", "C", "D"}  # in prediction lettering; which are RNA depends on the model


def chain_map_for(chains: set) -> list:
    """(submission_chain, prediction_chain) pairs, protein first then RNA numeric."""
    if chains == {"A", "B", "C"}:
        return [("A", "A"), ("0", "B"), ("1", "C")]
    if chains == {"A", "B", "C", "D"}:
        return [("A", "A"), ("B", "B"), ("0", "C"), ("1", "D")]
    raise SystemExit(f"unhandled chain set {sorted(chains)}")


def stoich_for(chains: set) -> str:
    return "STOICH A1B1C1" if len(chains) == 3 else "STOICH A2B1C1"


def build_model(relaxed_pdb, raw_pdb, rna_pred_chains):
    """-> (list of ATOM/TER lines, chain set). Rebuilds the 5'-phosphate per RNA chain."""
    ch = parse_model(relaxed_pdb)
    exact, res_mean, phos, raw_frame = plddt_lookup(raw_pdb)
    lines, serial, n_fb = [], 0, 0
    for sub_ch, our_ch in chain_map_for(set(ch)):
        atoms = list(ch[our_ch])
        if (our_ch in rna_pred_chains and our_ch in phos and phos[our_ch]
                and our_ch in raw_frame
                and all(a in raw_frame[our_ch] for a in ("O5'", "C5'", "C4'"))):
            rel_frame = {a: (x, y, z) for (rn, rname, a, x, y, z, e) in atoms
                         if rn == 1 and a in ("O5'", "C5'", "C4'")}
            raw_phos_xyz = {an: (x, y, z) for (an, x, y, z, b, e) in phos[our_ch]}
            other_heavy = [(x, y, z) for c2 in ch for (rn, rname, a, x, y, z, e) in ch[c2]
                           if not (c2 == our_ch and rn == 1 and a in ("O5'", "C5'"))]
            rebuilt = rebuild_phosphate(raw_frame[our_ch], raw_phos_xyz, rel_frame, other_heavy)
            rname1 = next(a[1] for a in atoms if a[0] == 1)
            bmap = {an: b for (an, x, y, z, b, e) in phos[our_ch]}
            emap = {an: e for (an, x, y, z, b, e) in phos[our_ch]}
            atoms = [(1, rname1, an, *rebuilt[an], emap[an]) for an in ("P", "OP1", "OP2")] + atoms
            for an in ("P", "OP1", "OP2"):
                exact[(our_ch, 1, an)] = bmap[an]
        last = None
        for (rn, rname, an, x, y, z, elem) in atoms:
            serial += 1
            if (our_ch, rn, an) in exact:
                b = exact[(our_ch, rn, an)]
            else:
                b = res_mean.get((our_ch, rn), 50.0)
                n_fb += 1
            lines.append(atom_line(serial, an, rname, sub_ch, rn, x, y, z, b, elem))
            last = (rname, rn)
        serial += 1
        lines.append(ter_line(serial, last[0], sub_ch, last[1]))
    return lines, set(ch), n_fb


def rna_chains_of(pdb) -> set:
    """Which prediction chains are RNA (residue names in ACGU)."""
    ch = parse_model(pdb)
    return {c for c, atoms in ch.items()
            if {a[1] for a in atoms} <= {"A", "C", "G", "U"}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--relaxed", type=Path, required=True)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--author", required=True)
    ap.add_argument("--method", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stoich", action="store_true",
                    help="emit a per-model STOICH record (only meaningful for a mixed bundle)")
    a = ap.parse_args()

    method = [ln.rstrip() for ln in a.method.open() if ln.strip()]
    for m in method:
        assert len(f"METHOD {m}") <= 80, f"METHOD line >80: {m}"
    body = ["PFRMAT TS", "TARGET M2435", f"AUTHOR {a.author}"] + [f"METHOD {m}" for m in method]

    total_fb = 0
    for rk in range(1, 6):
        rel = a.relaxed / f"rank_{rk:02d}.pdb"
        raw = a.raw / f"rank_{rk:02d}.pdb"
        rna = rna_chains_of(str(rel))
        lines, chains, n_fb = build_model(str(rel), str(raw), rna)
        total_fb += n_fb
        body.append(f"MODEL {rk}")
        if a.stoich:
            body.append(stoich_for(chains))
        body.append("PARENT N/A")
        body += lines
        body.append("ENDMDL")
        print(f"  model {rk}: chains {sorted(chains)} -> "
              f"{[s for s, _ in chain_map_for(chains)]}  atoms={sum(1 for l in lines if l.startswith('ATOM'))}")
    a.out.write_text("\n".join(body) + "\nEND\n")

    txt = a.out.read_text()
    bvals = [float(l[60:66]) for l in txt.splitlines() if l.startswith("ATOM")]
    print(f"wrote {a.out}")
    print(f"  MODEL={txt.count(chr(10)+'MODEL ')} PARENT={txt.count('PARENT N/A')} "
          f"STOICH={txt.count('STOICH ')} "
          f"TER={sum(1 for l in txt.splitlines() if l.startswith('TER   '))} "
          f"ENDMDL={txt.count('ENDMDL')} END={txt.rstrip().endswith('END')}")
    print(f"  B-factor(pLDDT) {min(bvals):.1f}..{max(bvals):.1f} (must NOT be uniform) | "
          f"pLDDT fallbacks: {total_fb}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
