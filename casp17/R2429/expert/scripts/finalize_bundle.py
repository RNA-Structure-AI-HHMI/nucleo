#!/usr/bin/env python3
"""Finalise the R2429 top-5: restore pLDDT B-factors + NeRF-rebuild the 5'-phosphate.

Two things OpenMM does that must be undone before submission:
  1. it flattens the B-factor column -- CASP rejects uniform B, and pLDDT is the useful signal;
  2. PDBFixer strips the 5'-terminal phosphate (P/OP1/OP2 of residue 1).

🚨 The phosphate must be REBUILT, not copied. The older restore_pdb_atoms_and_bfactors.py in
projects/CAMPAIGN/scripts/ transplants the RAW P/OP1/OP2 onto the relaxed sugar; relax
MOVES O5'/C5'/C4', so that breaks the P-O5' bond and the C5'-O5'-P angle (OST flags bad-bond z
-15..+16 -- verified on M1435). The canonical fix is scripts/rebuild_5p_phosphate.py: take the raw
pick's internal phosphate geometry and rebuild it on the RELAXED C4'-C5'-O5' frame via NeRF, then
rotate {P,OP1,OP2} about O5'->C5' to the least-clashing rotamer. Changes only those 3 atoms.

The terminal OP3 is deliberately NOT added: CASP accepts residue 1 with P/OP1/OP2 and no OP3
(verified accepted on an earlier CASP17 target, 2026-07-09).

Usage: python3 scripts/finalize_bundle.py --raw picks/expert/rna_only_inputs \
         --relaxed picks/expert/openmm --out picks/expert_final
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, "$NUCLEO_REPO/scripts")
from rebuild_5p_phosphate import rebuild_phosphate  # noqa: E402


def parse_pdb(p):
    return [l for l in Path(p).read_text().splitlines() if l.startswith(("ATOM", "HETATM"))]


def key(l):
    return (l[12:16].strip(), int(l[22:26]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--relaxed", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for rawf in sorted(Path(a.raw).glob("rank_*.pdb")):
        rank = rawf.stem
        relf = Path(a.relaxed) / f"{rank}.openmm.pdb"
        if not relf.exists():
            print(f"  {rank}: no relaxed file, skipping"); continue

        raw, rel = parse_pdb(rawf), parse_pdb(relf)
        bf = {key(l): l[60:66] for l in raw}          # pLDDT lives in the raw B-factor column

        # 1. restore pLDDT B-factors
        fixed, n_bf = [], 0
        for l in rel:
            k = key(l)
            if k in bf:
                l = l[:60] + bf[k] + l[66:]; n_bf += 1
            fixed.append(l)

        # 2. NeRF-rebuild the 5'-phosphate onto the RELAXED frame
        xyz = lambda l: (float(l[30:38]), float(l[38:46]), float(l[46:54]))
        raw_frame = {k[0]: xyz(l) for l in raw for k in [key(l)]
                     if k[1] == 1 and k[0] in ("O5'", "C5'", "C4'")}
        raw_phos = {k[0]: xyz(l) for l in raw for k in [key(l)]
                    if k[1] == 1 and k[0] in ("P", "OP1", "OP2")}
        rel_frame = {k[0]: xyz(l) for l in fixed for k in [key(l)]
                     if k[1] == 1 and k[0] in ("O5'", "C5'", "C4'")}
        if len(raw_frame) < 3 or len(raw_phos) < 3 or len(rel_frame) < 3:
            raise SystemExit(f"ABORT {rank}: incomplete frame/phosphate "
                             f"(raw_frame {len(raw_frame)}, raw_phos {len(raw_phos)}, "
                             f"rel_frame {len(rel_frame)})")
        # exclude res-1 O5'/C5' from the declash targets: the phosphate is bonded to them
        others = [xyz(l) for l in fixed
                  if not (key(l)[1] == 1 and key(l)[0] in ("O5'", "C5'"))]
        newp = rebuild_phosphate(raw_frame, raw_phos, rel_frame, others)

        # emit: strip any existing res-1 phosphate, then insert the rebuilt atoms at the top
        body = [l for l in fixed
                if not (key(l)[1] == 1 and key(l)[0] in ("P", "OP1", "OP2", "OP3"))]
        tmpl = body[0]
        newlines = []
        for i, nm in enumerate(("P", "OP1", "OP2")):
            x, y, z = newp[nm]
            el = "P" if nm == "P" else "O"
            newlines.append(f"ATOM  {i+1:>5} {nm:<4}{tmpl[16:30]}"
                            f"{x:>8.3f}{y:>8.3f}{z:>8.3f}{tmpl[54:60]}{tmpl[60:66]}"
                            f"{'':10}{el:>2}")
        newlines += body

        # verify ONLY the phosphate differs from the relaxed input
        idx = {key(l): l[30:54] for l in fixed}
        bad = [key(l) for l in newlines
               if key(l) in idx and idx[key(l)] != l[30:54]
               and key(l) not in {("P", 1), ("OP1", 1), ("OP2", 1)}]
        (out / f"{rank}.pdb").write_text("\n".join(newlines) + "\nEND\n")
        print(f"  {rank}: B-factors restored {n_bf}/{len(rel)}; phosphate rebuilt (3 atoms); "
              f"non-phosphate coords altered: {len(bad)}")
        if bad:
            raise SystemExit(f"ABORT {rank}: rebuild altered non-phosphate atoms {bad[:5]}")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
