#!/usr/bin/env python3
"""Rebuild residue 1's P/OP1/OP2 in an already-formatted CASP TS ensemble bundle, in place, using the
FIXED repo `scripts/rebuild_5p_phosphate.py`, and change nothing else.

Why: A2445's bundles were built 2026-07-23 with the pre-fix rebuild, whose rotamer sweep silently
no-opped whenever the closest contact lay ON the O5'->C5' rotation axis (its distance is invariant under
the sweep, so `md > best` never fires). Result in the accepted 859 bundle: worst 5'-phosphate contact
**OP2...N3 of residue 1 = 1.591 A** (the phosphate sits inside its own base) and 14/49 models under
2.2 A — invisible to OST (0/0/0) and diluted to 0.41 by the aggregate Phenix clashscore. The repo fix
(commit dev:03, 2026-07-29) drops on-axis reference atoms; rebuilds with it land at >=2.6 A.

Only the 3 phosphate ATOM lines are rewritten. Atom serials, formatting, headers, every other atom and
the whole rest of the file stay byte-identical, and that is asserted before anything is written.

Each shipped model is matched back to its source prediction (for the phosphate's internal geometry) by
hashing its coordinate columns against <ens>/final/model_NN.pdb, then reading that rank's `path` from
<ens>/selected.tsv.

Usage: fix_5p_in_ts_bundle.py --bundle submission/ai_hhmi/A2445 --ens ensemble [--min-contact 2.2]
"""
import os, csv, sys, glob, hashlib, argparse
import numpy as np, gemmi

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(PROJ)))
from scripts.rebuild_5p_phosphate import rebuild_phosphate

PHOS = ("P", "OP1", "OP2")


def coord_key(path, skip_res1_phos=True):
    h = hashlib.md5()
    for l in open(path):
        if l.startswith("ATOM"):
            if skip_res1_phos and int(l[22:26]) == 1 and l[12:16].strip() in PHOS:
                continue
            h.update(l[30:54].encode())
    return h.hexdigest()


def raw_res1(cif):
    st = gemmi.read_structure(cif)
    ch = max(st[0], key=lambda c: sum(1 for r in c))
    r1 = next(r for r in ch if r.seqid.num == 1)
    frame, phos = {}, {}
    for a in r1:
        nm = a.name.strip()
        if nm in ("O5'", "C5'", "C4'"):
            frame[nm] = (a.pos.x, a.pos.y, a.pos.z)
        if nm in PHOS:
            phos[nm] = (a.pos.x, a.pos.y, a.pos.z)
    return frame, phos


def min_contact(lines):
    """closest distance from res-1 P/OP1/OP2 to any other heavy atom (excluding bonded O5')."""
    ph, oth = [], []
    for l in lines:
        if not l.startswith("ATOM"):
            continue
        r, nm = int(l[22:26]), l[12:16].strip()
        xyz = np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])
        if r == 1 and nm in PHOS:
            ph.append((nm, xyz))
        elif not (r == 1 and nm == "O5'"):
            oth.append((r, nm, xyz))
    best = (99.0, "")
    for n1, x in ph:
        for r2, n2, y in oth:
            d = float(np.linalg.norm(x - y))
            if d < best[0]:
                best = (d, f"{n1}...{n2} res{r2}")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True, help="the ./<target>/ dir of formatted TS files")
    ap.add_argument("--ens", required=True, help="ensemble dir holding selected.tsv + final/")
    ap.add_argument("--min-contact", type=float, default=2.2)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    bundle = os.path.join(PROJ, args.bundle); ens = os.path.join(PROJ, args.ens)

    src = {int(r["rank"]): r["path"] for r in csv.DictReader(
        open(os.path.join(ens, "selected.tsv")), delimiter="\t")}
    fin = {coord_key(f): int(os.path.basename(f)[6:8])
           for f in glob.glob(os.path.join(ens, "final", "model_*.pdb"))}
    models = sorted(glob.glob(os.path.join(bundle, "*TS*_[0-9]*")),
                    key=lambda f: int(f.rsplit("_", 1)[1]))
    print(f"{len(models)} models in {args.bundle}; {len(fin)} candidates in {args.ens}/final")

    before, after, n = [], [], 0
    for m in models:
        lines = open(m).read().splitlines(keepends=True)
        rank = fin.get(coord_key(m))
        if rank is None:
            raise SystemExit(f"{os.path.basename(m)}: no coordinate match in {args.ens}/final")
        raw_frame, raw_phos = raw_res1(os.path.join(PROJ, src[rank]))
        if len(raw_frame) != 3 or len(raw_phos) != 3:
            raise SystemExit(f"{os.path.basename(m)}: incomplete raw res-1 geometry")
        rel_frame, heavy = {}, []
        for l in lines:
            if not l.startswith("ATOM"):
                continue
            r, nm = int(l[22:26]), l[12:16].strip()
            xyz = (float(l[30:38]), float(l[38:46]), float(l[46:54]))
            if r == 1 and nm in PHOS:
                continue
            heavy.append(xyz)
            if r == 1 and nm in ("O5'", "C5'", "C4'"):
                rel_frame[nm] = xyz
        newp = rebuild_phosphate(raw_frame, raw_phos, rel_frame, heavy)

        out, changed = [], 0
        for l in lines:
            if l.startswith("ATOM") and int(l[22:26]) == 1 and l[12:16].strip() in PHOS:
                nm = l[12:16].strip(); x, y, z = newp[nm]
                nl = l[:30] + f"{x:8.3f}{y:8.3f}{z:8.3f}" + l[54:]
                out.append(nl); changed += 1 if nl != l else 0
            else:
                out.append(l)
        assert len(out) == len(lines), "line count changed"
        diffs = sum(1 for a, b in zip(lines, out) if a != b)
        assert diffs <= 3, f"{os.path.basename(m)}: {diffs} lines differ, expected <=3"
        b, a = min_contact(lines), min_contact(out)
        before.append(b[0]); after.append(a[0]); n += 1
        if not args.dry_run:
            open(m, "w").writelines(out)

    print(f"  min 5'-P contact  BEFORE: {min(before):.3f} A   AFTER: {min(after):.3f} A")
    print(f"  models < {args.min_contact} A  BEFORE: {sum(1 for d in before if d < args.min_contact)}/{n}"
          f"   AFTER: {sum(1 for d in after if d < args.min_contact)}/{n}")
    bad = sum(1 for d in after if d < args.min_contact)
    if bad:
        raise SystemExit(f"FAIL: {bad} model(s) still below {args.min_contact} A")
    print("  only the 3 res-1 phosphate lines changed in each file"
          + (" (DRY RUN — nothing written)" if args.dry_run else ""))


if __name__ == "__main__":
    main()
