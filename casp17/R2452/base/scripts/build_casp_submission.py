#!/usr/bin/env python3
"""Build a CASP17 TS submission for R2452 from 5 shipped model PDBs.

R2452 is an **R-target** (RNA-only), so EVERY chain id must be NUMERIC — here a single chain `0`
(https://predictioncenter.org/casp17/index.cgi?page=format). Labelling it alphabetically is the
class of bug that bounced three M1377 submissions and cost a server deadline.

The 5'-phosphate. Our shipped models carry a free 5'-OH, which is the chemically correct terminus
for a self-cleavage PRODUCT (1DRZ and 1CX0 both start at ribozyme nt 1 with no P/OP1/OP2). But the
OFFICIAL R2452 template mandates P/OP1/OP2 on residue 1, and the template is the authority on the
atom set. So the phosphate is REBUILT here — from the raw prediction's own INTERNAL geometry
(bond/angle/dihedral) placed by NeRF onto the RELAXED C4'/C5'/O5' frame, then rotated about O5'-C5'
to the least-clashing rotamer. Copying the raw P/OP1/OP2 coordinates onto a relaxed (moved) sugar
breaks the P-O5' bond and the C5'-O5'-P angle and is a documented source of OST violations.
Terminal OP3 is OMITTED: it is optional, absent from the template, and an earlier CASP17 submission shipped without it and
was accepted.

Usage:
  build_casp_submission.py --inputs a.pdb b.pdb c.pdb d.pdb e.pdb \
      --raw-dir <dir with the matching raw picks> \
      --author <AUTHOR_CODE> --method-file method.txt.base \
      --output submissions/casp_upload/R2452_DASLAB_BASE.pdb
"""
import argparse
import os
import sys
import textwrap

import numpy as np

sys.path.insert(0, "$NUCLEO_REPO/scripts")
from rebuild_5p_phosphate import rebuild_phosphate, _bond, _angle, _nerf  # noqa: E402

TARGET = "R2452"
CHAIN = "0"                      # R-target: numeric
FRAME = ("O5'", "C5'", "C4'")
PHOS = ("P", "OP1", "OP2")
# ideal 5'-terminal phosphate internals (CCP4 monomer library targets)
IDEAL = {"P_O5": 1.614, "P_OP": 1.517, "OP_P_O5": 105.808, "OP1_P_OP2": 112.864, "P_O5_C5": 118.783}


def read_atoms(p):
    return [l.rstrip("\n") for l in open(p) if l.startswith(("ATOM", "HETATM"))]


def an(l):
    return l[12:16].strip()


def rn(l):
    return int(l[22:26])


def xyz(l):
    return (float(l[30:38]), float(l[38:46]), float(l[46:54]))


def setxyz(l, v):
    return "%s%8.3f%8.3f%8.3f%s" % (l[:30], v[0], v[1], v[2], l[54:])


def phos_sane(frame, phos, tb=0.10, ta=8.0):
    """Is the RAW phosphate's own internal geometry close to ideal? rebuild_phosphate PRESERVES
    those internals by design, so a malformed raw phosphate would be propagated into the shipped
    model. Check first; idealize if bad."""
    bad = []
    if abs(_bond(phos["P"], frame["O5'"]) - IDEAL["P_O5"]) > tb:
        bad.append("P-O5'=%.3f" % _bond(phos["P"], frame["O5'"]))
    for op in ("OP1", "OP2"):
        if abs(_bond(phos[op], phos["P"]) - IDEAL["P_OP"]) > tb:
            bad.append("P-%s=%.3f" % (op, _bond(phos[op], phos["P"])))
    if abs(_angle(phos["OP1"], phos["P"], phos["OP2"]) - IDEAL["OP1_P_OP2"]) > ta:
        bad.append("OP1-P-OP2=%.1f" % _angle(phos["OP1"], phos["P"], phos["OP2"]))
    return (not bad), ",".join(bad)


def ideal_on(frame):
    C4, C5, O5 = frame["C4'"], frame["C5'"], frame["O5'"]
    P = _nerf(C4, C5, O5, IDEAL["P_O5"], IDEAL["P_O5_C5"], 180.0)
    OP1 = _nerf(C5, O5, P, IDEAL["P_OP"], IDEAL["OP_P_O5"], 60.0)
    OP2 = _nerf(C5, O5, P, IDEAL["P_OP"], IDEAL["OP_P_O5"], -60.0)
    return {"P": P, "OP1": OP1, "OP2": OP2}


def build_model(final_pdb, raw_pdb, log):
    """Return the ATOM lines for one MODEL: chain renamed to `0`, residue 1's phosphate rebuilt."""
    fin = read_atoms(final_pdb)
    raw = read_atoms(raw_pdb)
    finf = {an(l): xyz(l) for l in fin if rn(l) == 1 and an(l) in FRAME}
    rawf = {an(l): xyz(l) for l in raw if rn(l) == 1 and an(l) in FRAME}
    rawp = {an(l): xyz(l) for l in raw if rn(l) == 1 and an(l) in PHOS}
    assert len(finf) == 3, "shipped model residue 1 missing frame atoms %s" % sorted(finf)

    # every other heavy atom of the shipped model, for the declash sweep. EXCLUDE residue 1's
    # own O5'/C5' — they lie ON the rotation axis, so their distance to P/OP1/OP2 is invariant under
    # the sweep; leaving them in pins min_dist at the 1.60 A P-O5' bond and the sweep becomes a
    # provable no-op (that shipped a 1.925 A overlap on an earlier CASP17 target).
    keep = [l for l in fin
            if not (rn(l) == 1 and an(l) in ("O5'", "C5'", "P", "OP1", "OP2", "OP3"))
            and not an(l).startswith("H")]
    other = [xyz(l) for l in keep]
    # element symbols, so the declash sweep can score vdW CLEARANCE rather than a bare distance.
    # Without this the sweep is blind to a phosphorus contact: P (vdW 1.80) at 2.67 A from N (1.55)
    # is a 0.68 A overlap that a 2.5 A bare-distance gate reports as fine.
    other_el = [(l[76:78].strip() or an(l)[0]) for l in keep]

    # The rotamer sweep of torsion beta alone cannot always clear this site: R2452 is a self-cleavage PRODUCT,
    # whose active site is packed around a 5'-OH, and the official template nonetheless mandates a
    # phosphate. So try BOTH admissible internal geometries -- the prediction's own, and the ideal
    # CCP4 monomer-library values -- sweep each, and keep whichever gives the better vdW clearance.
    # Both are valid phosphates; this only changes which one we place.
    opts = []
    if len(rawf) == 3 and len(rawp) == 3:
        ok, why = phos_sane(rawf, rawp)
        if ok:
            opts.append(("raw internals",
                         rebuild_phosphate(rawf, rawp, finf, other, other_elements=other_el)))
        else:
            opts.append(("raw internals REJECTED (%s)" % why, None))
    opts.append(("idealized internals",
                 rebuild_phosphate(finf, ideal_on(finf), finf, other, other_elements=other_el)))

    from rebuild_5p_phosphate import VDW as _V
    _oh = np.array(other)
    _rad = np.array([_V.get((e or "C").upper()[:1], 1.70) for e in other_el])
    def _clear(np_):
        w = 1e9
        for k, el in zip(PHOS, ("P", "O", "O")):
            w = min(w, float((np.linalg.norm(_oh - np.array(np_[k]), axis=1) - (_V[el] + _rad)).min()))
        return w
    scored = [(_clear(v), t, v) for t, v in opts if v is not None]
    scored.sort(key=lambda x: -x[0])
    _, src, newp = scored[0]
    if len(scored) > 1:
        src = "%s (beat %s by %.3f A)" % (src, scored[1][1], scored[0][0] - scored[1][0])

    # verify the rebuilt geometry before it can ship
    b = _bond(newp["P"], finf["O5'"])
    a = _angle(newp["P"], finf["O5'"], finf["C5'"])
    from rebuild_5p_phosphate import VDW
    oh = np.array(other)
    rad = np.array([VDW.get((e or "C").upper()[:1], 1.70) for e in other_el])
    md = 1e9
    for k, el in zip(PHOS, ("P", "O", "O")):
        d = np.linalg.norm(oh - np.array(newp[k]), axis=1) - (VDW[el] + rad)
        md = min(md, float(d.min()))
    assert 1.50 <= b <= 1.72, "P-O5' bond %.3f A out of range" % b
    assert 110.0 <= a <= 130.0, "C5'-O5'-P angle %.1f deg out of range" % a
    log.append((os.path.basename(final_pdb), src, b, a, md))

    # emit: residue 1 gets P/OP1/OP2 first (PDB convention), then the rest unchanged
    tmpl = [l for l in fin if rn(l) == 1][0]
    out = []
    for name in PHOS:
        l = "%s %-3s%s" % (tmpl[:12], name, tmpl[16:])
        # keep residue-1 B-factor (pLDDT) from the model's own O5'
        o5 = [x for x in fin if rn(x) == 1 and an(x) == "O5'"][0]
        l = l[:60] + o5[60:66] + l[66:]
        l = l[:76] + " P" if name == "P" else l[:76] + " O"
        out.append(setxyz(l.ljust(80), newp[name]))
    for l in fin:
        if rn(l) == 1 and an(l) in ("P", "OP1", "OP2", "OP3"):
            continue                       # replaced above / OP3 dropped
        out.append(l)
    # renumber atoms + force the chain id
    fixed = []
    for i, l in enumerate(out, 1):
        l = l.ljust(80)
        fixed.append("ATOM  %5d %s%s%s" % (i, l[12:21], CHAIN, l[22:80]))
    return fixed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs=5, required=True)
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--author", required=True)
    ap.add_argument("--method-file", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()

    # PDB/CASP records are 80 columns. "METHOD " is 7, so wrap the text at 73 — wrapping the source
    # file alone is not enough (that was an 80-col overflow in the first build).
    method = []
    for x in open(a.method_file):
        x = x.rstrip("\n")
        if x.strip():
            method.extend(textwrap.wrap(x.strip(), width=73) or [""])
    log = []
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    with open(a.output, "w") as f:
        f.write("PFRMAT TS\n")
        f.write("TARGET %s\n" % TARGET)
        f.write("AUTHOR %s\n" % a.author)
        for m in method:
            f.write("METHOD %s\n" % m)
        f.write("MODEL 1\n" if False else "")
        for i, p in enumerate(a.inputs, 1):
            raw = os.path.join(a.raw_dir, os.path.basename(p))
            lines = build_model(p, raw, log)
            f.write("MODEL %d\n" % i)
            f.write("PARENT N/A\n")
            for l in lines:
                f.write(l.rstrip() + "\n")
            last = lines[-1]
            f.write("TER   %5d %s%s%s\n" % (len(lines) + 1, last[12:21], CHAIN, last[22:27]))
            f.write("ENDMDL\n")
        f.write("END\n")

    print("wrote %s" % a.output)
    print("%-14s %-34s %8s %8s %12s" % ("model", "phosphate source", "P-O5'", "C5'O5'P", "vdW clearance"))
    for n, s, b, ang, md in log:
        print("%-14s %-34s %8.3f %8.1f %12.3f%s" % (n, s, b, ang, md, "" if md >= 0 else "   <-- OVERLAP"))


if __name__ == "__main__":
    main()
