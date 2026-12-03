#!/usr/bin/env python3
"""Build a REGISTER-THREADED multi-slot C1' template for R2453 / R2454.

Why not sequence alignment: every deposited BCL2 rG4 (7Q6L / 7Q48 / 7QA2) folds with
tract 2 = G9-G10-G11.  Both CASP targets carry 11A, which forces tract 2 = G8-G9-G10.
A naive residue-index alignment therefore places the whole tract-2 column one position
off and imports the templates' 5/1/4 loop partition where the targets need 4/2/4.

So we map by STRUCTURAL ROLE (tetrad column + layer), not by sequence index, and we
transfer ONLY positions that are experimentally determined:
  - the 12 core guanines            (measured ensemble RMSF 0.14 - 1.00 A)
  - optionally the A16 loop anchor  (measured 0.67 - 1.69 A)
Everything else in the templates (C5 A6 U7 U17 C18 at 2.8 - 6.7 A) is force-field
output, not measurement, and is left blank so the token-3D coords-mask ignores it.

Usage:
  build_register_template.py --target R2454 --register A --out fleet_inputs/R2454/A.templates.csv
"""
import argparse, csv, os
import numpy as np
import gemmi

SEQ = {
    "R2453": "GGGCCAUGGGAUGGGGUCUGGG",
    "R2454": "GGGCCAUGGGAUGGGAUCUGGG",
}

# Measured (scripts/analyze_templates.py, DSSR consensus over 20/20 models, all three entries):
#   tetrads (1,9,13,20) (2,10,14,21) (3,11,15,22)
TEMPLATE_TRACTS = [(1, 2, 3), (9, 10, 11), (13, 14, 15), (20, 21, 22)]
TEMPLATE_ANCHOR = {16: "A16"}      # well-ordered loop residue (RMSF 0.67-1.69 A)

# Target registers.  Tract 2 is FORCED to 8-9-10 in both targets by the 11A substitution.
TARGET_TRACTS = {
    ("R2454", "A"): [(1, 2, 3), (8, 9, 10), (13, 14, 15), (20, 21, 22)],
    # R2453 = R2454 + A16G -> tract 3 becomes GGGG at 13-16, two clean registers:
    ("R2453", "A"): [(1, 2, 3), (8, 9, 10), (13, 14, 15), (20, 21, 22)],   # spare G16 -> 3' face exit
    ("R2453", "B"): [(1, 2, 3), (8, 9, 10), (14, 15, 16), (20, 21, 22)],   # spare G13 -> 5' face entry
    ("R2453", "C15"): [(1, 2, 3), (8, 9, 10), (13, 14, 16), (20, 21, 22)],   # G15 everted
    ("R2453", "C14"): [(1, 2, 3), (8, 9, 10), (13, 15, 16), (20, 21, 22)],   # G14 everted
}
# Loop anchor transfer: target residue -> template residue, per (target, register).
# Only the 3'-outer-face exit residue (template A16) is well enough determined to move.
TARGET_ANCHOR = {
    ("R2454", "A"): {16: 16},
    ("R2453", "A"): {16: 16},
    ("R2453", "B"): {},            # in register B position 16 is core; no spare anchor
    ("R2453", "C15"): {},          # bulged: everted G is deliberately unpinned
    ("R2453", "C14"): {},
}


def medoid_model(st, core_ids):
    """Index of the ensemble model closest to the mean core conformation."""
    def core_xyz(m):
        pts = []
        for rid in core_ids:
            a = m[0][rid - 1].find_atom("C1'", "*")
            pts.append([a.pos.x, a.pos.y, a.pos.z])
        return np.array(pts)

    X = np.array([core_xyz(m) for m in st])
    Xc = X - X.mean(axis=1, keepdims=True)
    ref = Xc[0]
    aligned = []
    for x in Xc:
        U, _, Vt = np.linalg.svd(x.T @ ref)
        d = np.sign(np.linalg.det(U @ Vt))
        R = U @ np.diag([1, 1, d]) @ Vt
        aligned.append(x @ R)
    A = np.array(aligned)
    mean = A.mean(axis=0)
    rms = np.sqrt(((A - mean) ** 2).sum(axis=2).mean(axis=1))
    return int(np.argmin(rms))


def thread(cif, target, register, use_anchor=True):
    """Return {target_resid (1-based): gemmi.Position} threaded by tetrad role."""
    st = gemmi.read_structure(cif)
    st.setup_entities()
    tmpl_core = [r for t in TEMPLATE_TRACTS for r in t]
    mi = medoid_model(st, tmpl_core)
    m = st[mi]

    mapping = {}
    tgt_tracts = TARGET_TRACTS[(target, register)]
    for t_tgt, t_tpl in zip(tgt_tracts, TEMPLATE_TRACTS):
        for rt, rp in zip(t_tgt, t_tpl):
            mapping[rt] = rp
    if use_anchor:
        mapping.update(TARGET_ANCHOR[(target, register)])

    out, ident = {}, 0
    tseq = "".join(gemmi.find_tabulated_residue(r.name).one_letter_code.upper() for r in m[0])
    qseq = SEQ[target]
    for rt, rp in sorted(mapping.items()):
        a = m[0][rp - 1].find_atom("C1'", "*")
        if a is None:
            continue
        out[rt] = a.pos
        if qseq[rt - 1] == tseq[rp - 1]:
            ident += 1
    return out, ident, len(mapping), os.path.basename(cif).split(".")[0], mi + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, choices=sorted(SEQ))
    ap.add_argument("--register", required=True, choices=["A", "B", "C15", "C14"])
    ap.add_argument("--cifs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-anchor", action="store_true")
    a = ap.parse_args()

    qseq = SEQ[a.target]
    slots = []
    for c in a.cifs:
        mp, ident, ntot, name, mi = thread(c, a.target, a.register, use_anchor=not a.no_anchor)
        # similarity = fraction of threaded positions whose base identity is conserved,
        # floored so a register-threaded homolog core is never treated as noise.
        sim = round(0.60 + 0.35 * (ident / max(ntot, 1)), 4)
        slots.append(dict(map=mp, id=f"{name}_m{mi}", sim=sim, ident=ident, n=ntot))
        print(f"  slot {name} model {mi}: {len(mp)}/{len(qseq)} positions threaded, "
              f"{ident}/{ntot} base-identical, similarity={sim}")

    cols = ["ID", "resname", "resid"]
    for n in range(1, len(slots) + 1):
        cols += [f"x_{n}", f"y_{n}", f"z_{n}"]
    for n in range(1, len(slots) + 1):
        cols += [f"template_id_{n}", f"similarity_{n}", f"noise_scale_{n}", f"source_{n}"]

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for i, b in enumerate(qseq):
            row = {"ID": f"{a.target}_{i + 1}", "resname": b, "resid": i + 1}
            for n, s in enumerate(slots, start=1):
                p = s["map"].get(i + 1)
                row[f"x_{n}"] = p.x if p else ""
                row[f"y_{n}"] = p.y if p else ""
                row[f"z_{n}"] = p.z if p else ""
                row[f"template_id_{n}"] = s["id"]
                row[f"similarity_{n}"] = s["sim"]
                row[f"noise_scale_{n}"] = round(max(0.05, 0.80 - s["sim"]), 4)
                row[f"source_{n}"] = "template"
            w.writerow(row)
    print(f"wrote {a.out}  ({len(slots)} slots, register {a.register})")


if __name__ == "__main__":
    main()
