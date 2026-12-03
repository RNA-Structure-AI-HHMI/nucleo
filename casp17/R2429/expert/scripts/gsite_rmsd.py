#!/usr/bin/env python3
"""R2429 round-3: an RMSD metric for omega-G188 and its P7 guanosine-binding site.

The expert asked for something the frozen CRITERIA contract does not measure: not the binary
DSSR class clause and not three H-bond distances, but an RMSD showing that omega-G and its
binding site match earlier group I structures, 9KGG above all. [paraphrased in this record copy]

METRIC DEFINITION (see --selftest for the validation that licenses it)
---------------------------------------------------------------------
Atom sets (heavy atoms only, no hydrogens, no sugar, no phosphate):
  OG_BASE  = omega-G purine base, 11 atoms  N9 C8 N7 C5 C6 O6 N1 C2 N2 N3 C4
  POCKET   = P7 pair bases, 19 atoms = G(11, as above) + C(8: N1 C2 O2 N3 C4 N4 C5 C6)
  SITE     = OG_BASE + POCKET, 30 atoms
Sugar/phosphate are excluded on purpose: the recognition event is base-base (Saenger 06-VI cHW
+ the C N4->O6 donation), the exogenous-G controls carry a 5'-phosphate the intronic omega-G
does not, and backbone atoms would make docked/exogenous poses incomparable.

Two superposition frames, both reported (they answer different questions):
  POCKET FRAME  Kabsch on POCKET only (19 atoms), model -> reference.
                og_rmsd_pocket = RMSD of OG_BASE afterwards.
                Answers "is a guanine base sitting in this molecule's own P7 pocket, in 9KGG's
                pose?" It is INDEPENDENT of where the pocket sits in the molecule, and it is the
                ONLY frame in which the cross-organism controls (1U6B/1ZZN/9V7N/9V7O, different
                sequence and numbering) can be measured at all. Primary metric.
                pocket_fit_rmsd = residual of that fit = how well the pocket's own geometry
                matches 9KGG's; it must be small or og_rmsd_pocket is meaningless.
  CORE FRAME    Kabsch on the 260-residue construct<->9KGG C1' correspondence (the frame the
                frozen CRITERIA contract already uses, CORE_BLOCKS in score_arms.py).
                og_rmsd_core  = RMSD of OG_BASE afterwards
                site_rmsd_core = RMSD of SITE (30 atoms) afterwards
                pocket_rmsd_core = RMSD of POCKET afterwards -- decomposes a bad og_rmsd_core
                into "the pocket itself is misplaced in the molecule" vs "the G is misdocked".
                Only defined for construct-numbered models, not for the cross-organism controls.

Reference is 9KGG (the expert named it): pocket G122/C197, omega-G G267, chain U.
Construct correspondence: G43 -> 9KGG G122, C118 -> 9KGG C197, G188 -> 9KGG G267.

Usage:
  gsite_rmsd.py --selftest
  gsite_rmsd.py --models a.pdb b.pdb --labels a b --out out.tsv
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import gemmi
import numpy as np

sys.path.insert(0, "$NUCLEO_REPO/projects/CAMPAIGN/scripts")
from score_arms import CIF9KGG, kabsch, core_pairs, c1p, load_struct  # noqa: E402

PUR = ["N9", "C8", "N7", "C5", "C6", "O6", "N1", "C2", "N2", "N3", "C4"]   # guanine base, 11
PYR = ["N1", "C2", "O2", "N3", "C4", "N4", "C5", "C6"]                     # cytosine base, 8

# (label, pocket_G, pocket_C, omegaG, exogenousG_or_None) as (chain, seqid)
REFSPEC = ("9KGG", ("U", 122), ("U", 197), ("U", 267), None)
CONTROLS = [
    ("1U6B", ("B", 130), ("B", 177), ("C", 206), None, "positive: docked omega-G (Azoarcus pre-step-2)"),
    ("1ZZN", ("B", 130), ("B", 177), ("C", 206), None, "positive: docked omega-G (replicate of 1U6B)"),
    ("9V7N", ("B", 129), ("B", 176), ("B", 205), ("B", 301), "negative: Pre-1S, omega-G out, GMP in"),
    ("9V7O", ("B", 129), ("B", 176), ("B", 205), ("B", 301), "negative: Pre-1S, omega-G out, GMP in"),
]
# construct numbering, single chain
CONSTRUCT = (None, 43, None, 118, None, 188)


def read(path):
    st = gemmi.read_structure(str(path))
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    st.setup_entities()
    return st


def find_res(st, chain, num):
    for ch in st[0]:
        if chain is not None and ch.name != chain:
            continue
        for r in ch:
            if r.seqid.num == num:
                return r
    raise KeyError(f"residue {chain}:{num} not found")


def base_atoms(res, names, what):
    """Heavy base atoms in a FIXED order. Missing atom -> raise (never silently short)."""
    out = []
    for n in names:
        a = res.find_atom(n, "*")
        if a is None:
            raise KeyError(f"{what}: residue {res.name}{res.seqid.num} missing atom {n}")
        out.append([a.pos.x, a.pos.y, a.pos.z])
    return np.array(out)


def site_atoms(st, gspec, cspec, ogspec):
    """Return (pocket 19x3, og_base 11x3). ogspec may be None -> og is None."""
    G = find_res(st, *gspec)
    C = find_res(st, *cspec)
    pocket = np.vstack([base_atoms(G, PUR, "pocket G"), base_atoms(C, PYR, "pocket C")])
    og = None
    if ogspec is not None:
        R = find_res(st, *ogspec)
        og = base_atoms(R, PUR, "omega-G/exogenous G")
    return pocket, og


def rmsd(A, B):
    return float(np.sqrt(np.mean(np.sum((A - B) ** 2, axis=1))))


def pocket_frame(mod_pocket, mod_og, ref_pocket, ref_og):
    """Superpose model POCKET onto reference POCKET; report fit residual and og RMSD."""
    R, t = kabsch(mod_pocket, ref_pocket)
    fit = mod_pocket @ R.T + t
    out = {"pocket_fit_rmsd": round(rmsd(fit, ref_pocket), 3)}
    if mod_og is not None:
        og = mod_og @ R.T + t
        out["og_rmsd_pocket"] = round(rmsd(og, ref_og), 3)
        out["og_centroid_dev_pocket"] = round(float(np.linalg.norm(og.mean(0) - ref_og.mean(0))), 3)
    return out


class Reference:
    def __init__(self):
        self.st = read(CIF9KGG)
        _, self.res = load_struct(CIF9KGG)
        self.c1 = c1p(self.res)
        self.pocket, self.og = site_atoms(self.st, REFSPEC[1], REFSPEC[2], REFSPEC[3])
        self.site = np.vstack([self.og, self.pocket])
        self.cp = core_pairs()


def score_model(path, ref, label=""):
    """Construct-numbered model: both frames."""
    st = read(path)
    _, res = load_struct(path)
    mc1 = c1p(res)
    row = {"label": label or Path(path).name, "file": str(path)}
    pocket, og = site_atoms(st, (None, 43), (None, 118), (None, 188))
    row.update(pocket_frame(pocket, og, ref.pocket, ref.og))

    have = [(c, k) for c, k in ref.cp if c in mc1 and k in ref.c1]
    P = np.array([mc1[c] for c, k in have])
    Q = np.array([ref.c1[k] for c, k in have])
    R, t = kabsch(P, Q)
    dev = np.linalg.norm(P @ R.T + t - Q, axis=1)
    row["core_n"] = len(have)
    row["core_rmsd"] = round(float(np.sqrt((dev ** 2).mean())), 3)
    fp = pocket @ R.T + t
    fo = og @ R.T + t
    row["og_rmsd_core"] = round(rmsd(fo, ref.og), 3)
    row["pocket_rmsd_core"] = round(rmsd(fp, ref.pocket), 3)
    row["site_rmsd_core"] = round(rmsd(np.vstack([fo, fp]), ref.site), 3)
    row["pocket_centroid_dev_core"] = round(float(np.linalg.norm(fp.mean(0) - ref.pocket.mean(0))), 3)
    return row


def score_control(spec, ref, scratch):
    label, g, c, ogs, exo, note = spec
    st = read(os.path.join(scratch, label + ".cif"))
    pocket, og = site_atoms(st, g, c, ogs)
    row = {"label": label, "note": note}
    row.update(pocket_frame(pocket, og, ref.pocket, ref.og))
    if exo is not None:
        _, ex = site_atoms(st, g, c, exo)
        r2 = pocket_frame(pocket, ex, ref.pocket, ref.og)
        row["exo_rmsd_pocket"] = r2["og_rmsd_pocket"]
    return row


def selftest(scratch):
    ref = Reference()
    print("REFERENCE 9KGG  chain U  pocket G122/C197  omega-G G267")
    print(f"  atom counts: pocket {len(ref.pocket)}  og_base {len(ref.og)}  site {len(ref.site)}"
          f"  core C1' pairs {len(ref.cp)}")

    rows, checks = [], []

    # (0) reference against itself, through the same code path
    self_row = pocket_frame(ref.pocket, ref.og, ref.pocket, ref.og)
    rows.append({"label": "9KGG (self)", "note": "reference", **self_row})
    checks.append(("9KGG self pocket_fit == 0", self_row["pocket_fit_rmsd"] < 1e-6))
    checks.append(("9KGG self og_rmsd_pocket == 0", self_row["og_rmsd_pocket"] < 1e-6))

    # (0b) rigid-motion invariance: random rotation+translation must not change the metric
    rng = np.random.default_rng(0)
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    tv = rng.normal(size=3) * 37.0
    mv = pocket_frame(ref.pocket @ Q.T + tv, ref.og @ Q.T + tv, ref.pocket, ref.og)
    checks.append(("rigid-motion invariant (rot+trans of 9KGG -> 0)",
                   mv["pocket_fit_rmsd"] < 1e-6 and mv["og_rmsd_pocket"] < 1e-6))

    # (1) controls
    missing = [s[0] for s in CONTROLS if not os.path.exists(os.path.join(scratch, s[0] + ".cif"))]
    if missing:
        print(f"\n!! CONTROL FILES MISSING: {missing} -- metric NOT validated against them")
    for spec in CONTROLS:
        if spec[0] in missing:
            continue
        rows.append(score_control(spec, ref, scratch))

    print("\nCONTROLS (pocket frame, reference = 9KGG):")
    print(f"  {'label':14s} {'pocket_fit':>10s} {'og_rmsd':>9s} {'og_cen':>8s} {'exoG_rmsd':>10s}  note")
    for r in rows:
        print(f"  {r['label']:14s} {r.get('pocket_fit_rmsd',''):>10} {r.get('og_rmsd_pocket',''):>9}"
              f" {r.get('og_centroid_dev_pocket',''):>8} {r.get('exo_rmsd_pocket',''):>10}  {r.get('note','')}")

    by = {r["label"]: r for r in rows}
    if "1U6B" in by and "1ZZN" in by:
        pos = [by["1U6B"]["og_rmsd_pocket"], by["1ZZN"]["og_rmsd_pocket"]]
        checks.append(("positive controls 1U6B/1ZZN og_rmsd <= 1.5 A", max(pos) <= 1.5))
        checks.append(("pocket_fit of every control <= 0.6 A (frame transfers)",
                       max(r["pocket_fit_rmsd"] for r in rows) <= 0.6))
    if "9V7N" in by and "9V7O" in by:
        neg = [by["9V7N"]["og_rmsd_pocket"], by["9V7O"]["og_rmsd_pocket"]]
        checks.append(("negative controls 9V7N/9V7O og_rmsd >= 6.0 A", min(neg) >= 6.0))
        if "1U6B" in by:
            checks.append(("separation: max(positive) < min(negative)", max(pos) < min(neg)))
        exo = [by["9V7N"]["exo_rmsd_pocket"], by["9V7O"]["exo_rmsd_pocket"]]
        checks.append(("loose-but-real positive: 9V7N/9V7O exogenous GMP in-site <= 2.5 A",
                       max(exo) <= 2.5))

    print()
    for n, ok in checks:
        print(f"  {'OK  ' if ok else 'FAIL'} {n}")
    bad = [n for n, ok in checks if not ok]
    print("\nSELFTEST", "PASS" if not bad else f"FAIL: {bad}")
    return rows, (0 if not bad else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--scratch", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--labels", nargs="*", default=[])
    ap.add_argument("--out")
    a = ap.parse_args()

    if a.selftest:
        rows, rc = selftest(a.scratch)
        if a.out:
            keys = sorted({k for r in rows for k in r})
            with open(a.out, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=keys, delimiter="\t")
                w.writeheader()
                w.writerows(rows)
        return rc

    ref = Reference()
    labels = a.labels or [Path(m).name for m in a.models]
    rows = [score_model(m, ref, l) for m, l in zip(a.models, labels)]
    keys = list(rows[0].keys())
    if a.out:
        with open(a.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys, delimiter="\t", extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {a.out} ({len(rows)} rows)")
    for r in rows:
        print(r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
