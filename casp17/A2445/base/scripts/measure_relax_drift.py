#!/usr/bin/env python3
"""How far did the OpenMM relax move each ensemble model away from the prediction it came from?

For an ENSEMBLE target the deliverable IS the conformation, so a relax setting has to be judged on
drift as well as on clashscore: a longer minimization that quietly rotates the SAMURI guest has
changed the very thing being assessed. Per model, against the raw pre-relax PDB:

  allatom_rmsd  - all heavy atoms matched on (resnum, atom name); the re-injected 5'-P is excluded
  c1_rmsd       - C1' only, no superposition (the models share a frame)
  guest_shift   - superpose on the SCAFFOLD C1' (1-275 + 381-456), then RMSD over the GUEST C1'
                  (276-380) in that frame: exactly the conformational descriptor
                  ensemble_ingest.py clusters on, so this is the drift that would move a model
                  between ensemble conformers.

The raw reference comes from selected.tsv's `path` (the prediction CIF), NOT from
rna_only_inputs/model_NN.pdb: swap_bad_models.py replaces a rank's model and updates selected.tsv, but
leaves the stale pre-swap PDB in rna_only_inputs/, so keying on the directory silently compares two
different molecules (it reported 67 A of "drift" on a shipped model that is actually 0.38 A from its
source). `stale_input` flags any rank where the two disagree.

Usage: measure_relax_drift.py --ens-dir <dir> [--out <tsv>]
"""
import os, csv, glob, argparse
import numpy as np
import gemmi

SCAF = set(range(1, 276)) | set(range(381, 457))
GUEST = list(range(276, 381))


def read_pdb(path):
    """{(resnum, atomname): xyz}"""
    d = {}
    for ln in open(path):
        if ln.startswith("ATOM"):
            d[(int(ln[22:26]), ln[12:16].strip())] = (
                float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
    return d


def read_cif(path):
    """{(resnum, atomname): xyz} for the RNA chain of a prediction CIF."""
    st = gemmi.read_structure(path)
    ch = max(st[0], key=lambda c: sum(1 for r in c))
    return {(r.seqid.num, a.name.strip()): (a.pos.x, a.pos.y, a.pos.z) for r in ch for a in r}


def kabsch(P, Q):
    """rotation+translation taking P onto Q, plus the rmsd."""
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    Pr = (R @ (P - pc).T).T + qc
    return R, pc, qc, float(np.sqrt(((Pr - Q) ** 2).sum(1).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ens-dir", required=True)
    ap.add_argument("--selected", default=None)
    ap.add_argument("--proj", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or os.path.join(args.ens_dir, "relax_drift.tsv")
    sel = args.selected or os.path.join(args.ens_dir, "selected.tsv")
    src = {int(r["rank"]): r["path"] for r in csv.DictReader(open(sel), delimiter="\t")}

    rows = []
    for f in sorted(glob.glob(os.path.join(args.ens_dir, "final", "model_*.pdb"))):
        nn = os.path.basename(f)[:-4]
        rk = int(nn.split("_")[1])
        if rk not in src:
            print(f"  {nn}: no selected.tsv row — skip"); continue
        rel, raw = read_pdb(f), read_cif(os.path.join(args.proj, src[rk]))
        # is the staged rna_only_inputs PDB in sync with selected.tsv (i.e. was this rank swapped)?
        stale = ""
        raw_p = os.path.join(args.ens_dir, "rna_only_inputs", nn + ".pdb")
        if os.path.exists(raw_p):
            st = read_pdb(raw_p)
            kk = sorted(set(st) & set(raw))
            if kk:
                d = np.sqrt(((np.array([st[k] for k in kk]) -
                              np.array([raw[k] for k in kk])) ** 2).sum(1).mean())
                stale = "STALE" if d > 0.5 else ""
        common = sorted(set(rel) & set(raw))
        A = np.array([raw[k] for k in common]); B = np.array([rel[k] for k in common])
        allatom = float(np.sqrt(((A - B) ** 2).sum(1).mean()))

        c1 = [k for k in common if k[1] == "C1'"]
        A1 = np.array([raw[k] for k in c1]); B1 = np.array([rel[k] for k in c1])
        c1_rmsd = float(np.sqrt(((A1 - B1) ** 2).sum(1).mean()))

        sc = [k for k in c1 if k[0] in SCAF]
        gu = [k for k in c1 if k[0] in set(GUEST)]
        R, pc, qc, scaf_rmsd = kabsch(np.array([rel[k] for k in sc]), np.array([raw[k] for k in sc]))
        G = np.array([rel[k] for k in gu])
        Gr = (R @ (G - pc).T).T + qc
        Graw = np.array([raw[k] for k in gu])
        guest_shift = float(np.sqrt(((Gr - Graw) ** 2).sum(1).mean()))
        rows.append((nn, len(common), len(rel) - len(common), allatom, c1_rmsd, scaf_rmsd,
                     guest_shift, stale))

    with open(out, "w") as fh:
        fh.write("model\tn_matched\tn_added\tallatom_rmsd\tc1_rmsd\tscaf_fit_rmsd\tguest_shift"
                 "\tstale_input\n")
        for r in rows:
            fh.write("%s\t%d\t%d\t%.3f\t%.3f\t%.3f\t%.3f\t%s\n" % r)
    a = np.array([[r[3], r[4], r[6]] for r in rows])
    print(f"{len(rows)} models -> {out}")
    if len(rows):
        for j, nm in enumerate(("allatom_rmsd", "c1_rmsd", "guest_shift")):
            print(f"  {nm:<14} median {np.median(a[:,j]):.2f}  max {a[:,j].max():.2f} "
                  f"({rows[int(np.argmax(a[:,j]))][0]})")


if __name__ == "__main__":
    main()
