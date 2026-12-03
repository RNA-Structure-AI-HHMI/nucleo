#!/usr/bin/env python3
"""Stage 6 driver: OpenMM-relax + restore B-factors for every SELECTED A2445 ensemble model.

Reads ensemble/selected.tsv (ranked by confidence), and for each model:
  1. CIF -> PDB (RNA chain only, keep 1-456 numbering, pLDDT already in B-factor) into rna_only_inputs/
  2. OpenMM amber14 unrestrained min (run_openmm_variant.py, model-family v1, iter 100) into openmm/
  3. restore pLDDT B-factors (+ re-inject 5'-phosphate) into final/model_NN.pdb

Model NN = confidence rank (01 = most confident). Downstream QC (qc_ensemble.py) + CASP formatting
(format_casp_ensemble.py) consume ensemble/final/.

Usage: relax_ensemble.py [--iter 100]   (run in nucleo; OpenMM available there)
"""
import os, sys, csv, subprocess, argparse
import gemmi

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
ENS = os.path.join(PROJ, "ensemble")


def restore_bfactors_only(refined_pdb, original_pdb, out_pdb):
    """Copy per-atom B-factor (pLDDT) from the RAW prediction onto the RELAXED model, keyed on
    (resnum, atom_name). Does NOT re-inject the 5'-phosphate: OpenMM leaves a clean 5'-OH terminus,
    and copy-transplanting raw P/OP1/OP2 onto the relaxed O5' breaks the P-O5' bond (OST bad-bond).
    For a CASP ENSEMBLE target there is no template requiring the 5'-phosphate, so a clean 5'-OH is
    the correct, valid choice (skill: 5'-OP3 is OPTIONAL; the scoring axis is conformational fit)."""
    bfac = {}
    for ln in open(original_pdb):
        if ln.startswith("ATOM"):
            key = (int(ln[22:26]), ln[12:16].strip())
            bfac[key] = ln[60:66]
    out = []
    for ln in open(refined_pdb):
        if ln.startswith("ATOM"):
            key = (int(ln[22:26]), ln[12:16].strip())
            if key in bfac:
                ln = ln[:60] + bfac[key] + ln[66:]
        out.append(ln)
    open(out_pdb, "w").writelines(out)


def cif_to_rna_pdb(cif, out_pdb):
    """Write the RNA chain as chain A, resid preserved, standard atoms; B-factor carries pLDDT."""
    st = gemmi.read_structure(cif)
    st.setup_entities()
    # keep only the largest (RNA) polymer chain, drop waters/ligands
    model = st[0]
    keep = max(model, key=lambda c: sum(1 for r in c))
    ns = gemmi.Structure()
    ns.add_model(gemmi.Model("1"))
    nch = gemmi.Chain("A")
    for res in keep:
        if res.name.strip() not in ("A", "U", "G", "C"):
            continue
        nch.add_residue(res)
    ns[0].add_chain(nch)
    ns.write_pdb(out_pdb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iter", type=int, default=100)
    ap.add_argument("--ens-dir", default=ENS, help="working dir (rna_only_inputs/openmm/final); "
                    "BASE arm uses ensemble_base/ so the shipped AI_HHMI_SRV bundle is untouched")
    ap.add_argument("--selected", default=None)
    args = ap.parse_args()
    ens = args.ens_dir
    if args.selected is None:
        args.selected = os.path.join(ens, "selected.tsv")

    rows = list(csv.DictReader(open(args.selected), delimiter="\t"))
    print(f"relaxing {len(rows)} selected models")
    inp_dir = os.path.join(ens, "rna_only_inputs"); os.makedirs(inp_dir, exist_ok=True)
    for r in rows:
        nn = f"model_{int(r['rank']):02d}"
        cif = os.path.join(PROJ, r["path"])
        cif_to_rna_pdb(cif, os.path.join(inp_dir, nn + ".pdb"))
    print(f"  wrote {len(rows)} RNA-only PDBs -> {inp_dir}")

    # OpenMM relax (whole dir)
    out_dir = os.path.join(ens, "openmm")
    cmd = [sys.executable, os.path.join(HERE, "run_openmm_variant.py"),
           "--input-dir", inp_dir, "--input-glob", "model_*.pdb",
           "--out-dir", out_dir, "--variant", "openmm_only",
           "--model-family", "v1", "--openmm-iter", str(args.iter)]
    print("  OpenMM:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    # restore B-factors (+5'-P) per model
    final_dir = os.path.join(ens, "final"); os.makedirs(final_dir, exist_ok=True)
    ok = 0
    for r in rows:
        nn = f"model_{int(r['rank']):02d}"
        refined = os.path.join(out_dir, nn + ".openmm.pdb")
        orig = os.path.join(inp_dir, nn + ".pdb")
        out = os.path.join(final_dir, nn + ".pdb")
        if not os.path.exists(refined):
            print(f"  !! {nn}: OpenMM output missing — falling back to raw input")
            import shutil; shutil.copy(orig, out); continue
        restore_bfactors_only(refined, orig, out)
        ok += 1
    print(f"\nDONE: {ok}/{len(rows)} relaxed+restored -> {final_dir}")


if __name__ == "__main__":
    main()
