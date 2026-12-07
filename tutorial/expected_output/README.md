# Expected output

Each `<archetype>/MANIFEST.md` lists what a tutorial run produced: top-1 pLDDT, the top-1 prediction's TM-score and
stereochecked lDDT against `groundtruth.cif`, the best TM-score of the five kept predictions, and the wall time.

- Measured, not estimated: `tutorial/scripts/make_expected_output.py` scores a real run with `benchmark/scoring`.
- Checkpoint: the tutorial default, Nucleo post-CASP, one seed (101) of 5 samples, `run_tutorial.sh`. All five
  examples are PDB entries released after its training cutoff.
- Expect differences: diffusion sampling is not bit-reproducible across runs or GPU types. Two runs of seed 101 on
  one H200, each structure against its closest match in the other run (all-atom RMSD after superposition): 9OBM
  0.01 A; 9HRO without MSA 1.0-2.0 A, top-1 pLDDT 81.2 vs 83.1; 9G4Q without MSA three of five within 2.4 A, the
  other two 8 and 23 A from any. The sample files are numbered by rank, so the same structure can change number.
- What to compare: on a confident target the scores should match to about 0.01 (TM-score, lDDT) while top-1 pLDDT
  moves by a few tenths. Three fresh installs on one A100 (2026-12-03), 9OBM `msa_on_tpl_off`: top-1 pLDDT 85.2
  (85.6 here), TM-score 0.536-0.537 (0.536), lDDT 0.839 (0.839). On the low-confidence variants above, compare the
  best TM of 5, not single structures.
- The `tpl_on` rows of examples 1-4 get no template (README of the tutorial, "The examples"): their input features equal
  the `tpl_off` ones, and their numbers differ from the `tpl_off` rows by that run-to-run spread alone.

Re-measure after changing the examples or the default checkpoint:

```bash
: > walltimes.tsv
for A in 01_monomer_9OBM 02_protein_complex_9RVP 03_ligand_9HRO 04_dimer_9G4Q 05_templates_9M6C; do
  for V in msa_off_tpl_off msa_on_tpl_off msa_off_tpl_on msa_on_tpl_on; do
    t0=$SECONDS; bash tutorial/scripts/run_tutorial.sh $A $V; printf '%s\t%s\t%s\n' $A $V $((SECONDS - t0)) >> walltimes.tsv
  done
done
GPU="NVIDIA H200 (driver 615.71.09), nucleo env (torch 2.7.1, CUDA 12.8)"
GPU="$GPU, cuEquivariance 0.9.1 triangle kernels and the prebuilt layer-norm kernel"
python tutorial/scripts/make_expected_output.py --gpu "$GPU" --walltimes walltimes.tsv
```

Without `--walltimes` the Wall time column reads `n/a`.

Predictions land in `tutorial/outputs/` (gitignored), so no structures are committed.
