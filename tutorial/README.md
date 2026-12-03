# Nucleo tutorial

Run your first prediction (a few minutes on one GPU), on a GPU host, from the repository root of an installed
checkout with the weights in place ([docs/install.md](../docs/install.md)):

```bash
bash tutorial/scripts/run_tutorial.sh 01_monomer_9OBM msa_on_tpl_off   # Nucleo post-CASP, predict + top 5 by pLDDT
```

Outputs land in `tutorial/outputs/01_monomer_9OBM/msa_on_tpl_off/`:
- `9OBM/seed_101/predictions/`: 5 structures (`.cif`, `.pdb`) and their confidence JSONs;
- `9OBM/top_5_by_plddt/`: the 5 ranked, with `manifest.tsv`.

## Chapters

| # | Chapter | Read it when you want to |
|---|---|---|
| 01 | [Predict](01_predict.md) | run `predict_rna.py` with Nucleo post-CASP on each example, and read the flags |
| 02 | [Conditioning](02_conditioning.md) | attach MSAs and templates to the input JSON |
| 03 | [Output and ranking](03_output_and_ranking.md) | understand the output files and pick the top predictions |
| 04 | [Troubleshooting](04_troubleshooting.md) | fix out-of-memory, MSA mismatches, wrong-model problems |
| 05 | [Postprocessing](05_postprocessing.md) | relax structures with OpenMM |
| 06 | [CASP fleet and specialists](06_casp_fleet_and_specialists.md) | advanced: run the Nucleo CASP fleet, the contact specialist or the atom template and contacts specialist |
| 07 | [Training and evaluation](07_training_and_evaluation.md) | train, fine-tune or evaluate a checkpoint on an LSF cluster |

## The examples

Five public PDB entries released after the training cutoff of the released checkpoints (30 June 2025):

| # | Archetype | Directory | PDB | Composition |
|---|---|---|---|---|
| 1 | RNA monomer | `examples/01_monomer_9OBM/` | 9OBM | 73 nt |
| 2 | RNA-protein complex | `examples/02_protein_complex_9RVP/` | 9RVP | 137 aa protein + 34 nt RNA |
| 3 | RNA-ligand | `examples/03_ligand_9HRO/` | 9HRO | 35 nt + tobramycin |
| 4 | RNA homodimer | `examples/04_dimer_9G4Q/` | 9G4Q | 52 nt x 2 |
| 5 | Template conditioning | `examples/05_templates_9M6C/` | 9M6C | 32 nt xanthine aptamer + GTP + xanthine |

9RVP, 9G4Q and 9M6C are also targets of the evaluation set (`eval_external`). 9G4Q is deposited as two crystal copies of
one RNA. The example uses it to show the `"count": 2` input; the evaluation predicts and scores it as a monomer
([docs/evaluation.md](../docs/evaluation.md), section 2), so its two-copy numbers here are not comparable with the
evaluation's.

Each directory has:
- `input_msa_{on,off}_tpl_{on,off}.json`: four ready inputs, the 2 x 2 grid of MSA and templates;
- `msa_<chain>.a3m`: the per-chain RNA MSA;
- `mmseqs_<chain>.templates.csv.gz`, `mmseqs_<chain>.hits.tsv`: the MMseqs2 templates and hit table of each RNA
  chain, from the search behind the evaluation's templates (`scripts/templates/mmseqs_one.py` runs it for a new
  target);
- `template_<chain>.templates.csv` (examples 1-4): JohnTBM templates (an automated sequence-similarity search over the
  PDB), the template input of the Nucleo CASP fleet (chapter 06);
- `groundtruth.cif`, `sequence.fasta`: for checking results.

The `tpl_on` inputs feed the MMseqs2 CSVs through the evaluation's identity gate (`"template_gate": "eval"`), as the
evaluation of Nucleo post-CASP does. For examples 1-4 the search finds no template (their hit tables are empty), so the
`tpl_on` runs get no template: their input features equal the `tpl_off` ones, and their outputs differ only by the
run-to-run spread of diffusion sampling.

Example 5 shows templates that pass the gate. The search finds 18 chains of the same aptamer in five other entries
(9M69, 9M6A, 9M6B, 9M6D, 9M6E), released a week before 9M6C, all at identity 1.0; the gate feeds four of them.
Superposed on 9M6C, their C1' atoms lie 0.5-0.7 A RMSD from its own, so the templates nearly give the answer. Its
`msa_A.a3m` holds the query alone, as in the evaluation, which has no MSA for this chain, so its `msa_on` inputs
featurize as `msa_off`. GTP is the transcript's 5'-terminal triphosphate, covalently bonded to residue 1 in the deposit;
the input gives it as a ligand, as the evaluation's input does.

Beyond the templates, the tutorial differs from the evaluation in one seed of 5 samples, unrelaxed structures,
`predict_rna.py` with its default kernels, and the two-copy 9G4Q.

## Which checkpoint

- **Nucleo post-CASP** (`release_data/checkpoints/nucleo_post_casp.pt`), the default of every chapter but 06. Its
  model card (`release_data/checkpoints/nucleo_post_casp.MODEL_CARD.md`) gives the evaluated protocol: 15 seeds x 5
  samples, top 5 by pLDDT, OpenMM relax, through `fleet_specs/nucleo_post_casp.yaml`.
- **The Nucleo CASP fleet and the specialists:** chapter 06.
- **Any other checkpoint:** `--load_checkpoint_dir <dir> --model_name <file stem>`. A release file carries its own
  config; a checkpoint of your own training run takes `--ckpt_config <profile>`
  ([docs/checkpoints.md](../docs/checkpoints.md), section 4).

## Not covered here

- Contacts and secondary structure on Nucleo post-CASP (`conditioning.contact_pairs`,
  `conditioning.secondary_structure`): supported, not shown in the examples. Contacts and atom templates on the
  specialists: chapter 06. Reference: [docs/conditioning.md](../docs/conditioning.md).
- Benchmark scoring: [`benchmark/scoring/README.md`](../benchmark/scoring/README.md); the paper's evaluation:
  [`evals/README.md`](../evals/README.md).
