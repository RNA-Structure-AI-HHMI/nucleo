---
id: nucleo_casp_fleet
kind: fleet
title: Nucleo CASP fleet
fleet_spec: fleet_specs/nucleo_casp_fleet.yaml
members:
  - id: PDB-1
    kind: member
    weights: {path: casp_fleet/PDB-1.pt, sha256: 3d004b62af192e8bb168b0dc8c01da62e87c983b316ade516a8f5292382282ff}
    step: 1499
    ema: 0.999
    runner: runner/predict_rna.py
    inputs: [sequence, rna_msa]
    templates: none
    fleet_member: PDB-1
  - id: PDB-2
    kind: member
    weights: {path: casp_fleet/PDB-2.pt, sha256: fcc26b4af64a6d83a989504ba1653d92f4dc6614e12d4904ece4b1cccf3ac19c}
    step: 5999
    ema: 0.999
    runner: runner/predict_rna.py
    inputs: [rna_chains_only, rna_msa, templates]
    templates: john_tbm
    fleet_member: PDB-2
  - id: Distilled-1
    kind: member
    weights: {path: casp_fleet/Distilled-1.pt, sha256: da4c45a75abb0f800cc0f2e0a8b41e8d0729418b24cc78c3168697b8b9ed68e7}
    step: 6999
    ema: 0.999
    runner: runner/predict_rna.py
    inputs: [rna_chains_only, rna_msa, templates]
    templates: john_tbm
    fleet_member: Distilled-1
  - id: Distilled-2
    kind: member
    weights: {path: casp_fleet/Distilled-2.pt, sha256: 9fc38e1383b57a2589cfbfedbc76c14db54307cee744f56bcc6fe7cb4ca079d1}
    step: 999
    ema: 0.999
    runner: runner/predict_rna.py
    inputs: [sequence, rna_msa, templates]
    templates: john_tbm
    fleet_member: Distilled-2
  - id: Distilled-3
    kind: member
    weights: {path: casp_fleet/Distilled-3.pt, sha256: c2ad537af7b9759498369c9c21580c6092ff239882956e6b82ad726a38b6ba6a}
    step: 3499
    ema: 0.999
    runner: runner/predict_rna.py
    inputs: [sequence, rna_msa, templates]
    templates: john_tbm
    fleet_member: Distilled-3
---

# Nucleo CASP fleet

The Nucleo CASP fleet pools five checkpoints: PDB-1, PDB-2, Distilled-1, Distilled-2 and Distilled-3. They are the
five checkpoints we found best by the end of CASP17. Each member predicts a target, and the fleet ships one structure
per member. A comparison of the fleet with a single checkpoint therefore compares an ensemble of five models with one.

## Starting point and credit

Nucleo builds on Protenix, an open-weights reproduction of AlphaFold 3, and starts from its v1.0.0 weights
(`protenix_base_20250630_v1.0.0`, training cutoff 30 June 2025). Every member descends from those weights. Protenix
code and weights carry the Apache License 2.0, and the parts of this repository derived from Protenix and the other
upstream projects listed in `NOTICE` keep that licence (`LICENSE-PROTENIX`). The Nucleo weights are licensed under the Apache License 2.0 (`LICENSE`).

## Architecture

The AlphaFold 3 architecture as reimplemented in Protenix, with the RNA template module of Nucleo (binned C1'
distances from up to four 3D templates, with 1D and 2D chemical mapping profiles, two Pairformer blocks), a chemical
mapping head and a confidence head that predicts pLDDT and the predicted aligned error (pTM and RNA pTM). The fleet
members have no contact map module: contacts enter the template module as one more input and share its two Pairformer
blocks with templates and chemical mapping.

## Members and training

All five trained on RNA-containing PDB entries released on or before 30 June 2025, from a list of 5,548 entries, under
earlier training settings than Nucleo post-CASP. Each member ends with a confidence-head stage on a frozen trunk. The
four template members read JohnTBM templates (an automated sequence-similarity search over the PDB).

| Member | Training data | Chains it reads | Templates |
|---|---|---|---|
| PDB-1 | PDB entries | all chains and biological ligands | none |
| PDB-2 | PDB entries | RNA chains only | JohnTBM |
| Distilled-1 | PDB entries and an early distillation set of predicted Ribonanza-2 structures | RNA chains only | JohnTBM |
| Distilled-2 | PDB entries and an early distillation set of predicted Ribonanza-2 structures | all chains and biological ligands | JohnTBM |
| Distilled-3 | PDB entries and an early distillation set of predicted Ribonanza-2 structures | all chains and biological ligands | JohnTBM |

- Each file holds the EMA weights of the member's confidence-head stage, decay 0.999. For the Distilled members the
  weights files store no decay; 0.999 is the value their provider recorded with the files. Not recorded: the training data of the Distilled members' confidence stages.
- The early Ribonanza-2 distillation set is not one of this release's training cells.
- The five fleet checkpoints also predicted the Ribonanza-2 structures that Nucleo post-CASP trains on.

## Inputs

- Sequences of the RNA chains and of any protein and DNA chains and ligands, as an input JSON
  (`docs/input_json.md`). PDB-2 and Distilled-1 drop protein, DNA and ligands from the input.
- An RNA multiple sequence alignment from rMSA for each RNA chain of 20 nucleotides or more.
- JohnTBM templates, pre-split per chain, for the four template members. PDB-1 reads no templates.
- The fleet spec gives no chemical mapping profiles or contacts.

Spec: `fleet_specs/nucleo_casp_fleet.yaml`. `fleet_specs/smoke.yaml` runs PDB-1 alone, for a quick check.

## Evaluation protocol

Each member predicts 3 seeds (101-103) x 5 diffusion samples, 75 structures per target in all. The fleet takes each
member's structure with the highest pLDDT, five structures per target, ordered by pLDDT, and relaxes each by OpenMM
energy minimisation (Amber14, GBn2 implicit solvent, 100 iterations). The numbers below come from one re-run of the
fleet on all targets on NVIDIA A100 GPUs at one code version, with JohnTBM templates and rMSA alignments. We predict
and score the four targets deposited as two crystallographic copies (9G4Q, 9HRD, 9M6C, 9M6D) as monomers.

The evals harness (`evals/`) produced the numbers below with these settings. The command below runs the same protocol
through the prediction path; its coordinates are not bit-identical to the evaluation structures.

```bash
python fleet_predict.py --input_json my.json --fleet_spec fleet_specs/nucleo_casp_fleet.yaml \
  --seeds 101,102,103 --n_sample 5 --top_n 5 --max_per_ckpt 1 --rank_by plddt --postprocess openmm
```

## Results on the evaluation set

The evaluation set holds 60 RNA-containing structures determined after the training cutoff (`eval_internal` 33,
`eval_external` 27; 35 natural, 25 synthetic). Each value is the mean over targets of the best of the five shipped
structures, taken per metric. Intervals are 95% percentile bootstrap intervals over targets (10,000 resamples, seed
0). Full tables: `evals/paper_results/`.

| Targets | TM-score | lDDT |
|---|---|---|
| All 60 | 0.592 [0.540, 0.645] | 0.717 [0.691, 0.742] |
| Natural (35) | 0.684 [0.619, 0.747] | 0.744 [0.717, 0.771] |
| Synthetic (25) | 0.462 [0.410, 0.520] | 0.678 [0.635, 0.722] |

The results tables report no accuracy for a member alone.

## Intended use and limits

- Use it to ship five structures for an RNA or an RNA-containing complex from five checkpoints with different training
  data and inputs. For a single checkpoint, use Nucleo post-CASP (`../nucleo_post_casp.MODEL_CARD.md`).
- Accuracy is lower on synthetic RNAs (selected in vitro or designed) than on natural ones: mean best-of-5 TM-score
  0.462 against 0.684.
- The members' confidence scales differ: Distilled-1's RNA pTM runs above TM-score and Distilled-2's below it, so the
  raw confidence values of two members are on different scales.
- PDB-1 ships a template-free structure in every bundle. PDB-2 and Distilled-1 see only the RNA chains of a complex.
- We did not evaluate the fleet with atom templates, contacts or chemical mapping inputs.
