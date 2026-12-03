---
id: nucleo_post_casp
kind: checkpoint
title: Nucleo post-CASP
weights:
  path: nucleo_post_casp.pt
  sha256: 88a1d8ff7ba7e40632434067745e6cd0446fb154c6deaeb09895a99870d57d51
step: 2999
ema: null
runner: scripts/predict_with_chemmap.py
inputs: [sequence, rna_msa, templates, contacts, secondary_structure, chemical_mapping]
templates: mmseqs
fleet_member: null
---

# Nucleo post-CASP

Nucleo post-CASP is a single checkpoint for RNA 3D structure prediction. It predicts RNA monomers, RNA multimers and
RNA complexes with proteins, DNA and ligands. The quickstart and the tutorials use it. We trained it after CASP17,
with distillation sets that include structures the Nucleo CASP fleet predicted.

## Starting point and credit

Nucleo builds on Protenix, an open-weights reproduction of AlphaFold 3, and starts from its v1.0.0 weights
(`protenix_base_20250630_v1.0.0`, training cutoff 30 June 2025). Protenix code and weights carry the Apache License
2.0, and the parts of this repository derived from Protenix and the other upstream projects listed in `NOTICE` keep
that licence (`LICENSE-PROTENIX`). The Nucleo weights are licensed under the Apache License 2.0 (`LICENSE`).

## Architecture

The AlphaFold 3 architecture as reimplemented in Protenix, with these additions:

- An RNA template module in place of the AlphaFold 3 template embedder. It embeds binned C1' distances from up to four
  3D templates, one chain per slot, together with raw and binned 1D and 2D chemical mapping profiles, and runs two
  Pairformer blocks.
- A contact map module after the MSA module, with its own four Pairformer blocks. It reads contacts and dot-bracket
  secondary structures as 2D matrices; each token pair is in contact, far apart, in between or unknown.
- A chemical mapping head that predicts 1D reactivity (DMS, 2A3) and 2D profiles (M2-seq DMS, M2-seq 2A3, MOHCA) from
  the input embedding and distances in the predicted structure.
- A confidence head that predicts per-atom pLDDT and the predicted aligned error. From the predicted aligned error we
  compute pTM over all chains and an RNA pTM restricted to RNA tokens, with the RNA distance scale of US-align.

The checkpoint carries atom-level template weights, but we trained it with atom templates off. Do not give it atom
templates.

## Training

Two stages. The first trains on PDB entries released on or before 30 June 2025 and on predicted structures; the second
on PDB entries alone.

1. **Network.** We trained the whole network from the Protenix v1.0.0 weights with a fresh Adam optimiser, and gave
   the template module, the contact map module and the chemical mapping head fresh initial weights. Each step used a
   batch of 32 structures cropped to 512 tokens, for up to 30,000 steps. The learning rate rose to 1.8 x 10^-3 over
   1,000 steps and fell by a factor of 0.95 every 10,000 steps. We kept an exponential moving average (EMA) of the
   weights with decay 0.999, and selected the network by TM-score. The released trunk is the EMA weights.
2. **Confidence head.** We froze the trunk, the diffusion module, the contact map module and the chemical mapping
   head, and trained the confidence head on `train_pdb` entries at 0.1-4.0 A resolution. Each step used 8 structures
   cropped to 768 tokens, with a fresh optimiser, for 8,000 steps. The learning rate rose to 1.8 x 10^-3 over 1,000
   steps and was set to fall by a factor of 0.95 every 25,000 steps, so it stayed at its peak after warmup (the
   checkpoint's scheduler state; `tutorial/launchers/confidence_stage.sh` uses the same values). We selected the head
   by how well its pLDDT tracks lDDT. The released head is the raw weights (no EMA).

Training cells (`configs/configs_data.py`; data in `docs/datasets.md`):

| Cell | Content | Size | Weight | Share of draws |
|---|---|---|---|---|
| `train_pdb` | RNA-containing PDB entries released on or before 30 June 2025 | 5,527 entries | 70 | 58.3% |
| `distill_zwd` | predicted structures of natural RNA families from the Zasha Weinberg Database (ZWD) | 13,914 | 8 | 6.7% |
| `distill_rfam` | predicted structures of Rfam families | 2,129 | 9 | 7.5% |
| `distill_openknot_r9` | predicted structures of OpenKnot Round 9 designs | 7,002 | 8 | 6.7% |
| `distill_openknotbench` | predicted structures of OpenKnotBench Rounds 1-4 designs | 9,458 | 5 | 4.2% |
| `distill_ribonanza2` | predicted structures of Ribonanza-2 sequences | 782,561 | 20 | 16.7% |

- PDB entries: no resolution cap and no redundancy removal. We down-weighted entries from large sequence clusters, NMR
  entries (by a factor of 3) and cryo-EM entries at 8 A or worse (by a factor of 2), and removed single-atom ions and
  crystallisation additives. Training draws assemblies of up to 2,048 tokens, which leaves out most ribosomes and
  other large assemblies.
- Distillation sets: earlier Nucleo checkpoints predicted the four smaller sets, and the five Nucleo CASP fleet
  checkpoints predicted the Ribonanza-2 structures. A predicted structure entered a set when the teachers' predictions
  agreed with one another and, where measured chemical mapping or a family consensus exists, its base pairs agreed
  with that evidence.
- Chemical mapping: the chemical mapping head trained on measured 1D and 2D profiles of PDB chains whose profiles
  support the chain's 3D structure, and on each distilled RNA's own measured DMS and 2A3 profiles.

## Inputs

- Sequences of the RNA chains and of any protein and DNA chains and ligands, as an input JSON
  (`docs/input_json.md`).
- An RNA multiple sequence alignment from rMSA for each RNA chain of 20 nucleotides or more.
- Templates from an MMseqs2 search over the PDB. The default spec feeds a hit as a template when its local identity to
  the query is at least 0.9 over at least 25 aligned nucleotides (or 80% of a shorter chain). A chain longer than 150
  nucleotides with no passing hit at query coverage 0.3 or more gets its homologs instead: hits of local identity 0.7
  to 0.9 that meet the same aligned-length rule at query coverage 0.3 or more. Any other chain with no passing hit
  runs without templates.
- Optional: contacts and dot-bracket secondary structures (contact map module); 1D and 2D chemical mapping profiles.

Specs (`fleet_specs/`):

| Spec | Runs |
|---|---|
| `nucleo_post_casp.yaml` | MSA and MMseqs2 templates; contacts accepted |
| `nucleo_post_casp_tplfree.yaml` | MSA, no templates; contacts accepted |
| `nucleo_post_casp_contact.yaml` | as `nucleo_post_casp.yaml`, with contacts from the input |
| `nucleo_post_casp_curtpl.yaml` | MSA and curated templates, without the MMseqs2 hit rule |

## Evaluation protocol

15 seeds (101-115) x 5 diffusion samples, 75 structures per target. The five structures with the highest pLDDT ship,
each relaxed by OpenMM energy minimisation (Amber14, GBn2 implicit solvent, 100 iterations). Chemical mapping inputs
are off. We predict and score the four targets deposited as two crystallographic copies (9G4Q, 9HRD, 9M6C, 9M6D) as
monomers.

The evals harness (`evals/`) produced the numbers below with these settings. The command below runs the same protocol
through the prediction path; its coordinates are not bit-identical to the evaluation structures.

```bash
python fleet_predict.py --input_json my.json --fleet_spec fleet_specs/nucleo_post_casp.yaml \
  --seeds 101,102,103,104,105,106,107,108,109,110,111,112,113,114,115 --n_sample 5 \
  --max_per_ckpt 5 --top_n 5 --rank_by plddt --postprocess openmm
```

## Results on the evaluation set

The evaluation set holds 60 RNA-containing structures determined after the training cutoff (`eval_internal` 33,
`eval_external` 27; 35 natural, 25 synthetic). Each value is the mean over targets of the best of the five shipped
structures, taken per metric. Intervals are 95% percentile bootstrap intervals over targets (10,000 resamples, seed
0). Full tables: `evals/paper_results/`.

| Targets | TM-score | lDDT |
|---|---|---|
| All 60 | 0.621 [0.568, 0.673] | 0.730 [0.702, 0.757] |
| Natural (35) | 0.724 [0.667, 0.777] | 0.763 [0.739, 0.787] |
| Synthetic (25) | 0.476 [0.411, 0.544] | 0.684 [0.631, 0.736] |

Confidence against accuracy (15 structures per target, 900 structures; Spearman correlation with a target-level
bootstrap interval):

| Confidence | Accuracy | Spearman |
|---|---|---|
| RNA pTM | TM-score | 0.811 [0.688, 0.879] |
| pTM (all chains) | TM-score | 0.547 [0.316, 0.706] |
| pLDDT (structure) | lDDT | 0.449 [0.228, 0.625] |
| pLDDT (nucleotide, five shipped structures) | lDDT | 0.498 [0.416, 0.558] |

## Intended use and limits

- Use it to predict the 3D structure of an RNA or an RNA-containing complex from sequence, with an RNA alignment and,
  where a close template exists, MMseqs2 templates. For an ensemble of five checkpoints, see the Nucleo CASP fleet
  (`casp_fleet/MODEL_CARD.md`).
- Accuracy is lower on synthetic RNAs (selected in vitro or designed) than on natural ones: mean best-of-5 TM-score
  0.476 against 0.724.
- pLDDT runs above lDDT per nucleotide.
- pTM over all chains tracks TM-score less well than RNA pTM. Judge the global fold of a prediction by RNA pTM.
- We did not evaluate it with JohnTBM templates (an automated sequence-similarity search over the PDB), atom templates
  or chemical mapping inputs.
