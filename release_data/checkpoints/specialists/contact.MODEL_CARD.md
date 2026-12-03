---
id: contact_specialist
kind: checkpoint
title: Contact specialist
weights:
  path: specialists/contact.pt
  sha256: 8e63e9ef33c42594f318434a77dcfe6c96006342dd2fa94e2ec92dbcfaa7754a
step: 7999
ema: 0.999
runner: runner/predict_rna.py
inputs: [sequence, rna_msa, contacts]
templates: none
fleet_member: null
---

# Contact specialist

The contact specialist is a Nucleo checkpoint trained to follow contacts given as input. Use it when you know or
hypothesise contacts (base pairs, tertiary contacts, interface contacts) and want predictions that satisfy them.

## Starting point and credit

Nucleo builds on Protenix, an open-weights reproduction of AlphaFold 3, and starts from its v1.0.0 weights
(`protenix_base_20250630_v1.0.0`, training cutoff 30 June 2025). This checkpoint trained from those weights. Protenix
code and weights carry the Apache License 2.0, and the parts of this repository derived from Protenix and the other
upstream projects listed in `NOTICE` keep that licence (`LICENSE-PROTENIX`). The Nucleo weights are licensed under the Apache License 2.0 (`LICENSE`).

## Architecture

The architecture of the Nucleo CASP fleet: the AlphaFold 3 architecture as reimplemented in Protenix, with the RNA
template module of Nucleo and no contact map module. Contacts enter the template module as one more input, beside 3D
templates and chemical mapping profiles. Atom-level templates can enter through the input embedder.

## Training

- Data: RNA-containing PDB entries released on or before 30 June 2025, with no distillation set.
- 8,000 steps from the Protenix v1.0.0 weights. The released file is the EMA weights (decay 0.999).
- Conditioning during training: contacts derived from the true structure on 15% of examples, atom templates on 75% and
  3D templates on 5%. Training dropped the alignments on 25% of examples and the templates on 50%.

## Inputs

- Sequences of the RNA chains and of any protein and DNA chains and ligands, as an input JSON
  (`docs/input_json.md`), with the contacts as contact pairs in the same JSON.
- An RNA multiple sequence alignment from rMSA, or none.

Specs (`fleet_specs/`):

| Spec | Runs |
|---|---|
| `contact_specialist_msaon.yaml` | contacts on, MSA on, templates off |
| `contact_specialist_msaoff.yaml` | contacts on, MSA off, templates off |

## Results on the evaluation set

The paper reports no results for this checkpoint alone on the 60 evaluation targets, and `evals/paper_results/` has no
row for it. The Agentic Folding benchmark does not use it.

## Intended use and limits

- Use it to test a contact hypothesis: run it with and without the contacts, and compare the predictions.
- Check each prediction against the contacts you supplied before you use it.
- It trained on PDB entries alone.
- The shipped specs give it no templates or atom templates, although it trained with both.
