---
id: atom_template_contacts_specialist
kind: checkpoint
title: Atom template and contacts specialist
weights:
  path: specialists/atom_template_contacts.pt
  sha256: e15335cf4541300c28341719903670045ef7ca6c4cd161d0a78b792680f245a7
step: 23999
ema: 0.999
runner: runner/predict_rna.py
inputs: [sequence, rna_msa, templates, atom_templates, contacts]
templates: curated
fleet_member: null
---

# Atom template and contacts specialist

The atom template and contacts specialist is a Nucleo checkpoint trained to follow atom-level templates: the all-atom
coordinates of chosen residues in a reference structure. It also follows contacts and 3D templates. The Agentic
Folding workflow runs it in two arms, and inference-time training can start from it.

## Starting point and credit

Nucleo builds on Protenix, an open-weights reproduction of AlphaFold 3, and starts from its v1.0.0 weights
(`protenix_base_20250630_v1.0.0`, training cutoff 30 June 2025). This checkpoint trained from those weights. Protenix
code and weights carry the Apache License 2.0, and the parts of this repository derived from Protenix and the other
upstream projects listed in `NOTICE` keep that licence (`LICENSE-PROTENIX`). The Nucleo weights are licensed under the Apache License 2.0 (`LICENSE`).

## Architecture

The architecture of the Nucleo CASP fleet: the AlphaFold 3 architecture as reimplemented in Protenix, with the RNA
template module of Nucleo and no contact map module. Contacts enter the template module as one more input. Atom-level
templates enter through the input embedder: for each atom, the raw coordinates of up to three template slots pass
through a two-layer network; the module averages the result over each token's atoms and adds it to the token
embedding.

## Training

- Data: RNA-containing PDB entries released on or before 30 June 2025, with no distillation set.
- 24,000 steps from the Protenix v1.0.0 weights. The released file is the EMA weights (decay 0.999).
- Conditioning during training: atom templates on 95% of examples and contacts on 5%, with up to three atom-template
  slots.

## Inputs

- Sequences of the RNA chains and of any protein and DNA chains and ligands, as an input JSON
  (`docs/input_json.md`).
- Atom templates: up to three reference structures and the mapping of their residues onto the target, in the input
  JSON. `runner/predict_rna.py` reads them; the fleet specs do not.
- Contacts as contact pairs in the input JSON, or 3D templates, or neither.
- An RNA multiple sequence alignment from rMSA, or none.

Specs (`fleet_specs/`):

| Spec | Arm | Runs |
|---|---|---|
| `atom_template_contacts_specialist_template_forward.yaml` | template-forward | 3D templates of a close molecule, MSA on, no contacts |
| `atom_template_contacts_specialist_de_novo_contact_msaoff.yaml` | de novo contact | contacts on, MSA off, no templates |

The Agentic Folding workflow runs the template-forward arm when the agent feeds a template of a close molecule, and
the de novo contact arm on a designed RNA for which RNet (RibonanzaNet) predicts at least one crossing pair, with the
predicted pairs as contacts.

## Inference-time training

Inference-time training can fit this checkpoint to one atomic motif for 20 steps and then sample from the fitted
weights. An expert builds the motif from known structures of related RNAs and from the literature. The `itt_motif`
cell holds the motif inputs (`docs/training.md`).

## Results on the evaluation set

The paper reports no results for this checkpoint alone on the 60 evaluation targets, and `evals/paper_results/` has no
row for it. Its two arms are part of the Agentic Folding benchmark, whose per-target results ship with the Agentic
Folding records.

## Intended use and limits

- Use it to impose a local geometry you trust, such as a motif from a close homolog, while the model predicts the rest
  of the structure.
- It trained on PDB entries alone. We did not measure it without an atom template, contacts or a template.
- An atom template conveys the positions of the template atoms. Check that the motif forms in the predictions before
  you rely on it.
