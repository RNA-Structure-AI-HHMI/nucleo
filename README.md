<h1 align="center">Nucleo</h1>

<p align="center">
  <b>Improved global accuracy in RNA structure prediction with Nucleo + Agentic Folding</b>
</p>

<p align="center">
  <a href="https://www.biorxiv.org/content/10.64898/2026.12.07.771142v1"><img alt="Paper (bioRxiv)" src="https://img.shields.io/badge/paper-bioRxiv-b31b1b.svg"></a>
  <a href="https://huggingface.co/RNA-Structure-AI-HHMI/nucleo"><img alt="Weights on Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20weights-Hugging%20Face-yellow.svg"></a>
  <a href="https://huggingface.co/spaces/chaitjo/nucleo"><img alt="Hugging Face Space" src="https://img.shields.io/badge/%F0%9F%A4%97%20demo-Hugging%20Face%20Space-orange.svg"></a>
  <a href="https://colab.research.google.com/github/RNA-Structure-AI-HHMI/nucleo/blob/main/notebooks/Nucleo.ipynb"><img alt="Open in Colab" src="https://img.shields.io/badge/notebook-Colab-F9AB00.svg?logo=googlecolab&logoColor=white"></a>
</p>

<p align="center">
  <a href="#models">Models</a> ·
  <a href="#install">Install</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#agentic-folding">Agentic Folding</a> ·
  <a href="#where-things-are">Where things are</a> ·
  <a href="#contributors">Contributors</a> ·
  <a href="#citation">Citation</a> ·
  <a href="#licence">Licence</a>
</p>

Nucleo is a co-folding model for RNA and its complexes. It builds on AlphaFold 3 and its open-weights reproduction
Protenix, with design decisions tailored to RNA: RNA-specific sequence alignments and templates, new modules for
conditioning on 3D templates, contact constraints and chemical reactivity, and self-distillation from over 800,000
predicted RNA structures. Nucleo drives Agentic Folding, a workflow in which an AI agent researches the literature on a
target, curates Nucleo's inputs and selects among its predictions.

<p align="center">
  <img src="docs/assets/nucleo_overview.png" alt="Nucleo takes sequences and ligands with optional RNA alignments, 3D templates, contact maps and chemical reactivity, and predicts the 3D structure, its confidence and chemical reactivity; an AI agent curates the inputs and selects among the predictions" width="100%">
</p>

<p align="center">
  <img src="docs/assets/accuracy_60_targets.png" alt="Mean best-of-5 TM-score, GDT-TS and lDDT on 35 natural and 25 synthetic RNA targets for the oracle template, AlphaFold 3, Protenix, the Nucleo CASP fleet, the fleet with Agentic Folding and Nucleo post-CASP" width="100%">
</p>

Mean best-of-5 TM-score, GDT-TS and lDDT on the paper's evaluation set of 60 RNA-containing structures released after the training cutoff, for natural (n = 35) and synthetic (n = 25) targets. 


## Models

| Model | Use | Card |
|---|---|---|
| **Nucleo post-CASP** | the default checkpoint; the tutorials and the quickstart use it | [nucleo_post_casp.MODEL_CARD.md](release_data/checkpoints/nucleo_post_casp.MODEL_CARD.md) |
| **Nucleo CASP fleet** | five checkpoints (PDB-1, PDB-2, Distilled-1, Distilled-2, Distilled-3), run together as an ensemble | [casp_fleet/MODEL_CARD.md](release_data/checkpoints/casp_fleet/MODEL_CARD.md) |
| contact specialist | predictions that follow input contacts | [contact.MODEL_CARD.md](release_data/checkpoints/specialists/contact.MODEL_CARD.md) |
| atom template and contacts specialist | predictions that follow atom templates and contacts | [atom_template_contacts.MODEL_CARD.md](release_data/checkpoints/specialists/atom_template_contacts.MODEL_CARD.md) |

The tutorial's advanced chapters run the CASP fleet and the specialists ([tutorial/README.md](tutorial/README.md)).
How a checkpoint carries its settings and how to load it: [docs/checkpoints.md](docs/checkpoints.md).

## Install

Nucleo runs on Linux with an NVIDIA GPU; [docs/install.md](docs/install.md) has the full guide. From a clone of this
repository:

```bash
mamba env create -f environment.yml    # env nucleo, CUDA 12.8; on Blackwell GPUs use environment-bw.yml (nucleo_bw)
mamba activate nucleo
pip install -e .                       # editable install: the code reads configs and data from the checkout
bash scripts/fetch_weights.sh          # weights and the chemical component dictionary, from the Nucleo model
                                       # repository on Hugging Face, checked against SHA256SUMS
```

## Quickstart

To try Nucleo in a browser without a local GPU, use the [Hugging Face Space](https://huggingface.co/spaces/chaitjo/nucleo) (quick interactive demo) or
the [Google Colab notebook](https://colab.research.google.com/github/RNA-Structure-AI-HHMI/nucleo/blob/main/notebooks/Nucleo.ipynb) ([notebooks/Nucleo.ipynb](notebooks/Nucleo.ipynb), for longer RNAs and
multi-seed runs).

Predict the tutorial monomer (9OBM, pre-miR-20a, 73 nt, with its MSA) with Nucleo post-CASP on one GPU, from the
repository root:

```bash
python runner/predict_rna.py --use_wandb False \
  --input_json_path tutorial/examples/01_monomer_9OBM/input_msa_on_tpl_off.json \
  --dump_dir output/quickstart \
  --load_checkpoint_dir release_data/checkpoints --model_name nucleo_post_casp \
  --seeds 101 --sample_diffusion.N_sample 5 \
  --ranking.top_n 5 --ranking.rank_by plddt
```

Five structures, their confidence JSONs and `top_5_by_plddt/manifest.tsv` land in `output/quickstart/9OBM/`. The log
shows `Checkpoint load: missing=0, unexpected=0`. One seed checks the install; the model card gives the recipe the
paper evaluated (15 seeds of 5 samples, top 5 by pLDDT, OpenMM relaxation). The tutorial covers the input JSON,
MSAs, templates, contacts, ligands, complexes and the outputs: [tutorial/README.md](tutorial/README.md).

## Agentic Folding

<p align="center">
  <img src="docs/assets/agentic_folding.png" alt="Agentic Folding: deep research on the target, MSA and template curation and contact conditioning feed the Nucleo CASP fleet and the atom template and contacts specialist; the pooled structures go to structure selection. Atomic motifs and motif enforcement were used in CASP17 only" width="100%">
</p>

A coding agent runs the workflow from its playbook: it researches the target, builds the inputs, runs the Nucleo CASP
fleet and the specialists, then scores, filters and selects five models. Start with
[agentic/PLAYBOOK.md](agentic/PLAYBOOK.md); the tools and their options are in [agentic/REFERENCE.md](agentic/REFERENCE.md)
and the agent skills in [agentic/skills/](agentic/skills/). The benchmark that runs the workflow unattended on the
evaluation set, and scores it per target, is in [agentic/benchmark/README.md](agentic/benchmark/README.md).

## Where things are

| What | Where |
|---|---|
| Tutorial: five public examples (RNA monomer, RNA-protein, RNA-ligand, RNA homodimer, template conditioning), chapters, LSF launchers | [tutorial/README.md](tutorial/README.md) |
| Web demo and Colab notebook: inference in a browser, with interactive 3D, PAE and 2D reactivity viewers | [Hugging Face Space](https://huggingface.co/spaces/chaitjo/nucleo), [notebooks/Nucleo.ipynb](notebooks/Nucleo.ipynb) |
| Docs: install, inference, input JSON, conditioning, checkpoints, training, data, evaluation, troubleshooting | [docs/](docs/) |
| Fleet specs: one YAML per checkpoint set, for `fleet_predict.py` | [fleet_specs/README.md](fleet_specs/README.md) |
| Evaluation: the harness and the paper's structure and calibration numbers for Nucleo post-CASP and the Nucleo CASP fleet; the inputs of the 32 public targets on Hugging Face | [evals/README.md](evals/README.md), [evals/paper_results/](evals/paper_results/), [nucleo-eval](https://huggingface.co/datasets/RNA-Structure-AI-HHMI/nucleo-eval) |
| Scorer (TM-score, stereochecked lDDT) | [benchmark/scoring/README.md](benchmark/scoring/README.md) |
| Evaluation on your own targets with reference structures | [blind_eval/README.md](blind_eval/README.md) |
| Training data: the training cells, the distillation sets and the chemical-mapping annotations | [docs/data.md](docs/data.md) |
| CASP17 records ('Nucleo frozen', 'Nucleo dynamic', 'Nucleo + expert') | [casp17/README.md](casp17/README.md) |
| Known issues: tool behaviour to know before you train or compare numbers | [docs/known_issues.md](docs/known_issues.md) |
| Notes for coding agents | [AGENTS.md](AGENTS.md) |

## Contributors

Nucleo's code was developed by Chaitanya K. Joshi, Przemyslaw J. Porebski, Youhan Lee, Marwan Zouinkhi, Rishabh Anand, Shihong Max Gao, Carla Rodriguez, Michael Innerberger, Gary Huang, and Rhiju Das. 
Nucleo builds on AlphaFold 3 and Protenix, and we thank their developers.

## Citation

If you use Nucleo, please cite the paper ([bioRxiv](https://www.biorxiv.org/content/10.64898/2026.12.07.771142v1)):

```bibtex
@article{joshi2026nucleo,
  title        = {Improved global accuracy in {RNA} structure prediction with {Nucleo}},
  author       = {Joshi, Chaitanya K. and Porebski, Przemyslaw J. and Lee, Youhan and Zouinkhi, Marwan and
                  Anand, Rishabh and Gao, Shihong Max and Yu, Zhiheng and Wu, Vivian and Viel, Theo and
                  Tsang, Arthur and Toor, Navtej and Spellmon, Nicholas and Saalfeld, Stephan and Rudolfs, Boris and
                  Rodriguez, Carla and Preibisch, Stephan and Munley, Christian and Meissner, Geoffrey and
                  Mancino, Adamo and Kucukbenli, Emine and Kladwang, Wipapat and Innerberger, Michael and
                  Huang, Gary and Hingey, Jason and He, Shujun and Haack, Daniel and Fauber, Ben and Didi, Kieran and
                  Dallago, Christian and Das, Rhiju},
  year         = {2026},
  journal      = {bioRxiv},
  doi          = {10.64898/2026.12.07.771142},
  url          = {https://www.biorxiv.org/content/10.64898/2026.12.07.771142v1}
}
```

## Licence

Nucleo, including its checkpoints and documentation, is licensed under the Apache License 2.0 ([LICENSE](LICENSE)).
Copyright 2026 Stanford University, Howard Hughes Medical Institute and NVIDIA. Each file's header names the holders
of that file; the parts derived from Protenix and the other upstream projects keep their notices. [NOTICE](NOTICE)
lists them all.
