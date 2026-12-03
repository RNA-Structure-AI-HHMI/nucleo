# Data

What data Nucleo uses, what this repository holds, what training read and what is not released. The
cells that read these files and how each set was built: [datasets.md](datasets.md).

## 1. In this repository

| File | What |
|---|---|
| `configs/resources/eval_internal_ids.txt`, `eval_external_ids.txt` | the 33 + 27 targets of the evaluation set |
| `configs/resources/ligand_strip_codes.tsv` | ions, crystallization aids and additives removed from training inputs and from the evaluation inputs and ground truth (921 codes: code, class, action, name, source, reason) |
| `configs/resources/ion_whitelist_core_r{3,4,5}.tsv` + manifests | whitelisted ion instances of earlier PDB-entry revisions, read by the tests |
| `benchmark/data/target_rna_type.tsv` | the origin category (natural, selected, designed) of each evaluation target |
| evaluation references | the 27 external targets and five internal targets now in the PDB ([evaluation.md](evaluation.md)) |
| `release_data/custom_ccd/custom_ligands.tsv` | the custom ligands of the CCD supplement (SMILES) |

## 2. Training and evaluation data

The table lists the data Nucleo trained and was evaluated on, and where each item sits under `$NUCLEO_DATA_ROOT`
([datasets.md](datasets.md), section 1). Sizes are decimal and approximate. The training data are not released yet.
The evaluation inputs and fleet input folders of the 32 public targets (the `eval_external/` and `eval_internal/`
rows) are in the `nucleo-eval` dataset repository on Hugging Face: `bash scripts/fetch_eval_data.sh --dest
$NUCLEO_DATA_ROOT` downloads and checks them.

| Data | Directory | Version | Items | Size |
|---|---|---|---|---|
| RNA-containing PDB entries released on or before 30 June 2025: bioassembly pkls and indices | `train_pdb/` | cleaned copies of the r5 build | 5,527 entries | 4.7 GB |
| their RNA and protein MSAs | `train_pdb/msa/` | r3 | 17,256 files | 25.7 GB |
| their MMseqs templates, with the agreement columns | `train_pdb/templates_mmseqs/` | r4 with agreement columns, rebuilt on the cleaned pkls | 25,174 files | 2.4 GB |
| their DSSR pairs, chemical-mapping annotations, clusters, methods, ion whitelist | `train_pdb/` | rebuilt on the cleaned pkls | | 0.5 GB |
| ZWD natural families | `distill_zwd/` | cleaned, teacher an earlier Nucleo checkpoint | 13,914 | 1.1 GB |
| Rfam families | `distill_rfam/` | cleaned | 2,129 | 0.15 GB |
| OpenKnot Round 9 designs | `distill_openknot_r9/` | cleaned, agreement and pTM gates | 7,002 | 0.76 GB |
| OpenKnotBench Rounds 1-4 designs | `distill_openknotbench/` | cleaned, agreement and pTM gates | 9,458 | 0.44 GB |
| Ribonanza-2 sequences: packed store, manifest, MSAs, structures, chemistry | `distill_ribonanza2/` | the set the trunk of Nucleo post-CASP trained on | 782,561 | 70 GB |
| evaluation inputs of the external targets: pkls, RNA and protein MSAs, MMseqs templates and their hit tables | `eval_external/` | | 27 | 0.05 GB |
| evaluation inputs of the five public internal targets: pkls, RNA MSAs, MMseqs templates and their hit tables, JohnTBM template CSVs in the loader format | `eval_internal/` | | 5 | 0.001 GB |
| fleet input folders: per target `input.json`, its per-chain RNA MSAs and JohnTBM template CSVs, and its protein MSAs | `eval_external/fleet_inputs/`, `eval_internal/fleet_inputs/` | the inputs of the paper's fleet run | 27 + 5 | 0.05 GB |
| chemical component dictionary, its supplement and the PDB entity clusters (`clusters-by-entity-40.txt`) | `ccd_cache/` | the CCD Protenix uses, plus wwPDB codes released after it and the custom ligands | | |

- Each distillation set consists of its manifest and its models (`.pdb.gz`, B-factor = pLDDT), the files made by the
  teacher model, and its chemical-mapping store.
- **The MMseqs2 template database** is not released. Build it once, before the first template search on a
  new target, with `scripts/templates/build_template_db.py` ([inference.md](inference.md), section 4): it downloads the
  RNA chains, release dates and structure files from wwPDB and RCSB.
- **JohnTBM templates** come from an automated sequence-similarity search over the PDB; the search code is not part of
  this repository. `nucleo-eval` holds only the template CSVs, for the 32 evaluation targets above; no training set
  reads them.
- **Fleet input folders** hold what `fleet_predict.py` reads for one target ([evaluation.md](evaluation.md), "Run a
  card"): `input.json` (the sequences and ligands), `<chain>.MSA.fasta` or `<chain>.a3m` (the RNA MSA) and
  `<chain>.templates.csv` (the JohnTBM slots) per RNA chain, and for a protein chain its MSA under `protein_MSA/`,
  named in `input.json` by a path relative to the folder (`fleet_predict.py` reads it from there). They are copies of the inputs the paper's
  fleet run read; no builder ships. For a new target, build the same layout
  ([tutorial/06_casp_fleet_and_specialists.md](../tutorial/06_casp_fleet_and_specialists.md)).
- **MMseqs hit tables** (`templates_mmseqs/<TARGET>_<chain>.hits.tsv`, one beside each template CSV) list every hit
  the search extracted for that chain: template id (`<PDB>_<chain>`), the entry's release date, identity, coverage,
  gate result and the CSV slot it filled (0 when none; `scripts/templates/mmseqs_templates.py` documents the
  columns). The loaders do not read them. Agentic Folding reads them to date and curate template slots, as the paper's
  agentic runs did (`agentic/benchmark/README.md`, reproduction mode). Every template id in them is a released PDB
  entry with the release date listed; a header-only table means the search found no hit.

## 3. Eterna data

The OpenKnot Round 9 and OpenKnotBench designs and their reactivity measurements are Eterna data. The table above
lists the files of the two distillation sets built on them (`distill_openknot_r9`, `distill_openknotbench`):
the predicted structures, their manifests and the per-item chemical-mapping stores the two cells read, derived from
Eterna's measurements of those designs. It does not hold the raw designs and measurements.

## 4. Not released

- The inputs, template CSVs and references of the other 28 targets of `eval_internal`.
- Earlier versions of the training sets, and the data the older checkpoints (the Nucleo CASP fleet, the specialists)
  trained on.
- The data-cleaning tool that built the cleaned copies.
