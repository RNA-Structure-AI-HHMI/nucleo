# Datasets

The training and validation cells: what each holds, where its files sit, how the set was built and how the loader
reads it. What is released and when: [data.md](data.md). Training on the cells: [training.md](training.md).

A **cell** is one entry of `data_configs` in `configs/configs_data.py`. `--data.train_sets` names the cells of a run,
and `--data.train_sampler.train_sample_weights` gives one weight per cell, in the same order.

## 1. Where the data lives

Every cell reads its files from `$NUCLEO_DATA_ROOT/<cell>/`. Set the variable before you train or evaluate; unset, the
paths become relative and fail where they are read. The files that ship with the code are the exceptions: the
evaluation set's member lists (`configs/resources/eval_internal_ids.txt`, `eval_external_ids.txt`), the strip list of
ions and crystallization aids (`configs/resources/ligand_strip_codes.tsv`) and the category map of the evaluation
targets (`benchmark/data/target_rna_type.tsv`).

```
$NUCLEO_DATA_ROOT/
  train_pdb/                train_processed/ (bioassembly pkls), train_processed_indices.csv, train_pdb_ids.txt,
                            templates_mmseqs/, msa/ (RNA_MSA/, protein_MSA/ and their indices), cluster_mmseqs.csv,
                            pdb_method.tsv, ion_whitelist.tsv + ion_whitelist.manifest.tsv, ss_dssr/, chemmap_store.h5
  distill_zwd/              manifest.tsv, msa/, chemmap_store.h5
  distill_rfam/             manifest.tsv, chemmap_store.h5
  distill_openknot_r9/      manifest.tsv, chemmap_store.h5 (derived from Eterna's measurements)
  distill_openknotbench/    manifest.tsv, chemmap_store.h5 (the same)
  distill_ribonanza2/       train_manifest.tsv, train_store.h5, msa/, chemmap_store_ribo2_v20261108.h5, structures/
  eval_internal/            test_processed/, test_processed_indices.csv, RNA_MSA/, RNA_MSA_seq_to_pdb_idx.json,
                            templates_mmseqs/ (<TARGET>_<chain>.templates.csv.gz + .hits.tsv), templates_johntbm/,
                            fleet_inputs/<target>/ (input.json, <chain>.MSA.fasta or <chain>.a3m,
                            <chain>.templates.csv, protein_MSA/)
  eval_external/            the same without templates_johntbm/, plus protein_MSA/ and protein_seq_to_dir.json
  ccd_cache/                the chemical component dictionary (components.cif + rdkit pickle), its supplement and
                            clusters-by-entity-40.txt
  groundtruth/              written by the eval runners (the ground truth of each evaluated target)
```

To see where a cell reads its files:

```bash
NUCLEO_DATA_ROOT=/path/to/data python -c "
from configs.configs_data import data_configs as d
for c in ['train_pdb','distill_zwd','distill_rfam','distill_openknot_r9','distill_openknotbench','distill_ribonanza2']:
    b = d[c]['base_info']; print(c, b.get('indices_fpath') or b.get('manifest_tsv_fpath'))
"
```

`scripts/preflight_cells.py` builds the cells of a run through the real loader and stops on a missing path, an empty
pool or a featurizer that disagrees with the cell config; every training launcher runs it first.

## 2. Training cells

The training mixture of Nucleo post-CASP: `train_sets` = `train_pdb, distill_zwd, distill_rfam, distill_openknot_r9,
distill_openknotbench, distill_ribonanza2`, `train_sample_weights` = `70, 8, 9, 8, 5, 20`. The weights sum to 120, so
PDB entries make up 58.3% of draws.

| Cell | What | Items | Weight | Labels |
|---|---|---|---|---|
| `train_pdb` | RNA-containing PDB entries released on or before 30 June 2025 | 5,527 entries | 70 | per-chain chemical-mapping annotations (section 5) |
| `distill_zwd` | ZWD natural families and comparative group I / II intron structures | 13,914 | 8 | measured chemistry where the same molecule was measured |
| `distill_rfam` | Rfam families | 2,129 (1,335 families) | 9 | each RNA's measured DMS / 2A3 / M2-seq / MOHCA |
| `distill_openknot_r9` | OpenKnot Round 9 designs (240 nt) | 7,002 | 8 | measured DMS + 2A3 |
| `distill_openknotbench` | OpenKnotBench Rounds 1-4 designs | 9,458 (57 puzzles) | 5 | measured 2A3 |
| `distill_ribonanza2` | Ribonanza-2 sequences, designed and natural, 20-130 nt | 782,561 (739,319 drawn) | 20 | measured 2A3 + DMS |
| `itt_motif` | inference-time training on one motif ([training.md](training.md), section 10) | 1 | n/a | none |

### 2.1 `train_pdb`

- **Membership.** An entry is a member when every RNA chain passes checks on mapped and observed residues, assembly
  1 has more than one RNA part or a structured chain, and its RNA totals at least 10 nt. No resolution cap and no
  redundancy removal; entries up to 2,048 tokens (`train_max_n_token`).
- **Cleaned copies.** Clashing residues were relaxed locally and deposit defects (backbone gaps, inverted riboses)
  masked from the loss (`is_resolved = False`); 13 misbuilt entries were dropped.
- **Loader settings** (`_rna_pdb_train_cell` in `configs_data.py`):

| Setting | Value |
|---|---|
| Pool | RNA-anchored units only; a DNA-RNA hybrid chain anchors only with >= 50% ribonucleotides; units anchored on phasing aids or AF3-excluded ligands dropped |
| Crops | every crop holds the anchor RNA; contiguous / spatial / spatial-interface 0.2 / 0.4 / 0.4 |
| Draw weights | cluster reweighting at MMseqs 90% (1 / sqrt(cluster size)); one draw weight per entry that fits a crop, larger entries capped at 1.5; NMR x0.33, cryo-EM at 8 A or worse x0.5 |
| Templates | MMseqs templates, local identity >= 0.9 and aligned >= min(25, 0.8 L), an agreement floor against the entry's own structure, identical copies deduplicated, a pool of 10; homologs at identity 0.7-0.9 for chains over 150 nt with no gate-passing template |
| Input strip | ions and crystallization aids in `configs/resources/ligand_strip_codes.tsv` removed; whitelisted ions kept with p 0.5 |
| RNA MSA | rMSA (`msa/RNA_MSA`); the whole MSA dropped on 25% of draws |
| Protein MSA | depth capped at 512 when the crop holds RNA |

9TCA is dropped from every training and test set (`ALWAYS_EXCLUDE_PDB_IDS`, `nucleo/data/pipeline/dataset.py`).
`--data.train_pdb.base_info.exclude_pdb_ids` drops more entries for one run (ids or id files).

## 3. Distillation cells

Predicted structures as labels. Common to all five:

- **Loader.** No templates and no contacts; MSA only for a cell that names `rna_msa_dir`; atoms with pLDDT < 50
  (B-factor) are masked from the loss (`distillation_plddt_threshold`). No confidence losses: the loss skips samples
  flagged `is_distillation`, and the dataset sets their resolution to -1, which fails the 0.1-4.0 A gate. Both flags
  come from the `_distill_name` tuple of `nucleo/data/dataloader_rna.py`. Chemical-mapping labels come from the cell's
  own store.
- **Files.** A manifest TSV (`seq_id`, `design_sequence`, `pdb_off_relaxed`, `seq_cluster_id`, gate columns) whose
  `pdb_off_relaxed` column names one `.pdb.gz` model per item (B-factor = pLDDT), and a chemical-mapping store. The
  stores of `distill_openknot_r9` and `distill_openknotbench` are derived from
  Eterna's measurements ([data.md](data.md), section 3). While a cell's store is absent, `scripts/preflight_cells.py`
  stops on the missing path and the loader cannot build the cell with chemical mapping on.
- **Gates.** Each set passed independent evidence (measured chemistry, or the comparative secondary structure, against
  the predicted pairs) and a confidence floor; a ribose-guarded OpenMM relax and a re-gate on the relaxed model (no
  O3'-P link over 2 A, clashscore <= 10, the set's own evidence gate); then the same cleaning as the PDB cell.

| Cell | Teacher and inputs | Gates | Draw weights |
|---|---|---|---|
| `distill_zwd` | an earlier Nucleo checkpoint with the family alignment as MSA, template-free, 1 seed x 5 samples, on MMseqs 80% cluster representatives | pTM >= 0.6; DSSR pair F1 >= 0.7 against the family consensus or the comparative intron structure; M2-seq pair veto; lowest-gPDE passing sample; sibling agreement >= 0.5; PDB-matched sequences left out | 1 / sqrt(family size); draws carry the family alignment as MSA |
| `distill_rfam` | the same checkpoint with the Rfam 15.1 seed alignment, template-free, 1 seed x 5 | pTM >= 0.7; pair F1 >= 0.7 against the Rfam consensus; measured-chemistry veto; sibling agreement >= 0.5; PDB-matched designs left out | 1 / sqrt(family size); MSA-free |
| `distill_openknot_r9` | the same checkpoint, sequence only, 1 seed x 5 | OpenKnot score of the measured 2A3 on the predicted pairs >= 90, gPDE <= 2, 2A3 SNR > 1 and reads > 100; lowest-gPDE passing sample; sibling agreement >= 0.5; pTM >= 0.5 | 1 / |MMseqs 80% cluster| |
| `distill_openknotbench` | the same checkpoint, sequence only, 1 seed x 5 (OpenKnotBench v4.5.1, SN_filter 1) | as OpenKnot Round 9 (measured 2A3 OpenKnot score >= 90, gPDE <= 2); sibling agreement >= 0.5; pTM >= 0.5 | 1 / |MMseqs 80% cluster| |
| `distill_ribonanza2` | the five members of the Nucleo CASP fleet, MSA on, templates off, one prediction each; the label is the most confident candidate that passes | per label class (designed, tRNA, natural standalone, windows, tiles, fragments): teacher agreement (mean TM of the pick to the other four), confidence (mean within-checkpoint percentile of pLDDT, pTM and -gPDE) and fit of the measured chemistry, with lift over the all-unpaired baseline | built into the packed store (section 3.1) |

### 3.1 `distill_ribonanza2`

- **Store.** A packed HDF5 store (`train_store.h5`, read by `nucleo/data/atlas_packed.py`) holds the structures,
  per-atom pLDDT, the 1D chemistry and each label's draw weight. The weights balance source groups (sqrt(K) under a
  15% family cap), hold tRNA / rRNA at 2% of draws and cap each cluster. 739,319 of the 782,561 labels are drawn: the
  rest are designs whose chemistry does not beat the all-unpaired baseline in both probes (weight 0,
  `designed_chem_lift`) and tRNA-class labels left out of the training list. Cluster reweighting is off.
- **Knob.** `designed_chem_lift` (a designed label's chemistry must beat the all-unpaired baseline on none, either
  or both probes; default both) adjusts the stored weights; the family and tRNA / rRNA caps are re-applied afterwards.
- **Chemistry.** 2A3 and DMS per label, scaled by the library's 90th percentile, kept per probe only where the profile
  supports the label's structure (2A3 for 83.5% of labels, DMS for 76.1%). With the packed store the loader never opens
  the chemmap `.h5`, but it checks the file's name against the store: keep it.

## 4. Validation cells

The two parts of the evaluation set (60 RNA structures from after the training cutoff); the default
`data.test_sets` validates on `eval_external`, and on `eval_internal` too when its data are present under
`$NUCLEO_DATA_ROOT`. Membership, references and scoring: [evaluation.md](evaluation.md).

| Cell | Targets | Members | Data |
|---|---|---|---|
| `eval_internal` | 33 cryo-EM structures | `configs/resources/eval_internal_ids.txt` | five references ship in the repository (entries now in the PDB); their inputs, JohnTBM template CSVs and fleet input folders in `nucleo-eval` ([data.md](data.md)); the other 28 targets' inputs and references are not released |
| `eval_external` | 27 PDB entries released from 1 July 2025 to 1 October 2026; 9G4Q, 9HRD, 9M6C and 9M6D as one-chain variants (`<id>mono`) | `configs/resources/eval_external_ids.txt` | references in the repository; inputs (pkls, MSAs, MMseqs templates and their hit tables) and fleet input folders in `nucleo-eval` |

The fleet input folders (`fleet_inputs/<target>/`) are what the evals' fleet route reads: the inputs of the paper's
fleet run for each target, copied as they were (data.md, section 2). The loader cells do not read them.

Both cells read MMseqs eval templates under the training identity gate with the homolog fallback
(`EVAL_TEMPLATE_GATE` in `configs_data.py`, also the prediction path's `conditioning.template_gate eval`); only
`eval_internal` deduplicates identical template copies. Every strip code of `ligand_strip_codes.tsv` is dropped from
both cells' inputs and ground truth (single-atom ions, crystallization aids, additives); biological ligands stay.

The overlap check (`data.overlap_check`, default `warn`) writes `<run_dir>/overlap_check.tsv` for every training run:
each test target whose PDB id or RNA chain sequence (identical, or contained at >= 20 nt) appears in a training cell
with an indices table. Distillation cells have no indices table and are skipped. `overlap_check error` stops the run
instead; `overlap_check_allow` lists targets a run accepts.

## 5. Feature stores

| Store | Cells | Notes |
|---|---|---|
| Chemical mapping (`chemmap_store.h5`) | every training cell (the two OpenKnot cells' stores are derived from Eterna's measurements) | per item (PDB cell: per chain, keyed `<PDB>\|<pkl chain id>` under `items/core`), read by `nucleo/data/chemmap_store.py`. Channels: 1D 0 DMS, 1 2A3; 2D 2 / 3 M2-seq cov2d DMS / 2A3, 6 MOHCA. The PDB cell's annotations come from the PDB-RFAM-130 / -240 chemical-mapping libraries; a channel is kept only where it supports the chain's 3D structure (circular-shift null, p < 0.05). The distillation stores keep the group names they were built under (`STORE_CELL`, `nucleo/data/dataset_rna.py`) |
| RNA MSA (rMSA) | `train_pdb`, eval cells, `distill_zwd` (family alignments), `distill_ribonanza2` | RNAcentral 25, Rfam 15.0, nt; a sequence without an MSA trains sequence-only |
| Protein MSA | `train_pdb`, `eval_external` | precomputed Protenix MSAs plus ColabFold searches |
| MMseqs templates | `train_pdb`, eval cells | per-chain CSVs from `scripts/templates/mmseqs_templates.py` over a PDB template database; `scripts/templates/template_gt_agreement.py` adds the agreement columns the training floor reads |
| JohnTBM templates | eval cells | per-chain CSVs from an automated sequence-similarity search over the PDB, read on the prediction path ([data.md](data.md)) |
| DSSR pairs (`ss_dssr/`) | `train_pdb` | read only by the `ss` contact regime |
| Ion whitelist | `train_pdb` | `ion_whitelist.tsv` + `ion_whitelist.manifest.tsv` (each pkl's sha256): the dataset refuses to build when a pkl changed |
| CCD (`ccd_cache/`) | all | `components.cif` and its rdkit pickle (`scripts/gen_ccd_cache.py`); a supplement adds codes newer than the main CCD and the custom ligands of `release_data/custom_ccd/custom_ligands.tsv` (`scripts/gen_custom_ccd.py`); `clusters-by-entity-40.txt`, the PDB entity clusters, must sit beside them, else the loader takes `release_data/ccd_cache/` for all three ([install.md](install.md), section 4) |

## 6. Adding a training cell

1. Put the files under `$NUCLEO_DATA_ROOT/<cell>/` and add the cell to `data_configs` in `configs_data.py`, copying the
   closest existing cell: `train_pdb` for PDB entries, `distill_openknot_r9` for a designed set with measured chemistry,
   `distill_rfam` for natural families.
2. A distillation cell sets `manifest_tsv_fpath`, `chemmap_store`, `rna_msa_dir` (empty = MSA-free), `max_n_token`,
   `distillation_plddt_threshold`, `is_distillation: True` and the cluster reweighting (`column_name`,
   `sqrt_cluster_size`). Add its name to the `_distill_name` tuple in `nucleo/data/dataloader_rna.py`: the loader takes
   the distillation flag from the tuple, not from `base_info.is_distillation`, so a cell missing there trains its
   confidence heads on predictions.
3. Name it in `--data.train_sets` with a weight, run `scripts/preflight_cells.py` with the run's option string, then
   `tutorial/launchers/smoke_test.sh` ([training.md](training.md), section 3). Read the `Dataset weights` log line: a
   weight list can have the right length and still go to the wrong cells.

## Rules and pitfalls

- **Never train confidence on predicted structures.**
- **Featurize a few real items of a new store and confirm the feature is there** (templates, MSA depth, chemistry). A
  file-name mismatch loads as empty without an error.
- **A CLI list value replaces the default list.** `--data.<cell>.base_info.exclude_pdb_ids` and `--data.test_sets`
  do not add to the defaults.
- **File handling.** Read TSVs with `keep_default_na=False` (chain id `NA` reads as NaN); write them with
  `lineterminator="\n"`; give DSSR uncompressed files, one process per temporary directory.
