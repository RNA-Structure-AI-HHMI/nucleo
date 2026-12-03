# Training

How to train Nucleo from the Protenix weights, fine-tune a Nucleo checkpoint, train a confidence head and run
inference-time training (ITT). The launchers in `tutorial/launchers/` are LSF job scripts (`#BSUB` headers, `bsub`,
`blaunch` for several nodes); on another scheduler, keep their option strings and replace the job wrapper. The
training recipe in this file is the repository default (`configs/configs_base.py`, `configs/configs_data.py`) and the
recipe of Nucleo post-CASP ([checkpoints.md](checkpoints.md)).

## 1. Before you start

1. Install the `nucleo` environment, and `nucleo_bw` for Blackwell GPUs ([install.md](install.md)).
2. Put the training data under one directory and point `NUCLEO_DATA_ROOT` at it; every cell reads
   `$NUCLEO_DATA_ROOT/<cell>/` ([datasets.md](datasets.md), section 1; what is released: [data.md](data.md)).
3. Put the Protenix v1.0.0 base weights, from upstream Protenix, at
   `release_data/checkpoints/protenix_base_20250630_v1.0.0.pt` (the training init), and fetch the Nucleo weights for
   fine-tunes, ITT and evaluation ([install.md](install.md), section 3).
4. Set up the shell you submit from (jobs inherit its environment):
   ```bash
   cd <your Nucleo checkout>
   export NUCLEO_DATA_ROOT=/path/to/nucleo_data
   export PYTHONPATH=$PWD
   mkdir -p output          # the launchers' #BSUB -o / -e lines write here
   ```
   `tutorial/launchers/nucleo_env.sh` activates `nucleo` or `nucleo_bw` from the GPU on the job's host. On a cluster
   that provides CUDA and GCC as environment modules, set `NUCLEO_ENV_SETUP` (CUDA 12.8, GCC 12) and
   `NUCLEO_BW_ENV_SETUP` (CUDA 13.0, GCC 12) to the command that loads them; the script runs it before activating.
5. Edit each launcher's `#BSUB -P <your_project>` and `#BSUB -q` lines for your cluster.
6. Weights & Biases: the training launchers log with `--use_wandb true` to project `Nucleo_<experiment>` under
   `--wandb_entity` (default empty: wandb's default entity for your login). `USE_WANDB=false` turns it off.
7. The in-training `tmscore_casp` scores against the evaluation set's references: `benchmark/data/gt/external/` and
   `benchmark/data/gt_public/` for `eval_external`, `$NUCLEO_GT_ROOT/internal/` (unset: `benchmark/data/gt/internal/`)
   for `eval_internal` ([evaluation.md](evaluation.md)). Where a reference is missing, the set logs `tmscore_casp:
   benchmark reference dir ... is missing` and falls back to the ground truth the eval writes.

## 2. Pick a launcher

Each launcher is a template: copy it, edit its `CONFIG` block, keep the rest. Required values are `${VAR:?}`
placeholders, so an unedited copy stops with a message.

| You want to | Launcher | Resources | Wall time |
|---|---|---|---|
| Check a launcher's wiring before a long run | `smoke_test.sh` | 1 GPU | about 2.5 h on an A100 |
| Train from the Protenix weights | `train_from_protenix.sh` | 1 node x 8 H200 / H100 | up to 168 h |
| Continue a Nucleo checkpoint (new data, new module) | `finetune_from_nucleo.sh` | 1 node x 8 GPUs | up to 168 h |
| Train the confidence heads on a frozen trunk (section 9) | `confidence_stage.sh` | 1 node x 8 GPUs | up to 72 h |
| Run a training launcher on several nodes | `multinode_torchrun.sh` | N nodes x 8 GPUs | up to 168 h |
| Inference-time training on one motif (section 10) | `itt_train.sh` | 1 GPU | under 1 h |
| Score a checkpoint of your own run, one seed per job | `eval_checkpoint.sh` | 1 GPU | under 6 h |

The smoke test runs three eval rounds (steps 0, 149, 299), each scoring raw and EMA weights on the validation sets
plus the fixed validation loss. With `train_from_protenix.sh`, `EVAL_EMA_ONLY=true` evaluates EMA weights only and
roughly halves the eval time. For released checkpoints and the paper's numbers use the evals harness
([evaluation.md](evaluation.md)).

## 3. Launch a training run

1. Copy the launcher into a job folder of your own. `lsf/` is a folder you create; git ignores it and `output/`:
   ```bash
   mkdir -p lsf/myrun && cp tutorial/launchers/train_from_protenix.sh lsf/myrun/
   ```
2. Edit its `#BSUB` lines, `CONFIG` and `DATA` blocks. Change only what the run tests.
3. Print the exact option string it will run:
   ```bash
   PRINT_OPTIONS=1 EXP=20261201_myrun RUN_NAME=v1 bash lsf/myrun/train_from_protenix.sh
   ```
4. Smoke-test it on 1 GPU:
   ```bash
   mkdir -p output/smoke
   LAUNCHER=lsf/myrun/train_from_protenix.sh EXP=20261201_myrun RUN_NAME=v1 \
     bsub -P <your_project> -W 4:00 -q <a GPU queue> < tutorial/launchers/smoke_test.sh
   ```
   The `-P` and `-q` on the command line replace the launcher's `#BSUB` lines, which hold a placeholder project and
   an example queue.
   It passes when, in `output/smoke/`: the training loss is finite at every logged step; every test set prints
   `Step N, eval <set>` at each eval step; `fixed_val_loss.tsv` has rows for those sets; `overlap_check.tsv` lists only
   overlaps you expected. It checks wiring (crop 256, RNAs up to 384 tokens), not memory or numbers.
5. Launch:
   ```bash
   EXP=20261201_myrun RUN_NAME=v1 bsub < lsf/myrun/train_from_protenix.sh
   ```
6. Read the first log lines:
   - `WARNING: checkpoint ... carries no config`: expected for the Protenix base and for checkpoints of your own runs;
     the launcher's architecture flags pin the model. A release file prints `Checkpoint config: ...` instead.
   - `Skipped N ckpt keys matching ['template_embedder.']`: the fresh template embedder, chemical-mapping input
     included (from the Protenix base).
   - `Checkpoint load: missing=..., unexpected=...`, then `Checkpoint load: [...] start from fresh initialisation` for
     exactly the conditioning modules you expect fresh (`contact_map_module` from the Protenix base). Other fresh
     weights, such as the chemical-mapping head, show only in the `missing=` count.
   - `Dataset weights (after user→built name lookup)`: one share per cell, as intended.

Every training launcher first runs `scripts/preflight_cells.py` on its own option string: it builds the cells exactly
as training will and stops the job (exit 1) on a missing path, an empty pool or a featurizer that disagrees with the
cell config.

## 4. The training recipe

The network stage of Nucleo post-CASP; a confidence stage on the chosen step follows (section 9).

| Setting | Value | Flag |
|---|---|---|
| Init | Protenix v1.0.0 base (`protenix_base_20250630_v1.0.0.pt`, wwPDB cutoff 2025-06-30), weights only: fresh Adam, step 0 | `--load_params_only true` |
| Architecture | ContactMapModule on, `empty_returns_zero true` | `--model.contact_map_module.enable true` ... |
| Fresh modules | the whole template embedder, which also holds the chemical-mapping input (every `template_embedder.` key is dropped from the load); ContactMapModule; chemical-mapping head | `--skip_load_keywords template_embedder. --load_strict false` |
| Model name | `protenix_base_default_v1.0.0` (selects the architecture, not the weights; evals of a run repeat its `--model.*` flags) | `--model_name` |
| Batch | 32 structures per optimizer step: 8 GPUs x `iters_to_accumulate 4` (2 nodes: x 2) | `ACCUM=4` / `ACCUM=2` |
| Noise samples | 32 diffusion samples per structure (not the batch) | `--diffusion_batch_size 32` |
| LR | 1.8e-3; linear warmup from 0 over 1,000 steps; then x0.95 every 10,000 steps (AF3 schedule) | `--lr 0.0018 --warmup_steps 1000 --decay_every_n_steps 10000` |
| Optimizer | Adam (0.9, 0.95), weight decay 1e-8, gradient clip 10 on the averaged gradient | `configs_base.py` |
| EMA | 0.999 per optimizer step, a window of about 32,000 structures | `--ema_decay 0.999` |
| Crop | 512 tokens | `--train_crop_size 512` |
| Eval / checkpoint | every 500 steps (16,000 structures), raw and EMA weights | `--eval_interval 500 --checkpoint_interval 500 --eval_ema_only false` |
| Validation | `eval_external`, plus `eval_internal` where its data are present; targets up to 1,024 tokens | `data.test_sets` default, `--test_max_n_token 1024` |
| Train / test overlap | logged per run to `overlap_check.tsv` | `data.overlap_check warn` |
| Precision | bf16 | `--dtype bf16` |
| Length | up to 30,000 steps; Nucleo post-CASP is the step 14,499 checkpoint | `--max_steps 30000` |

**Training data.** Six cells, weights 1:1 with `--data.train_sets` in the same order, summing to 120: PDB entries are
58.3% of draws ([datasets.md](datasets.md), section 2).

| Cell | Weight | What |
|---|---|---|
| `train_pdb` | 70 | RNA-containing PDB entries released on or before 30 June 2025 (5,527) |
| `distill_zwd` | 8 | ZWD natural families (13,914) |
| `distill_rfam` | 9 | Rfam families (2,129) |
| `distill_openknot_r9` | 8 | OpenKnot Round 9 designs (7,002) |
| `distill_openknotbench` | 5 | OpenKnotBench Rounds 1-4 designs (9,458) |
| `distill_ribonanza2` | 20 | Ribonanza-2 sequences (782,561) |

**Inputs during training** (all stated in the launcher, since the defaults may change):

| Input | Setting |
|---|---|
| RNA MSA | rMSA; the whole MSA dropped on 25% of draws |
| Protein MSA | on; depth capped at 512 when the crop holds RNA |
| 3D templates | MMseqs templates gated at local identity >= 0.9, an agreement floor against the entry's own structure, 4 slots; all templates dropped on 50% of draws, 15% residue dropout; ground truth shown as a noised template on 5% of draws |
| Contacts | ground-truth contacts on 10% of draws, in four regimes: dense 0.25, sparse 0.35, region 0.2, DSSR secondary structure 0.2 |
| Chemical mapping | 1D channels 0, 1 (DMS, 2A3); 2D channels 2, 3, 6 (M2-seq cov2d DMS / 2A3, MOHCA); input dropout 0.5 (`CHEM=1`) |
| Atom templates | off |

**Losses.** Effective weight = the `--loss.weight.*` products in `nucleo/model/loss_rna.py`:

| Term | Weight | Notes |
|---|---|---|
| Diffusion MSE | 4 x 1/3 | `alpha_diffusion 4` x `loss.diffusion.mse.weight_mse 1/3`; per-atom weight `1 + 5 is_rna + 5 is_dna + 10 is_ligand` |
| Bond | 4 | `alpha_diffusion` x `alpha_bond 1` |
| Smooth lDDT | 0 | `smooth_lddt 0` |
| Distogram | 0.03 | `alpha_distogram` |
| pLDDT, PDE, resolved | 1e-4 each | `alpha_confidence` |
| PAE | 1e-4 | `alpha_confidence` x `alpha_pae 1`: the PAE head trains jointly; the confidence stage follows (section 9) |
| Chemical mapping 1D / 2D | 0.5 / 0.1 | the warmup covers the fresh head |

Confidence losses apply only to PDB structures at 0.1-4.0 A resolution (`loss.resolution`). Distillation samples get
none: the loss skips every sample flagged `is_distillation`, and the dataset sets their resolution to -1, which fails
the resolution gate. Both are set for the cells named in the `_distill_name` tuple of `nucleo/data/dataloader_rna.py`.

**Disk.** Each checkpoint step writes `<step>.pt` and `<step>_ema_0.999.pt`, about 4.8 GB each.

## 5. Fine-tune a Nucleo checkpoint

`finetune_from_nucleo.sh` takes the recipe's data, conditioning, loss and schedule flags and starts from a parent.

| Parent | `MODE` | Loads | Use when |
|---|---|---|---|
| `PARENT_CKPT=<file>` (a release file, e.g. `release_data/checkpoints/nucleo_post_casp.pt`) | `warm` | weights only (the file on both load paths): fresh Adam, step 0, warmup 1,000 | new data or a new module on a released network |
| `PARENT_CKPT_DIR=<run>/checkpoints PARENT_STEP=<n>` | `resume` (default) | weights, EMA, step, LR schedule and Adam moments; new modules start fresh with their own Adam state (`--load_optimizer_by_name true`) | adding data or a module to your own run that is still improving; `max_steps` counts from the parent's step |
| the same | `warm` | weights only | the recipe changes a lot (new LR, new loss) |

1. A run's parent needs `<step>.pt` and `<step>_ema_0.999.pt` (the job stops if either is missing). Release files
   carry no optimizer state, so they start warm.
2. Set `PARENT_ARCH_OPTS` to the parent's architecture flags; the default is Nucleo post-CASP's. A training checkpoint
   carries no config, so for a parent from a training run these flags are the only record of its architecture. The
   load guard refuses a conditioning module the parent has weights for but the run does not build, but not a wrong
   `empty_returns_zero`. For a release file (embedded config) an architecture flag that contradicts it is refused.
3. `PRINT_OPTIONS=1 ... bash <copy>`, `smoke_test.sh` with `LAUNCHER=<copy>`, then `bsub < <copy>`, as in section 3.
4. The fine-tuned step then needs a confidence stage (section 9): this recipe trains the confidence heads at
   `alpha_confidence 1e-4`.

- In `resume` mode the loaded scheduler overrides `--lr`, `--warmup_steps` and `--decay_every_n_steps`; pass the
  parent's values anyway so the saved `config.yaml` tells the truth.
- To add a module whose untrained input projection would perturb step 0, zero that projection in a derived copy of
  the parent first: `torch.load` the parent's files, set the projection's weight in each file's `model` state dict to
  zero, and `torch.save` them under a new name. `--load_strict false` lets the load skip the new module's weights.
- From the init checkpoint's own config (embedded or sidecar), `train_rna.py` applies only the architecture keys; a
  `--ckpt_config` you pass applies in full, to every flag the command line does not set. Every other training flag is
  yours, and the defaults are the recipe of section 4 ([checkpoints.md](checkpoints.md) for the CASP fleet and the
  specialists, whose configs differ).

## 6. Multi-node training

`multinode_torchrun.sh` runs any launcher's options (via `PRINT_OPTIONS=1`) on N whole nodes, one `torchrun` per node
through `blaunch`, with each rank bound to its GPU's NUMA node. Keep 32 structures per step: set `ACCUM=2` for 2 nodes.

```bash
LAUNCHER=<copy> EXP=... RUN_NAME=... ACCUM=2 bsub -q <a parallel GPU queue> -n $((96 * 2)) < tutorial/launchers/multinode_torchrun.sh
```

- The header comments of `multinode_torchrun.sh` give the `bsub` lines it was run with (parallel queues and
  application profiles); queue and profile names are site-specific.
- On B300 pass `--diffusion_chunk_size None`.
- Every node sources `nucleo_env.sh`, with the same `NUCLEO_ENV_SETUP` / `NUCLEO_BW_ENV_SETUP` as the submitting
  host; all nodes must be of one GPU type.
- Logs: one per node, `output/<EXP>/<RUN_NAME>/multinode_logs/train_<host>.log`; rank 0's has the step lines.

## 7. Resume after a crash

```bash
RESUME_CKPT=output/<EXP>/<RUN_NAME>/<RUN_NAME>_<stamp>/checkpoints/<step>.pt ACCUM=4 \
  EXP=<EXP> RUN_NAME=<RUN_NAME>_r1 bsub < lsf/<YYYYMMDD>_<name>/train_from_protenix.sh
```

- It restores the weights, the matching `<step>_ema_0.999.pt`, Adam, scheduler and step; the template weights load
  too. Not the data sampler: it restarts at epoch 0 with the run's seed, so a resumed run replays the data order from
  the start ([known_issues.md](known_issues.md)).
- The step-0 eval is skipped; `EVAL_FIRST=true` re-evaluates the resumed weights as a resume check (it should
  reproduce the original eval at that step).
- You may change the node count if the batch stays 32 (2 nodes `ACCUM=2` -> 1 node `ACCUM=4`).
- A resume writes a new timestamped run directory and a new wandb run.

## 8. Choose a checkpoint

1. Shortlist by in-training `tmscore_casp`, the benchmark's own TM (wandb
   `<test set>/ema0.999_tmscore_casp/rna/best.avg`; raw weights without the `ema0.999_` prefix).
2. Confirm with the evals suite ([evaluation.md](evaluation.md)). Quote lDDT only from `benchmark/scoring`. The
   in-training eval and the eval runner use different triangle-attention kernels (rules below), so compare in-training
   numbers with in-training numbers.

- The trainer also logs a fixed validation loss at every evaluation, `<test set>/ema0.999_fixed_val/distogram_loss`
  (also in `<run_dir>/fixed_val_loss.tsv`); selection does not use it.
- To read a trained chemical-mapping head's output: `runner/predict_rna.py --dump_chemmap true` with
  `--data.chemical_mapping.enable_1D true`. It refuses a file with no head, but cannot tell an untrained head from a
  trained one: check the head's weight magnitude (rules below).

## 9. Confidence stage

The second stage freezes the trunk and trains the confidence heads at weight 1. Nucleo post-CASP is the raw head at
step 2,999 of this stage on the network's step 14,499 EMA file. `confidence_stage.sh` runs it:

```bash
PARENT=<run>/checkpoints/<step>_ema_0.999.pt EXP=20261201_confidence RUN_NAME=jointhead_b8 \
  bsub < lsf/confidence/confidence_stage.sh
```

| Setting | Value |
|---|---|
| Trained | confidence heads only, trunk frozen (`--train_confidence_only true`; about 12.9M trainable parameters) |
| Trunk | the parent's EMA file for both `--load_checkpoint_path` and `--load_ema_checkpoint_path` (the head must train on the trunk it ships with) |
| Head start | the jointly trained head of the parent, `--load_strict true` |
| Optimizer | fresh Adam, weights only (`--load_params_only true`); `--lr 0.0018 --warmup_steps 1000 --decay_every_n_steps 25000` |
| Batch | 8 crops per step: 8 GPUs x `--iters_to_accumulate 1` |
| Losses | `--loss.weight.alpha_confidence 1.0 --loss.weight.alpha_pae 1.0`; diffusion, distogram, bond, smooth lDDT and chemical mapping all 0 |
| Trunk dropout | pairformer in train mode on 50% of draws (`--confidence_trunk_dropout_prob 0.5`) |
| Data | `train_pdb` only, no distillation; only entries inside the confidence gate: `--data.train_pdb.base_info.resolution_filter.min 0.1 --data.train_pdb.base_info.resolution_filter.max 4.0` |
| Templates | the agreement floor opened, as at inference (`template_gt_floor.lddt30_min 0.0`, `tm_min 0.0`); no ground-truth 3D template (`--data.template.leak_gt_probability 0.0`); contacts at 10% |
| Crop | 768 |
| Evals | every 1,000 steps, raw and EMA, 15 samples per target, fixed per-target seeds (`--eval_fixed_seed true --sample_diffusion.N_sample 15 --eval_ema_only false`) |
| Length | up to 8,000 steps |

- **Select** by calibration given target length (partial Spearman of pLDDT-lDDT, pTM-TM and gPDE-RMSD, exact metrics
  through `benchmark/scoring`). The last step is not the best: evaluate every 1,000 steps, raw and EMA heads alike, and
  pick among both.

## 10. Inference-time training (ITT)

ITT fits one checkpoint to one atomic motif: it briefly overfits the checkpoint on one example whose diffusion loss
covers only the motif. It needs a reference structure for the motif.

1. **Build the supervision** with `scripts/conditioning/build_itt_motif.py`:
   ```bash
   python scripts/conditioning/build_itt_motif.py --input-json <target.json> --reference <ref.cif> \
     --motif A:20-30,A:45-48 --out <motif_dir> [--atom-template] [--ref-map A:20-30=B:120] [--ligand <CCD>]
   ```
   - It maps the reference onto the target by per-chain sequence alignment (`--ref-map` pins a segment, `--chain-map`
     a chain) and stops if any motif residue's base differs between target and reference.
   - It writes `seq.csv` (the full target sequence, chains joined by `:`) and `coords_motif.csv` (heavy atoms of the
     motif residues only; every other residue gets no coordinates and no loss). `--atom-template` also writes
     `motif_atom_template.cif` and `conditioning.json` (`atom_template_cif` + `atom_template_mappings`).
   - Input: RNA chains first (A, B, ...), at most one ligand after them, no protein.
   - If you write the CSV by hand: `ID` must be exactly `<target_id>_<n>`, where `n` is the 1-based position in that
     chain's sequence. The loader takes the residue number from `ID` (split at the last `_`) and ignores `resid`. For
     several chains, the `chain` column holds `A`, `B`, ... in the order of the `:`-separated chains.
2. **Pick the base checkpoint.**

   | `BASE_CKPT` | `ATOM_TPL` | Input at prediction |
   |---|---|---|
   | `release_data/checkpoints/specialists/atom_template_contacts.pt` (the atom template and contacts specialist) | 1 (needs `--atom-template` in step 1) | sequence + the motif as an atom template |
   | a CASP fleet member, `release_data/checkpoints/casp_fleet/<member>.pt` | 0 | sequence only |

   `train_rna.py` takes the base's architecture keys from its config (embedded, or the sidecar
   `<stem>.nucleo_config.yaml` beside the `.pt`). Check for `Checkpoint config: ... (architecture keys only)` in the
   log; without a config the run builds the default architecture and the failure is silent.
3. **Train** (`tutorial/launchers/itt_train.sh`, one GPU):
   ```bash
   mkdir -p output/itt
   BASE_CKPT=release_data/checkpoints/specialists/atom_template_contacts.pt ATOM_TPL=1 \
     MOTIF_DIR=<motif_dir> OUT_DIR=output/<YYYYMMDD>_itt/<target>/ RUN_NAME=itt_<target> \
     bsub -P <your_project> -q <gpu_queue> < tutorial/launchers/itt_train.sh
   ```
   - The launcher fixes the recipe: 20 steps at a constant lr 3e-4, one structure per step, 48 diffusion samples, no
     EMA, diffusion MSE only (`alpha_diffusion 4`, every other loss 0), MSA, templates and chemical mapping off, no
     test sets. Every value is needed, because the repository defaults are the full training recipe.
   - Checkpoints land at steps 4, 9, 14 and 19 (`$OUT_DIR/<RUN_NAME>_<stamp>/checkpoints/<step>.pt`; the job's last
     lines list them).
   - Check `train/has_gt_coords_rate` > 0 and a non-zero loss in the first log lines. A run that supervises nothing
     still finishes and writes checkpoints. With `ATOM_TPL=1`, also check for `[Nucleo ITT conditioning] ...
     atom_template atoms=N`.
   - With `ATOM_TPL=1` the launcher feeds `conditioning.json` through
     `--data.itt_motif.base_info.conditioning_json_fpath` and trains with
     `--data.template.atom_template_inject_mode both --max_atom_templates 3`. The `itt_motif` cell has no template
     featurizer, so the `--data.template.leak_atom_template_*` flags do nothing there.
   - `conditioning.json` holds one `conditioning` block as in a prediction input
     ([input_json.md](input_json.md), section 6), or one block per sample name. ITT applies `contact_pairs`,
     `template_cif` with `template_chain_mapping`, `template_residue_offset`, `template_residue_map`,
     `template_unified_slot` and `template_slot_groups`, `custom_distogram_npz`, and `atom_template_cif` with
     `atom_template_mappings`. Any other key stops the run with a message that names it, as does an input that
     reaches no token of the query.
4. **Predict** from steps 9, 14 and 19 with `runner/predict_rna.py`, a few seeds each. The new files carry no config:
   copy the base's sidecar next to each as `<step>.nucleo_config.yaml`, then
   ```bash
   CK=output/<YYYYMMDD>_itt/<target>/itt_<target>_<stamp>/checkpoints
   cp release_data/checkpoints/specialists/atom_template_contacts.nucleo_config.yaml $CK/19.nucleo_config.yaml
   python runner/predict_rna.py --input_json_path <target.json> --dump_dir output/<YYYYMMDD>_itt/<target>/pred_19 \
     --load_checkpoint_dir $CK --model_name 19 --seeds 101,202 --use_wandb False \
     --data.template.atom_template_inject_mode both --max_atom_templates 3
   ```
   `--load_checkpoint_dir` and `--model_name` together name the file (`<dir>/<model_name>.pt`). With `ATOM_TPL=1`,
   add the `atom_template_cif` + `atom_template_mappings` of `conditioning.json` to the input JSON and keep
   `inject_mode both`, as in training ([checkpoints.md](checkpoints.md)). With a fleet member as the base, drop the
   two template flags and copy that member's sidecar instead.
5. **Score and select.** All-atom motif RMSD to the reference and the geometry-specific check, no backbone breaks, and
   the global fold: the conserved tertiary contacts and TM-score to the unedited prediction. Then relax the picks
   ([postprocessing.md](postprocessing.md)).

## 11. Training data

The cells, their files under `$NUCLEO_DATA_ROOT` and how each set was built: [datasets.md](datasets.md). What is
released and where: [data.md](data.md). Every cell reads cleaned copies (local clash relax of the PDB entries,
guarded re-relax of the distillation models, defect masks). To train on a new set, add a cell
([datasets.md](datasets.md), section 6) and run the preflight before the smoke test.

## 12. Experiment conventions

- **Names.** `EXP=<YYYYMMDD>_<name>`; `RUN_NAME` encodes the config (e.g. `ptx_c512_b32`); wandb project
  `Nucleo_<name>` (the launchers derive it from `EXP`).
- **Layout.** Your job scripts: `lsf/<EXP>/` (git-ignored, yours to create). Outputs:
  `output/<EXP>/<RUN_NAME>/<RUN_NAME>_<YYYYMMDD_HHMMSS>/` with `checkpoints/`, `predictions/`, `config.yaml`,
  `overlap_check.tsv`, `fixed_val_loss.tsv`. LSF logs (`.out` / `.err`): `output/lsf_train_<jobid>`
  (`train_from_protenix.sh`), `output/lsf_finetune_<jobid>` (`finetune_from_nucleo.sh`), `output/lsf_confidence_<jobid>`
  (`confidence_stage.sh`), `output/lsf_multinode_<jobid>` (`multinode_torchrun.sh`), `output/smoke/smoke_<jobid>`
  (`smoke_test.sh`), `output/itt/itt_<jobid>` (`itt_train.sh`), `output/lsf_eval_<jobid>` (`eval_checkpoint.sh`).
- **Provenance.** Every training launcher (`train_from_protenix.sh`, `finetune_from_nucleo.sh`, `confidence_stage.sh`,
  `multinode_torchrun.sh`) writes `output/<EXP>/results/<RUN_NAME>_<jobid>.gitstate.txt` at launch: HEAD sha, branch,
  time, the full option string, `git status` and the uncommitted diff. `eval_checkpoint.sh` writes its own, named
  after its run; `smoke_test.sh` and `itt_train.sh` write none. Keep that block in any script you write.
- **Ablations.** One change per arm; turn off every conditioning input the arm does not test (MSA, all four template
  channels, chemical mapping), because the defaults turn them on. Short runs: set `--checkpoint_interval` above
  `--max_steps`. RNA-only arms: `--data.global_allowed_mol_types rna`, which strips non-RNA chains from every train
  and test set alike.
- **Summaries.** `train_rna.py` prints each eval as `Step N, eval <set>: {...}` with numpy scalars as `np.float64(...)`;
  a scraper must match that literal. Collapse a sweep into one TSV.
- **Eval-only runs of `train_rna.py`** (`--max_steps 1 --eval_first true`): keep `--warmup_steps` >= 1.

## Rules and pitfalls

- **The `--model_name` block of `configs/configs_model_type.py` is applied after the command line.** It re-sets
  `model.N_cycle`, `model.template_embedder.n_blocks` and `sample_diffusion.N_step`, so those flags are overwritten
  and have no command-line override (a checkpoint config can set `model.N_cycle`, applied after that block). Verify
  any structural flag from the load report and parameter count.
- **EMA decays per optimizer step, so a bigger batch is a new run, not a resume.** Changing the batch changes the EMA
  window in structures (to match a batch-8 run at batch 32 use 0.999^4); rescale LR, decay interval, EMA and the eval /
  checkpoint intervals together.
- **Every test set with protein chains needs its own protein MSA store.** A missing index degrades to a query-only MSA
  without an error; featurize one protein target and read its MSA depth before trusting a protein-RNA eval.
- **Compare numbers only within one GPU type.** L4 is for wiring checks only.
- **Compare numbers only within one runner.** The triangle-attention kernel defaults differ: `train_rna.py` (and its
  in-training evals) reads `TRIANGLE_ATTENTION` with default `cuequivariance`, the config default; `inference_rna.py`
  (`eval_checkpoint.sh`) defaults it to `triattention`. Coordinates at the same seed differ between the two. Set
  `TRIANGLE_ATTENTION` the same in both if you must compare across them.
- **Compare RNA-only and complex checkpoints with the same `allowed_mol_types` on both sides.** The top-level lDDT
  and RMSD are computed over whatever complex was built.
- **LSF reads a job script when the job starts, not when you submit.** Do not edit a launcher while its jobs pend.
- **Do not pass comma-separated values through `bsub -env`** (commas split the variable list), and never wrap `bsub` in
  `eval`; put optional flags in a bash array.
- **Never write files a job reads under `/tmp`.** Compute nodes cannot see the login node's `/tmp`.
- **ITT: an exit code 0 does not mean the motif was supervised.** Build the CSVs with `build_itt_motif.py`, or replay
  the loader's `ID` parse on a hand-written one, and check `has_gt_coords_rate`.
