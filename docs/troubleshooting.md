# Troubleshooting

Find the message or symptom, then the fix. Setup is in [install.md](install.md), prediction in
[inference.md](inference.md), checkpoint configs in [checkpoints.md](checkpoints.md), section 4. Scheduler settings
are in [lsf.md](lsf.md).

## 1. Messages and what they mean

| Message (log or file) | Runner | Meaning | Section |
|---|---|---|---|
| `[ccd] <runner>: chemical component dictionary (CCD) files missing; nothing was run.` | all | the CCD is not installed where the runner looks; the run stops before it reads a checkpoint, exit 2 | 5.11 |
| `[OOM ERROR] Skipping sample <name>` | `inference_rna.py` | the forward pass ran out of GPU memory; the target has no prediction; the job continues and the target is not in the final failure list | 2 |
| `[OOM ERROR][metrics] Skipping metrics for sample` | `inference_rna.py` | the structure was written, the in-loop metrics ran out of memory | 2 |
| `[SAMPLE ERROR] Skipping sample ...`, then `[SAMPLE ERROR] <n> sample(s) failed` at the end | `inference_rna.py` | another per-target error; the job continues, then exits 1 with the list | 2.1 |
| `[memory-downgrade] N_token=... -> ...` | `inference_rna.py` | the per-target precision and chunking settings; printed for almost every target, small ones included (normal) | 2.3 |
| `[checkpoint_blocks] block 12/48 last=... mem=...GiB` | both | per-block progress of a large forward pass (normal) | 2.3 |
| `CUDA out of memory` in `<dump_dir>/ERR/<name>.txt` | `predict_rna.py` | that target ran out of memory; the job continues and exits 0 | 2 |
| `Nucleo Inference: model=<name>` | `predict_rna.py` | the `--model_name` given | 5.4 |
| `Architecture: N_cycle=10, N_step=200 (model_configs override applied)` | `predict_rna.py` | the architecture the run uses; `NOT applied` means `--model_name` is not a registered architecture name, which is expected when the checkpoint's config sets it | 5.4 |
| `Triangle kernels: mult=..., attn=...` | `predict_rna.py` | the kernels in use | 3 |
| `Checkpoint config: embedded: <n> of <m> flags applied` (or `sidecar <path>`) | all | the checkpoint's own settings were applied | 5.2 |
| `WARNING: checkpoint ... carries no config` | all | the run uses the repo defaults | 5.2 |
| `Checkpoint load: missing=<n>, unexpected=<m>` | all | key mismatch between the weights and the model built | 5.1 |
| `Dropped <n> shape-mismatched keys (load_strict=False)` (`train_rna.py`: `Dropped <n> shape-mismatched keys from checkpoint`) | all | those weights were not loaded | 5.1 |
| `WARNING: checkpoint weights not used by this model` | all | a wrong architecture flag | 5.1 |
| `[layers] no GPU of compute capability 8.x or 9.x: using torch layer norm` | all | no GPU of capability 8.x / 9.x on the host (Blackwell, older GPUs, CPU hosts); expected | 3.3 |
| `[layers] fast_layer_norm kernel unavailable (...)` | all | the fused kernel failed to build or load; the run uses the torch layer norm | 3.3 |
| `No valid anchor entity for chain permutation` (warning) | evaluation | chain permutation fell back to the identity mapping; not fatal | 5.8 |
| `ckpt <id> failed: predict_rna.py failed for ckpt <id> (rc=...)` | `fleet_predict.py` | that member's `predict_rna.py` exited non-zero; its output is in the fleet log just above; the other members still run | 6 |
| `MSA query/size mismatch for <chain type>, falling back to query only.` | prediction and eval | the a3m does not match the chain; the target fails despite the wording | 5.6 |
| `ValueError: --dump_chemmap true needs --data.chemical_mapping.enable_1D true` | `predict_rna.py` | the chemical-mapping head is off for this run | 5.9 |

## 2. Out of memory

### 2.1 What each runner does

- **`inference_rna.py`** catches an out-of-memory error per target, logs `[OOM ERROR]` with `N_token`, `N_atom` and
  `N_msa`, and continues. A metrics-stage OOM keeps the structure and skips only the metrics. Any other per-target
  error is logged as `[SAMPLE ERROR]`; the job finishes the rest, prints the failure list and exits 1. OOM-skipped
  targets are not in that list: a job whose only failures are OOMs exits 0. Grep the log for `[OOM ERROR]`.
- **`predict_rna.py`** catches every per-target error, OOM included, writes it to `<dump_dir>/ERR/<name>.txt` and
  continues. The job exits 0 even when targets failed. The one exception is a `--dump_chemmap` check (section 5.9),
  which stops the run.
- **`train_rna.py`** stops on an OOM in a training step. An OOM on an in-training eval target logs
  `[OOM] Skipping eval sample` and continues.
- Eval sets skip every target above `--test_max_n_token` (default 1024 tokens) before any forward pass, and training
  skips structures above `--train_max_n_token` (2048).

### 2.2 Fixes, in order

1. **Use a bigger GPU.** Approximate reach:

   | GPU | Memory | Reach |
   |---|---|---|
   | L4 | 22 GB | every validation target up to about 1,000 tokens / 21k atoms (larger untested); the largest target's in-loop metrics run out of memory |
   | A100, H100 | 80 GB | every validation target; above 4,096 tokens the trunk runs on the in-place torch path and takes hours |
   | H200 | 141 GB | first choice above 4,096 tokens |
   | RTX PRO 6000 | 96 GB | env `nucleo_bw` |
   | B300 | 268 GB | env `nucleo_bw` |

2. **Set the allocator and memory env vars** before `python`. `tutorial/scripts/run_tutorial.sh` exports
   `PYTORCH_CUDA_ALLOC_CONF`, `NUCLEO_FORCE_TORCH_TRIMUL_N=4096` and `NUCLEO_EMPTY_CACHE_BETWEEN_BLOCKS=1`; the
   launchers set only `PYTORCH_CUDA_ALLOC_CONF`; `inference_rna.py` overrides the last two lines below per target
   (section 2.3):
   ```bash
   export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less fragmentation
   export NUCLEO_EMPTY_CACHE_BETWEEN_BLOCKS=1                # free the cache between trunk blocks
   export NUCLEO_BLOCK_LOG_EVERY=4                           # progress line every 4 blocks
   ```
3. **Serialize the diffusion samples** (`predict_rna.py`; `inference_rna.py` does it by itself on large targets):
   ```bash
   python runner/predict_rna.py ... --infer_setting.sample_diffusion_chunk_size 1
   ```
   Peak atom-level memory then scales with one sample instead of five. Costs wall time on that target only.
4. **Score without the in-loop metrics** when only the metrics run out of memory: pass `--eval_metrics false` to
   `inference_rna.py`, or keep the structures it wrote and score them with `benchmark/scoring`
   ([evaluation.md](evaluation.md)).

### 2.3 Knobs

| Knob | Default | Effect |
|---|---|---|
| `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | unset | reduces fragmentation; set in every launcher |
| `--infer_setting.sample_diffusion_chunk_size` | 5 (= `N_sample`, so no chunking) | 1 runs the diffusion samples one at a time |
| `--infer_setting.chunk_size` | 256 | attention chunking at inference, at every size |
| `--infer_setting.lddt_metrics_chunk_size` | 1 | in-loop lDDT chunking |
| `--metrics.clash.chunk_size` | 1024 | row-chunked clash metric; 0 = chunk only when a chain exceeds `auto_chunk_threshold` (4096) atoms |
| `--eval_metrics` | true | false skips loss and metrics in `inference_rna.py` |
| `--test_max_n_token` | 1024 | eval targets above it are skipped |
| `NUCLEO_FORCE_TORCH_TRIMUL_N` | 4096 | above this many tokens the triangle multiplication uses the in-place torch path instead of cuEquivariance, whose fused kernel allocates twice the pair representation |
| `NUCLEO_EMPTY_CACHE_BETWEEN_BLOCKS` | 0 | 1 empties the CUDA cache after each trunk block (inference only) |
| `NUCLEO_BLOCK_LOG_EVERY` | 0 | N > 0 prints a `[checkpoint_blocks]` progress line every N blocks |
| `NUCLEO_MODEL_DTYPE=bf16` | unset | casts the trunk weights (pairformer, MSA, template modules) to bf16, about 5 GB less; read by `inference_rna.py` only |

**`inference_rna.py` per-target memory policy** (restored after each target; logged as `[memory-downgrade]` whenever a
setting differs from the config, which is almost every target):

| Condition | Change |
|---|---|
| `N_token` <= 2560 | confidence head and diffusion sampler skip AMP (the config default runs the confidence head under AMP) |
| `N_token` > 2560 | confidence head under AMP; above 3840 tokens also the diffusion sampler |
| `N_atom` > 40,000 | confidence head and diffusion sampler under AMP |
| `N_token` > 2560 or `N_atom` > 20,000 | diffusion samples one at a time; bf16 autocast for the target |
| `N_token` > 4096 | torch triangle multiplication, cache emptied between blocks, progress line every 4 blocks |

`inference_rna.py` sets the three `NUCLEO_*` trunk variables itself, per target. Above 4,096 tokens it sets
`NUCLEO_FORCE_TORCH_TRIMUL_N=4096` and `NUCLEO_EMPTY_CACHE_BETWEEN_BLOCKS=1`, and `NUCLEO_BLOCK_LOG_EVERY=4` only
if the variable is unset; for every smaller target it sets `999999`, `0` and `0`. So an exported value lasts only until
the first target of 4,096 tokens or fewer, and after that a large target prints no `[checkpoint_blocks]` lines.

`predict_rna.py` applies the same AMP tiers by token count, and the switch to torch triangle multiplication above
4,096 tokens is the code default (`nucleo/model/triangular/triangular.py`), so it applies there too. Cache emptying,
block logging and diffusion-sample chunking are yours to set on `predict_rna.py`.

### 2.4 Training

| Knob | Code default | Training launchers | Note |
|---|---|---|---|
| `--train_crop_size` | 512 | 512 | tokens per training crop |
| `--diffusion_batch_size` | 32 | 32 | noise samples per structure |
| `--diffusion_chunk_size` | 4 | 4 | chunks the diffusion batch |
| `--blocks_per_ckpt` | 1 | 1 | activation checkpointing, one block per checkpoint |
| `--iters_to_accumulate` | 1 | `ACCUM`, default 4 (1 node x 8 GPUs); 2 on 2 nodes | keeps 32 structures per optimizer step |

Lower the crop or the diffusion batch only on purpose: both change the recipe ([training.md](training.md)).

## 3. Kernels

### 3.1 Triangle attention (`--triangle_attention`)

Default per runner (the command-line flag wins over the environment variable):

| Runner | Default | Set by |
|---|---|---|
| `inference_rna.py` (so every `structure_internal` / `structure_external` number) | `triattention` | env `TRIANGLE_ATTENTION`, else `triattention` |
| `train_rna.py` | `cuequivariance` | env `TRIANGLE_ATTENTION`, else `cuequivariance` |
| `predict_rna.py`, `fleet_predict.py` | `cuequivariance` | `configs_base.py` |

The kernel is not the only difference. `predict_rna.py` / `fleet_predict.py` run the forward pass under bf16 autocast
(`--dtype bf16`; at 2,560 tokens or fewer the diffusion sampler and confidence head run fp32) with
`enable_efficient_fusion` and `enable_diffusion_shared_vars_cache` on (`configs/configs_inference.py`);
`inference_rna.py` runs fp32 (it ignores `--dtype`; bf16 only above 2,560 tokens or 20,000 atoms, or with
`NUCLEO_BF16_EVAL=1`) with both off (`configs/configs_base.py`). So coordinates from `inference_rna.py` (and every
eval number) and from `predict_rna.py` / `fleet_predict.py` are not directly comparable, even at the same seed. To
put `predict_rna.py` on the evaluation runner's settings, pass `--dtype fp32 --enable_efficient_fusion false
--enable_diffusion_shared_vars_cache false --triangle_attention triattention` (for `fleet_predict.py`, in a member's
`extra_args` in the fleet spec); [known_issues.md](known_issues.md), section 3, has what that does and does not
explain. The evals harness passes its jobs only an allowlisted environment, without `TRIANGLE_*`
(`evals/lib/lsf.py`, `job_env`), so its jobs always run `inference_rna.py`'s defaults; a direct `inference_rna.py` or
`train_rna.py` run reads the variables.

| Value | What it is | Use |
|---|---|---|
| `cuequivariance` | NVIDIA cuEquivariance kernel | default of `predict_rna.py`, `fleet_predict.py`, `train_rna.py` |
| `triattention` | Triton kernel in `nucleo/model/tri_attention/` | default of `inference_rna.py`; autotunes on first use and writes its cache into the checkout (`TriAttentionCache/<rank>/`) |
| `torch` | plain PyTorch | slower (both triangle kernels on torch: about 1.5 times per training step on B300, against cuEquivariance). Picked automatically only by `predict_rna.py` on GPU capability 7.x, and by `fleet_predict.py` when CUDA is unavailable; `inference_rna.py` and `train_rna.py` never fall back |

Attention over 16 or fewer positions always runs on the torch path, whatever the setting.

### 3.2 Triangle multiplication (`--triangle_multiplicative`)

`cuequivariance` (default in every runner) or `torch`. `inference_rna.py` and `train_rna.py` also read the env
variable `TRIANGLE_MULTIPLICATIVE`. Above `NUCLEO_FORCE_TORCH_TRIMUL_N` tokens (4096) inference switches to the
in-place torch path by itself (section 2.3).

### 3.3 Layer norm

- The fused layer-norm kernel runs on capability 8.x and 9.x (A100, L4, H100, H200). It loads a prebuilt `.so`
  beside `nucleo/model/layer_norm/layer_norm.py` (`scripts/fetch_weights.sh` places the release's build for the
  `nucleo` env), or builds on the first GPU layer norm into `$NUCLEO_KERNEL_CACHE` when there is none or it does not
  load ([install.md](install.md), section 5). A failed load or build logs
  `[layers] fast_layer_norm kernel unavailable (...)` and the run uses the torch layer norm.
- On any other capability (10 and above: RTX PRO 6000, B300; also 7.x and older) and on CPU hosts the code uses the
  torch layer norm by itself and logs `[layers] no GPU of compute capability 8.x or 9.x: using torch layer norm`.
- `LAYERNORM_TYPE` set to anything other than `fast_layernorm` forces the torch layer norm on any GPU.
- A stale `<build dir>/lock` under `$NUCLEO_KERNEL_CACHE` makes the build fail and the run fall back to the torch
  layer norm for its whole length. Remove the lock only when no build is running.

## 4. GPU types

**Compare runs on one GPU type.** With identical code, seed and input, coordinates can differ between GPU types, and
runs are not bit-exact on one GPU either.

**Environments by GPU** (`tutorial/launchers/nucleo_env.sh` picks one from the GPU):

| GPU | Env | If you use the other one |
|---|---|---|
| A100, H100, H200, L4 | `nucleo` | `nucleo_bw`: a few predictions diverge |
| RTX PRO 6000 | `nucleo_bw` | `nucleo`: 1-GPU jobs work; multi-GPU fails with NCCL `CUDA error: an illegal memory access` |
| B300 | `nucleo_bw`, plus `export TRITON_PTXAS_PATH=/usr/local/cuda-13.0/bin/ptxas` | `nucleo`: `LLVM ERROR: Cannot select: intrinsic %llvm.nvvm.shfl.sync.bfly.i32`, exit 134, no output |

**A new GPU type:** before trusting a pool from it, predict one target and check that the `[layers]` line is as
expected and that `plddt` in the confidence JSON is a number. A kernel without code for the GPU can return all-NaN
coordinates in a valid-looking mmCIF, with exit code 0, an empty `ERR/` and `has_clash: false`; a card doing no work
also shows near-idle utilisation and temperature in `lsload -gpuload`.

**Kernel choice moves coordinates too.** The torch and cuEquivariance kernels give different structures at the same
seed, and the runners' triangle-attention defaults differ (section 3.1). Keep one kernel setting per comparison.

## 5. Load and config errors

### 5.1 The load guard and key mismatches

```
RuntimeError: Checkpoint load: the checkpoint has weights for ['contact_map_module'], which this run does not build ...
RuntimeError: Checkpoint load: this run builds ['contact_map_module'], which the checkpoint has no weights for ...
```

The run's `contact_map_module` / `atom_template_module` switches do not match the weights. Fix: let the checkpoint's
config set them (keep its sidecar next to the `.pt`), or pass the matching profile with
`--ckpt_config configs/ckpt_profiles/<family>.yaml`. To predict with a Protenix base file (`protenix_base_*.pt`, no
config) pass `--ckpt_config configs/ckpt_profiles/protenix_v1.yaml` ([checkpoints.md](checkpoints.md), section 8): it also
sets the template-embedder key the load guard cannot check. `--model.contact_map_module.enable false` alone clears the
guard but leaves that key on the repo default. `--override_ckpt_config true` runs a conflict anyway with a warning; the
model is then not the one that was trained.

- `train_rna.py` treats a built module with no weights as a fresh start (log: `start from fresh initialisation`).
- With `--load_strict False` (the default) other mismatched keys are dropped without an error. Read
  `Checkpoint load: missing=<n>, unexpected=<m>`; for a release file both are 0, and any mismatch stops the run
  (`a release file must load exactly`).
- `Missing key(s) in state_dict` comes from `--load_strict True` on a checkpoint that adds or drops modules.

### 5.2 Checkpoint config conflicts

```
ValueError: --model.contact_map_module.enable False conflicts with the checkpoint's True (<source>); pass --override_ckpt_config true to run it anyway
ValueError: --ckpt_config <yaml> conflicts with the checkpoint's own config (sidecar <path>) on [...]
ValueError: checkpoint config version ..., this code reads 2
```

The command line (or `--ckpt_config`) contradicts an architecture key of the checkpoint's config: `model.N_cycle`,
`model.contact_map_module.enable`, `model.template_embedder.empty_returns_zero`. Drop the flag. Other flags you set on the command line win without a message.

`WARNING: checkpoint ... carries no config` means repo defaults (the default recipe). Expected for the Protenix base
and for a training run's own checkpoints; pass the family profile ([checkpoints.md](checkpoints.md), section 4).

### 5.3 Inference dropout refused

```
SystemExit: --inference_dropout True refused: set NUCLEO_ALLOW_INFERENCE_DROPOUT=1 only for a deliberate dropout experiment ...
```

The flag applies the pairformer's training-rate dropout at inference, which no evaluation used. Remove
`--inference_dropout True` from the command. On `fleet_predict.py` the flag is passed
to every member, so every member refuses (`ckpt <id> failed`) and the job exits 1.

### 5.4 Wrong architecture, no error

- **`predict_rna.py`: `--model_name` is both the file name and the architecture.** The weights are
  `<load_checkpoint_dir>/<model_name>.pt` and its config is the sidecar `<model_name>.nucleo_config.yaml` beside it. A
  name registered in `configs/configs_model_type.py` (for example the v1.0.0 bases, `protenix_base_default_v1.0.0`)
  applies its architecture block; any other name logs `NOT applied`. That is expected when the checkpoint carries a
  config (every release file: its embedded config sets the architecture); with no config the run is on the base
  config. Load the release files by the `ckpt_dir` and `model_name` of their `fleet_specs/` entries
  ([checkpoints.md](checkpoints.md), section 3).
- **A registered `--model_name` overrides `--model.N_cycle`, `--sample_diffusion.N_step` and
  `--model.template_embedder.n_blocks` from the command line without a message.** The architecture block is applied
  after the command line is parsed. Read the `Architecture:` log line.
- **A release file's name (`nucleo_post_casp`, `PDB-1` ... `Distilled-3`, `contact`, `atom_template_contacts`) is not
  a registered name,** so on `predict_rna.py` / `fleet_predict.py` the command line wins over the file's config:
  `--sample_diffusion.N_step` takes effect; `--model.N_cycle` is an architecture key and a value other than the
  file's is refused unless `--override_ckpt_config true`; a template block count other than the file's
  (`n_blocks`) leaves weights unloaded, which the release-file load check refuses unless
  `--override_ckpt_config true`.
- **`inference_rna.py` needs an architecture name** in `--model_name` (a checkpoint id raises `KeyError`) and takes
  the weights from `--load_checkpoint_path` / `--load_ema_checkpoint_path`.

### 5.5 Missing protein MSA

| Runner | Message | Fix |
|---|---|---|
| `predict_rna.py` | `[InferenceMSAFeaturizer] protein entity <id> (<n> aa) has NO MSA in the input JSON ...` in `ERR/<name>.txt`; no prediction for that target | add `unpairedMsaPath` (or `pairedMsaPath`) to the protein entry ([input_json.md](input_json.md)) |
| `fleet_predict.py` | `protein entries [...] have no MSA in <json>`, exit 2 before any member runs | the same |
| eval sets (`inference_rna.py`, in-training eval) | `[MSAFeaturizer] <test set>: protein chain of <pdb> ... has no MSA in the protein store` | declare `msa.prot` (`seq_to_pdb_idx_path` + `pdb_mmseqs_dir`) for that test set, or build the MSA |

`--allow_missing_protein_msa True` (prediction only) folds the protein from its sequence with a warning. Use it only
on purpose: on a protein-RNA complex the protein MSA can move the TM-score by a large margin.

### 5.6 `MSA query/size mismatch for polyribonucleotide`

The first sequence of the a3m is not the chain's sequence. Despite the wording nothing falls back: the error is not
caught, so the target fails (`ERR/<name>.txt` on `predict_rna.py`). A homodimer gives its MSA once, on one entry with
`"count": 2`; each chain of a heterodimer gets its own a3m. The old key `msa.precomputed_msa_dir` is read only for
protein chains; an RNA entry using it runs without its MSA ([input_json.md](input_json.md)).

### 5.7 Templates read but the prediction looks unconditioned

On `predict_rna.py`, read the `Conditioning: templates=<k>` line per target; `unconditioned` means nothing was read. Template rows land on
query residues by residue number: a trimmed or extended query needs a renumbered CSV
([conditioning.md](conditioning.md)).

### 5.8 Chain permutation warning

`No valid anchor entity for chain permutation` during evaluation means the symmetric-chain matching found no usable
chain (often after `global_allowed_mol_types rna` stripped the others) and fell back to the identity mapping. The run
continues.

### 5.9 `--dump_chemmap` stops the run

`predict_rna.py --dump_chemmap true` writes the chemical-mapping head's 1D output as
`<name>_seed_<s>_chemmap.npz` next to the structures. Three checks stop the whole run instead of skipping a target:

| Message | Fix |
|---|---|
| `--dump_chemmap true needs --data.chemical_mapping.enable_1D true` | pass the checkpoint's chemmap flags (Nucleo post-CASP's config sets them) |
| `--dump_chemmap: ... chemical_mapping_head parameters are missing from <ckpt>` | this checkpoint has no head; drop the flag |
| `<name>: [...] present in the input features; --dump_chemmap never takes measured chemical-mapping data as input` | remove the measured profile from the input |

A head that loads is not necessarily trained: only Nucleo post-CASP and the fleet members Distilled-1, Distilled-2 and
Distilled-3 carry a trained 1D head (Nucleo post-CASP alone a trained 2D head); PDB-1, PDB-2 and the specialists
return meaningless profiles with no error (`fleet_specs/README.md`, "Chemical mapping heads").

### 5.10 Relaxed structures with inverted riboses

Every default relax path (`runner/postprocess.py`, so `fleet_predict.py --postprocess openmm` and the evals relax)
runs OpenMM with the chirality guards off, the setting of every published number. OST and Phenix clashscore do not
see an inverted ribose. Check with `scripts/relax_qc/bundle_qc.py` (column `chir_inverted`) and pick raw or relaxed per
model with `scripts/relax_qc/arbitrate_relax.py`; to relax with the four-centre guard see
[postprocessing.md](postprocessing.md) section 5.

### 5.11 CCD files missing

Every runner reads the chemical component dictionary (CCD): the reference conformers of all residues come from it,
ligands given as `CCD_<code>` too. `predict_rna.py`, `fleet_predict.py`, `inference_rna.py` and `train_rna.py` check
for its files at start-up, before they read a checkpoint, and stop with exit status 2 and one message:

```
[ccd] predict_rna.py: chemical component dictionary (CCD) files missing; nothing was run. Missing:
  <repo>/release_data/ccd_cache/components.v20240608.cif
  <repo>/release_data/ccd_cache/components.v20240608.cif.rdkit_mol.pkl
Searched, in this order (configs/configs_data.py; the first folder with a complete set is used):
  ...
```

The message lists the files the run would read and every folder searched: `$NUCLEO_DATA_ROOT/ccd_cache/` (only when
it also holds `clusters-by-entity-40.txt`; with `NUCLEO_DATA_ROOT` unset, `ccd_cache/` in the working directory),
then `release_data/ccd_cache/` in the code directory. Fix: rerun `bash scripts/fetch_weights.sh`, which places the two files in
`release_data/ccd_cache/` ([install.md](install.md), section 4).

An agentic campaign checkout gets links to the source checkout's `release_data/ccd_cache/` files from
`agentic/benchmark/harness/new_campaign.sh`, which stops when neither that folder nor `$NUCLEO_DATA_ROOT/ccd_cache/`
holds the CCD.

## 6. Where the logs are

| Runner | Files |
|---|---|
| `predict_rna.py` | stdout / the LSF `-o` file: the start-up lines of section 1, then one `<name> succeeded. Forward time: ...` per target and seed; `<dump_dir>/ERR/<name>.txt` per failed target; `<dump_dir>/ERR/error.txt` when the input JSON could not be loaded at all. The run creates `ERR/` at the start, so an empty `ERR/` means no target failed |
| `fleet_predict.py` | its own stdout / LSF `-o` file, which also carries every member's `predict_rna.py` output, interleaved; per member, the predictions and `ERR/` under `$OUTPUT_DIR/<id>/` and the exact input in `$OUTPUT_DIR/_inputs/<id>.json` |
| `inference_rna.py` | stdout (`[OOM ERROR]`, `[SAMPLE ERROR]`, `[memory-downgrade]`, the final failure list); `<base_dir>/<run_name>_<timestamp>/config.yaml` (the resolved config) and `errors/` |
| `train_rna.py` | stdout; the run directory ([training.md](training.md)); `overlap_check.tsv` |
| progress of a large target | stderr: `[checkpoint_blocks]` lines when `NUCLEO_BLOCK_LOG_EVERY` > 0 |

`fleet_predict.py` exits 2 on a pre-check before any member runs (the CCD files missing, section 5.11; `OUTPUT_DIR`,
`INPUT_MSA_DIR` or `INPUT_TEMPLATES_DIR` unset when the spec needs it, a protein entry with no MSA). After that it exits
0 while targets failed inside a member and while whole members failed (`ckpt <id> failed:`), and 1 only when no member
produced a prediction for the pool. With `--no_pool` it exits 0 even when every member failed. Check each member's
`ERR/` and grep the log for `failed`. `blind_eval/predict.sh` counts a target as done only when its top-5 manifest has 5
rows (members x `max_per_ckpt` when that is fewer) and every structure it names exists; a smaller pool is left for a
rerun.

## Rules and pitfalls

- **Read `ERR/`, the exit code and the log, not only the job state.** `predict_rna.py` exits 0 with failed targets
  (a missing CCD stops it with status 2 before any target; `tutorial/scripts/run_tutorial.sh` exits 1 when no
  structure was written); `inference_rna.py` exits 1 only on `[SAMPLE ERROR]`, so also grep its log for
  `[OOM ERROR]`.
- **Never score a missing or NaN structure as 0.** Give it its own status and leave the metric empty.
- **One GPU type per comparison.** Both arms of any comparison need the same hardware mix; record
  `torch.cuda.get_device_name(0)` with each run, and group by the host a job ran on (the LSF epilogue), not the queue
  you submitted to.
- **Test a code change against a same-code control on the same GPU type.** Runs are not bit-exact even on one host;
  compare the change to the control's spread, not to zero.
- **Keep each runner's default kernels for anything you will quote, and one kernel setting per comparison.** Kernel
  choice moves coordinates, the defaults differ between `inference_rna.py` and `predict_rna.py`, and the published
  numbers were made with each runner's defaults; leave `TRIANGLE_*` unset in a shell that runs `inference_rna.py`
  directly.
- **Check one prediction on a new GPU type before trusting a prebuilt CUDA extension.** An extension without code for
  that GPU can import cleanly and return NaN (section 4).
- **Check that a structural flag took effect.** A flag the architecture block or the checkpoint config overrides is
  dropped silently; read the `Architecture:`, `Checkpoint config:` and `Checkpoint load:` lines.
- **Do not override a load-guard or config refusal to make a run go.** It means the command line contradicts how the
  checkpoint was trained; fix the flag.
- **Give every protein chain an MSA, in prediction and in every test set.** On a protein-RNA complex the protein MSA
  can move the TM-score by a large margin.
- **QC every relaxed file you ship for ribose chirality.** The default relax runs unguarded and the usual
  checks miss an inversion (section 5.10).
- **A stalled job: judge it by the modification time of its log, not the scheduler state.** A node the scheduler
  cannot reach often comes back, and the job resumes where it was.
- **Do not edit a job script submitted by path (`bsub ... script.sh`) while its jobs are pending.** LSF reads it when
  each job starts, so later elements run the edited file; `bsub < script.sh` spools a copy at submission.
