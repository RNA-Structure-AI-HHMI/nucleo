# Installation

Nucleo runs on Linux with an NVIDIA GPU. This page sets up a checkout: the environments, the package, the weights, the
chemical component dictionary, the fused layer-norm kernel, the optional tools and a smoke test. Run every command
from the repository root. On a cluster, run anything heavier than `git` inside a job ([lsf.md](lsf.md)).

## 1. Environments

| Env | File | GPUs | Used for |
|---|---|---|---|
| `nucleo` | `environment.yml` | A100, H100, H200, L4 and other GPUs of compute capability below 10 | prediction, training, evaluation, OpenMM relaxation, USalign, MMseqs2, the selection and QC scripts |
| `nucleo_bw` | `environment-bw.yml` | B300, RTX PRO 6000 (Blackwell, capability 10 and above) | the same, on Blackwell |
| `nucleo_ost` | `benchmark/env/nucleo_ost.yml` | CPU | OpenStructure 2.11.1 for stereochecked lDDT |

`nucleo_bw` has the same packages as `nucleo` except the GPU stack:

| Package | `nucleo` | `nucleo_bw` |
|---|---|---|
| torch / torchvision / torchaudio | 2.7.1 / 0.22.1 / 2.7.1, CUDA 12.8 | 2.11.0 / 0.26.0 / 2.11.0, CUDA 13.0 |
| Triton | 3.3.1 | 3.6.0 |
| cuEquivariance (+ ops) | 0.9.1, `-cu12` | 0.13.0, `-cu13` |

`nucleo_bw` needs an NVIDIA driver for CUDA 13 (580 or later). Both envs install NVIDIA-licensed wheels: the
cuEquivariance ops (`cuequivariance-ops-*`) and the CUDA runtime libraries (`nvidia-*`), under NVIDIA's licence
agreements. [THIRD_PARTY.md](../THIRD_PARTY.md) lists the terms of every package.

```bash
mamba env create -f environment.yml        # creates nucleo
mamba activate nucleo
pip install -e .                           # editable install of the checkout
```

For Blackwell GPUs, `mamba env create -f environment-bw.yml` creates `nucleo_bw`; on B300 also
`export TRITON_PTXAS_PATH=<CUDA 13.0 toolkit>/bin/ptxas` (Triton's bundled `ptxas` does not know the B300
architecture). When an env file changes: `mamba env update -f environment.yml --prune`.

**The editable install.** `pip install -e .` (from `pyproject.toml`) puts the checkout on the Python path, so
`nucleo`, `configs`, `runner` and `scripts` import from it in any directory. The code reads configs, specs,
`benchmark/` and `release_data/` relative to the checkout, so install it editable only. A second checkout or a copy
of the code imports the installed checkout unless you set `PYTHONPATH=<that copy>` when you run code from it.
`pyproject.toml` declares no dependencies: the env files are the tested stack, and pip would otherwise replace the GPU
packages of `nucleo_bw`.

**Activating an env in a job.** Job scripts source `tutorial/launchers/nucleo_env.sh` on the GPU host. It reads the
GPU's compute capability, activates `nucleo` (below 10) or `nucleo_bw` (10 and above), sets `TRITON_PTXAS_PATH` on
B300, and logs one line, for example `[nucleo_env] GPU capability 8.9: env nucleo`. `CONDA_ENV` set beforehand wins.
On a cluster that provides CUDA and GCC as environment modules, set `NUCLEO_ENV_SETUP` (run before `nucleo`) and
`NUCLEO_BW_ENV_SETUP` (run before `nucleo_bw`) to the shell command that loads them ([lsf.md](lsf.md)).

## 2. Environment variables

Export them in your shell: copy `.env.example` (it lists them all) to `.env`, fill it in, and load it with
`set -a; source .env; set +a` in each shell and job script. `runner/train_rna.py` and `runner/inference_rna.py` also read a `.env` file in the working
directory (template: `.env.example`), but only for variables not already set; `predict_rna.py`, `fleet_predict.py`
and the launchers do not read it.

| Variable | Needed for | Holds |
|---|---|---|
| `NUCLEO_DATA_ROOT` | training, evaluation | the data root: one directory per cell, and `ccd_cache/` ([datasets.md](datasets.md), section 1) |
| `NUCLEO_USALIGN`, `NUCLEO_OST` | scoring | the USalign and OpenStructure `ost` binaries; unset, `USalign` / `ost` on `PATH` |
| `NUCLEO_KERNEL_CACHE` | GPU runs | where the fused layer-norm kernel is built (section 5); default `~/.cache/nucleo/kernels` |
| `NUCLEO_HF_REPO`, `NUCLEO_HF_REVISION`, `NUCLEO_HF_ENDPOINT` | `scripts/fetch_weights.sh`, `scripts/fetch_eval_data.sh` | the Nucleo model repository on Hugging Face, its revision and the server (section 3) |
| `NUCLEO_HF_EVAL_REPO`, `NUCLEO_HF_EVAL_REVISION` | `scripts/fetch_eval_data.sh` | the `nucleo-eval` dataset repository (default: the model repository's owner) and its revision (default `NUCLEO_HF_REVISION`) |
| `NUCLEO_WEIGHTS_SOURCE` | `scripts/fetch_weights.sh` | a local folder that holds the release weights, in place of the download (section 3) |
| `NUCLEO_WEIGHTS_FILES` | `scripts/fetch_weights.sh` | fetch only these checkpoints, space-separated paths as in `SHA256SUMS` (e.g. `nucleo_post_casp.pt`) |
| `NUCLEO_EVALS_ROOT`, `NUCLEO_INTERNAL_EVAL_DIR` | the evals harness | its run root; a folder of internal references that do not ship ([evaluation.md](evaluation.md), section 5) |
| `NUCLEO_GT_ROOT`, `NUCLEO_EVAL_GT_ROOT` | the in-training eval | the root of the benchmark references; where an eval writes ground truth it cannot write under the data root ([evaluation.md](evaluation.md), section 2) |
| `DSSR_BIN`, `NUCLEO_PHENIX_ENV`, `NUCLEO_OPENMM_ENV`, `NUCLEO_HTMLPDF_ENV`, `NUCLEO_RNET_DIR`, `NUCLEO_RNET_WEIGHTS`, `NUCLEO_RMSA_JOB`, `NUCLEO_RMSA_CACHE` | optional tools | section 6 |
| `NUCLEO_MMSEQS_TEMPLATE_DB` | MMseqs2 templates for a new target | the template database, built once with `scripts/templates/build_template_db.py` ([inference.md](inference.md), section 4) |
| `NUCLEO_AGENTIC_ROOT` | Agentic Folding runs | a folder of your own for campaigns (`agentic/`) |
| `NUCLEO_LSF_PROJECT`, `NUCLEO_GPU_QUEUE`, `NUCLEO_CPU_QUEUE`, `NUCLEO_LSF_GPU_NAME` | LSF jobs | [lsf.md](lsf.md) |
| `WANDB_PROJECT`, `WANDB_ENTITY`, `WANDB_DIR` | `--use_wandb true` only | your Weights & Biases settings |

Prediction from an input JSON needs none of them: a JSON names its own MSA and template files, and the chemical
component dictionary falls back to `release_data/ccd_cache/` (section 4).

## 3. Weights

The repository tracks each checkpoint's config and model card under `release_data/checkpoints/`; the weights come
separately, from the Nucleo model repository on Hugging Face. `scripts/fetch_weights.sh` downloads them, checks every
file against `release_data/checkpoints/SHA256SUMS` and then places them beside their configs (nothing is placed when
a check fails; a rerun resumes an interrupted download):

```bash
bash scripts/fetch_weights.sh                                   # download (about 13 GB with the CCD)
bash scripts/fetch_weights.sh --source <folder with the release files>     # or from a local copy
```

| Option | Default | Meaning |
|---|---|---|
| `--source DIR` | `$NUCLEO_WEIGHTS_SOURCE`; unset, download | a local folder that holds the files in the layout below |
| `--download-dir DIR` | `DEST/.download` | where downloads wait for the check; each checked file is moved into place |
| `--copy` | off | with `--source`: copy the files (default: symbolic links to the source); a container that mounts only the weights root (the `Dockerfile` example) needs it |
| `--dest DIR` | this checkout's `release_data/checkpoints` | the weights root; the check always reads this checkout's `SHA256SUMS` |
| `--no-verify` | off | skip the `SHA256SUMS` check |
| `--no-kernel` | off | do not place the prebuilt layer-norm kernel (section 5) |
| `--no-ccd` | off | do not fetch or place the chemical component dictionary (section 4) |
| `--ccd-dest DIR` | this checkout's `release_data/ccd_cache` | where the CCD goes |
| `--with-base` | off | also download the Protenix v1.0.0 base (1.5 GB) |

It places `nucleo_post_casp.pt`, `casp_fleet/{PDB-1,PDB-2,Distilled-1,Distilled-2,Distilled-3}.pt`,
`specialists/contact.pt` and `specialists/atom_template_contacts.pt`, and the chemical component dictionary in
`release_data/ccd_cache/` (section 4). The Protenix v1.0.0 base (`protenix_base_20250630_v1.0.0.pt`, ByteDance,
Apache 2.0), the start of training and the tutorial's base-model example, is mirrored unchanged on the model repository
and downloaded with `--with-base`; Nucleo inference does not need it. It is placed in `release_data/checkpoints/`, and
checked against its `SHA256SUMS` line whenever it is present. It also places the prebuilt layer-norm kernel,
`kernels/torch2.7.1_cu128/fast_layer_norm_cuda_v2.so`, in `nucleo/model/layer_norm/` (section 5). Which checkpoint to
run and how each loads: [checkpoints.md](checkpoints.md).

## 4. Chemical component dictionary

Ligands given as CCD codes (`CCD_<code>`) and the reference conformers of every residue come from the chemical
component dictionary (CCD). Nucleo uses the version Protenix distributes (`components.v20240608.cif` and its
`.rdkit_mol.pkl`, wwPDB data, CC0), mirrored unchanged on the Nucleo model repository. `scripts/fetch_weights.sh`
places both in `release_data/ccd_cache/` (section 3); to fetch only the CCD into an install that has the weights, rerun
it: files already in place and matching their digests are kept.

Without them the runners (`predict_rna.py`, `fleet_predict.py`, `inference_rna.py`, `train_rna.py`) stop at start-up,
before they read a checkpoint, with exit status 2 and a `[ccd]` message that lists the paths searched
([troubleshooting.md](troubleshooting.md), section 5.11).

`configs/configs_data.py` takes the first pair of files (the `.cif` and its `.rdkit_mol.pkl`) that exists, in this
order:

1. `$NUCLEO_DATA_ROOT/ccd_cache/components.cif`, then `components.v20240608.cif`, when that folder also holds
   `clusters-by-entity-40.txt` (the PDB entity clusters);
2. `release_data/ccd_cache/components.cif`, then `components.v20240608.cif`.

So a CCD under the data root is used only beside the cluster file; nothing else reads that file. To use the data
root's copy, add it:

```bash
wget -P "$NUCLEO_DATA_ROOT/ccd_cache" https://cdn.rcsb.org/resources/sequence/clusters/clusters-by-entity-40.txt
```

When step 1 does not apply, each command prints `Try to find the ccd cache data in the code directory for inference.`
on start-up: step 2 is being tried, not an error.

The loader also merges a supplement, `$NUCLEO_DATA_ROOT/ccd_cache/supplement_components_20261001.cif` and its
`.rdkit_mol.pkl`, for codes the main CCD lacks. `scripts/fetch_eval_data.sh` places it with the evaluation inputs: it
holds I7U, the ligand of the evaluation target 9m6dmono, which is newer than `components.v20240608.cif`, and the custom
ligand za1 of `release_data/custom_ccd/custom_ligands.tsv`.

## 5. The fused layer-norm kernel

The trunk uses a fused CUDA layer norm on GPUs of compute capability 8.x and 9.x (A100, H100, H200, L4). Nothing is
compiled at import. On the first layer norm of a GPU run, `nucleo/model/layer_norm/layer_norm.py`:

1. loads a prebuilt `fast_layer_norm_cuda_v2*.so` placed beside it, when there is one. `scripts/fetch_weights.sh` places
   the release's build there (section 3): torch 2.7.1 and CUDA 12.8 (the `nucleo` env), code for compute capability
   8.0 and 9.0, which runs on every 8.x and 9.x GPU, on Linux x86-64 with glibc 2.32 or newer;
2. else, or when the prebuilt file does not load in the env (another torch, CUDA or C library; the run logs
   `[layer_norm] prebuilt ... does not load (...)`), builds the kernel for the compute capability of the GPUs the
   process can use, into `$NUCLEO_KERNEL_CACHE/<torch>_<cuda>_sm<cc>/` (default `~/.cache/nucleo/kernels`), and reuses
   that build in later runs;
3. if that fails, uses the torch layer norm for the whole process and logs
   `[layers] fast_layer_norm kernel unavailable (...): using torch layer norm`.

The torch layer norm has the same parameters and runs the same model, more slowly.

- **A fresh build needs a full CUDA toolkit** of the env's CUDA version (`nvcc` and the CUDA runtime headers) and a
  C++ compiler (GCC 12 works). For the `nucleo` env (CUDA 12.8) that is a full CUDA 12 toolkit; on a host without
  one the run falls back to the torch layer norm.
- **GPUs outside 8.x / 9.x** (Blackwell, older GPUs) and CPU hosts use the torch layer norm with no build attempt:
  `[layers] no GPU of compute capability 8.x or 9.x: using torch layer norm`. A process that can see a mix of 8.x /
  9.x and newer GPUs uses the torch layer norm throughout.
- `export LAYERNORM_TYPE=openfold` selects the torch layer norm and skips the kernel.
- **A stale lock disables the kernel.** A build killed mid-way leaves `<build dir>/lock`, and later runs use the torch
  layer norm until you delete it. Delete it only when no build is running.

To build a prebuilt kernel yourself, for another torch or CUDA version or other compute capabilities, run
`scripts/build_layer_norm_kernel.sh` in the env that will load it, e.g.
`bash scripts/build_layer_norm_kernel.sh --torch 2.7.1 --cuda 12.8 --arch "8.0;9.0" --install`. It compiles
`fast_layer_norm_cuda_v2.so` with the release's compile flags, as the release's file was built, keeps the build paths
out of the binary, and prints the linked libraries, the GPU code and the sha256; `--install` copies the file beside
`layer_norm.py`, where step 1 loads it. It needs the toolkit of a fresh build (above) and stops when torch, its CUDA
version and `nvcc` disagree. `--dry-run` checks the env and prints the plan without building; `--help` lists the
other options (`--out`, `--cuda-home`, `--cudart-include`, `--cudart-lib`).

## 6. Optional tools

| Tool | Needed for | Set up |
|---|---|---|
| USalign 20241108 | TM-score in `benchmark/scoring`, the in-training `tmscore_casp`, the evals and the selection scripts | in `nucleo` / `nucleo_bw` (bioconda `usalign=20241201`, whose binary reports 20241108); `NUCLEO_USALIGN`, else `USalign` on `PATH` |
| OpenStructure 2.11.1 | lDDT in `benchmark/scoring` and the evals | `mamba env create -f benchmark/env/nucleo_ost.yml`, then `export NUCLEO_OST=$(mamba run -n nucleo_ost which ost)` |
| x3dna-dssr | base pairs of a structure in `scripts/rna_predict_select/` | `DSSR_BIN`; licensed (academic licence from x3dna.org), never bundled. Training and prediction do not need it |
| Phenix | `phenix.clashscore` in the relaxation statistics (`runner/postprocess.py`), `scripts/relax_qc/bundle_qc.py`, `arbitrate_relax.py`; without it `postprocess.py` uses an in-house clash count | `NUCLEO_PHENIX_ENV`: the Phenix setup script that puts it on `PATH`; never bundled |
| OpenMM + GAFF env | `scripts/relax_qc/holo_relax.py` (RNA-ligand complexes) | `mamba env create -f scripts/relax_qc/nucleo_openmm.yml` (OpenMM, openmmforcefields 0.15.1, openff-toolkit, RDKit, AmberTools, PDBFixer, gemmi, pinned to the published runs); `NUCLEO_OPENMM_ENV=nucleo_openmm` ([postprocessing.md](postprocessing.md), section 8) |
| wkhtmltopdf | the PDF of `scripts/review/build_expert_brief.py --pdf` | `mamba env create -f scripts/review/nucleo_htmlpdf.yml`; `NUCLEO_HTMLPDF_ENV` takes the env's prefix (the file's header shows how), not its name; the PDF is skipped when unset |
| RibonanzaNet-SS | `scripts/conditioning/rnet_pk.py` (pseudoknot contacts) | code in `tools/rnet-inference/` (or `NUCLEO_RNET_DIR`); weights from the author's Kaggle dataset (`tools/rnet-inference/README.md`), their folder in `NUCLEO_RNET_WEIGHTS`; CPU is enough |
| rMSA | `scripts/msa/rmsa_one.sh` (the RNA MSA of a new target) | `NUCLEO_RMSA_JOB` (your rMSA entry point), `NUCLEO_RMSA_CACHE` (a per-user output folder), `NUCLEO_CPU_QUEUE`; [inference.md](inference.md), section 3 |
| Protein MSAs | `scripts/msa/protein_msa_one.sh` | the public ColabFold server; no setup |
| MMseqs2 templates | `scripts/templates/mmseqs_one.py` and the other template builders | MMseqs2 is in both envs; [inference.md](inference.md), section 4 |

## 7. Smoke test

With `nucleo` active and the checkout installed:

1. CPU checks (about a minute):

   ```bash
   python tests/test_installation.py                                  # Python version and imports: "OK"
   LAYERNORM_TYPE=openfold python tests/test_template_hash_order.py   # data pipeline: "OK"
   (cd benchmark && python -c "from scoring import tools; print(tools.assert_environment())")
   ```

   `test_installation.py` skips, rather than fails, a missing package: check that its summary has no `skipped=`. The
   last line prints `('20241108', 'OpenStructure 2.11.1')`. The full scorer check is
   `cd benchmark && python -m scoring.score selftest` (a few minutes). `python -m pytest tests` runs the test suite.
   Tests that need a GPU, the data root or the CCD skip without them: those that need the data root or the CCD carry
   the `data` marker (`-m "not data"` leaves them out); those that need a GPU skip when they start.

2. One GPU prediction, the quickstart example (9OBM, Nucleo post-CASP, one seed of 5 samples):

   ```bash
   bash tutorial/scripts/run_tutorial.sh 01_monomer_9OBM msa_on_tpl_off
   ```

   It writes five structures and `top_5_by_plddt/manifest.tsv` under
   `tutorial/outputs/01_monomer_9OBM/msa_on_tpl_off/9OBM/`. The log must show `Checkpoint config: embedded: ...` and
   `Checkpoint load: missing=0, unexpected=0`. Compare the top-1 pLDDT (manifest row 1, column `plddt`) with the
   `msa_on_tpl_off` row of `tutorial/expected_output/01_monomer_9OBM/MANIFEST.md`; expect small differences.

Next: [inference.md](inference.md) to predict, [evaluation.md](evaluation.md) to score a checkpoint,
[training.md](training.md) to train.

## Rules and pitfalls

- **One env per GPU family.** Never run `nucleo_bw` on A100 / H100 / H200: a few predictions diverge there. Never run
  `nucleo` on B300: Triton and NVRTC abort at launch. On RTX PRO 6000, `nucleo` runs 1-GPU jobs only: its NCCL has no
  Blackwell code, so multi-GPU collectives fail. Source `nucleo_env.sh` rather than choosing by hand.
- **Do not widen the fused layer-norm capability check.** The kernel carries code for 8.x / 9.x only; on newer GPUs it
  imports and returns NaN coordinates without an error. On a new GPU type, check the `[layers]` log line and that the
  outputs are finite.
- **Keep one GPU type per comparison.** The same holds across triangle kernels
  ([troubleshooting.md](troubleshooting.md), sections 3 and 4).
- **Never stage job inputs or outputs in a node-local `/tmp`.** Use storage that the job and the submitting host both
  see.
- **USalign has two version strings, both correct.** The bioconda package is 20241201 and the binary reports
  20241108; the scorer refuses any other binary. Older USalign builds read TM-score much higher on short RNAs (tens of
  nucleotides), so never compare TM-scores across USalign versions.
- **Do not install OpenMM from conda-forge** into `nucleo` / `nucleo_bw`: it pulls numpy 2.x, which shadows the
  pinned numpy 1.26.4. OpenMM comes from pip in both env files, and `runner/postprocess.py` relaxes in the main env.
- **Do not `pip install -U` a cuEquivariance package** without pinning torch: the newest cuEquivariance pulls a newer
  torch.
- **Run concurrent DSSR calls in separate working directories.** DSSR writes scratch files into its working directory,
  and parallel runs in one directory overwrite each other's outputs.
