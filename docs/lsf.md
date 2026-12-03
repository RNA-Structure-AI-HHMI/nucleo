# Running on an LSF cluster

The training and evaluation launchers, the MSA scripts, the evals harness, `blind_eval/` and the Agentic Folding
benchmark harness submit LSF jobs (`bsub`, `blaunch`, `LSB_*` variables). This page lists what each one needs from your
site. Prediction itself (`predict_rna.py`, `fleet_predict.py`) runs on any GPU host and needs no scheduler.

## 1. What to set for your site

| Setting | Where | What |
|---|---|---|
| project | `#BSUB -P <your_project>` in each launcher; `NUCLEO_LSF_PROJECT` for the scripts that build their own `bsub` line | the account a job is charged to; unset, no `-P` flag |
| GPU queue | `#BSUB -q` in each launcher (the files name the queues of the cluster they were written on); `NUCLEO_GPU_QUEUE` (`blind_eval/`, the evals harness) | a queue with the GPU type the job needs |
| CPU queue | `NUCLEO_CPU_QUEUE` (rMSA, `blind_eval/` searches and scoring, the evals harness's scoring arrays, the agentic harness) | a CPU queue |
| GPU name | `NUCLEO_LSF_GPU_NAME` (optional, the evals harness) | what `nvidia-smi` reports on that GPU queue, for the harness's GPU census |
| CUDA and GCC | `NUCLEO_ENV_SETUP` (before `nucleo`), `NUCLEO_BW_ENV_SETUP` (before `nucleo_bw`), read by `tutorial/launchers/nucleo_env.sh` | the shell command that puts the matching CUDA toolkit and GCC 12 on the path, for a cluster that provides them as environment modules; unset, nothing runs |

Jobs inherit the submitting shell's environment: export `NUCLEO_DATA_ROOT`, the scorer binaries and the variables
above before you submit, and activate the env there or in the job through `nucleo_env.sh`.

## 2. The launchers

`tutorial/launchers/` holds one template per job type. Copy one into a folder of your own (for example
`lsf/<YYYYMMDD>_<name>/`), set `#BSUB -P` and `-q`, edit its `CONFIG` block and keep the rest. Required values are
`${VAR:?}` placeholders, so an unedited copy stops with a message instead of running the wrong thing. Each one prints
its option string with `PRINT_OPTIONS=1` and sources `nucleo_env.sh` on the GPU host.

| Launcher | Job | GPUs |
|---|---|---|
| `smoke_test.sh` | another launcher's exact options at toy scale (crop 256, 300 steps) | 1 |
| `train_from_protenix.sh` | the network stage of the default recipe, from the Protenix v1.0.0 weights | 8, up to a week |
| `finetune_from_nucleo.sh` | continue a Nucleo checkpoint on new data or with a new module | 8 |
| `confidence_stage.sh` | the confidence heads on the frozen trunk of a chosen step | 8 |
| `itt_train.sh` | inference-time training on one motif | 1 |
| `eval_checkpoint.sh` | one seed of a training checkpoint on the validation sets ([evaluation.md](evaluation.md), section 6) | 1 |
| `multinode_torchrun.sh` | any training launcher's options on N whole nodes (`blaunch` + `torchrun`, one worker per host) | 8 per node |

Training recipes, the confidence stage and inference-time training: [training.md](training.md). Every training
launcher runs `scripts/preflight_cells.py` on its own option string first and stops if it fails.

**Multi-node.** `multinode_torchrun.sh` takes the queue, the application profile and `-n` on the command line (`-gpu
"num=8"` in its header is per host). Keep the global batch at 32 (nodes x 8 GPUs x `ACCUM`: `ACCUM=2` on 2 nodes). The
rendezvous is static on the first host (port 29500 + job id % 2000). `numa_exec.sh` binds each rank to the CPU socket
and memory of its GPU, from sysfs; a GPU whose NUMA node is unknown, or outside the job's CPU set, runs unbound. Each
node writes its own log, `output/<EXP>/<RUN_NAME>/multinode_logs/train_<host>.log`; rank 0's has the step lines.

## 3. Scripts that submit their own jobs

| Script | Submits | Reads |
|---|---|---|
| `scripts/msa/rmsa_one.sh` | one rMSA CPU job per sequence (16 cores, 32 above 1,000 nt) | `NUCLEO_RMSA_JOB`, `NUCLEO_RMSA_CACHE`, `NUCLEO_CPU_QUEUE`, `NUCLEO_LSF_PROJECT` |
| `scripts/msa/protein_msa_one.sh` | nothing (the public ColabFold server) | |
| `benchmark/scoring` `batch` | runs as an LSF array element (`LSB_JOBINDEX`) or over a list | |
| `python -m evals run ... --executor lsf` | one GPU array per eval part, one CPU array for scoring | `NUCLEO_GPU_QUEUE`, `NUCLEO_CPU_QUEUE`, `NUCLEO_LSF_GPU_NAME`, `NUCLEO_LSF_PROJECT`; `--queue` picks another GPU queue |
| `blind_eval/` | template searches, rMSA, prediction and scoring jobs | `NUCLEO_GPU_QUEUE`, `NUCLEO_CPU_QUEUE`, `NUCLEO_LSF_PROJECT` ([blind_eval/README.md](../blind_eval/README.md)) |
| `agentic/benchmark/harness/` | one CPU job per agent session | `agentic/benchmark/harness/harness.env` (queues, project, the GPU factors of its usage accounting) |

The evals harness also runs without a scheduler: `--executor local` runs every task in order on this host's GPU
([evaluation.md](evaluation.md), section 5).

## 4. GPU types

| GPU | Env | Memory | Notes |
|---|---|---|---|
| A100, H100 | `nucleo` | 80 GB | every validation target; above 4,096 tokens the trunk runs on the in-place torch path and takes hours |
| H200 | `nucleo` | 141 GB | first choice above 4,096 tokens |
| L4 | `nucleo` | 22 GB | inference up to about 1,000 tokens |
| RTX PRO 6000 | `nucleo_bw` | 96 GB | inference and training, 1-8 GPUs and multi-node; `nucleo` runs 1-GPU jobs only |
| B300 | `nucleo_bw` (with `TRITON_PTXAS_PATH`) | 268 GB | inference and training, 8 GPUs and multi-node; train with `--diffusion_chunk_size None` |

`nucleo_env.sh` picks the env from the GPU's compute capability ([install.md](install.md), section 1). Never run
`nucleo_bw` on A100 / H100 / H200, and compare numbers only within one GPU type
([troubleshooting.md](troubleshooting.md), section 4).

## Rules and pitfalls

- **Submit from the repository root after `mkdir -p output`.** The launchers' `#BSUB -o` / `-e` logs go there, and LSF
  does not create the folder.
- **Put comma-separated values in the job command, not in `bsub -env`.** `-env` splits on commas, so `--seeds
  101,102,103` passed through it breaks; never `eval` a `bsub` line.
- **Never stage job inputs or outputs in `/tmp`.** It is local to each node; use storage that every node sees.
- **Do not edit a launcher while its submission is pending.** LSF reads the file when the job starts.
- **No compute on login nodes,** including `mamba env create`, tests and scoring: use an interactive or batch job.
- **A bigger batch is a new run, not a resume.** Rescale the learning rate, `decay_every_n_steps` and the EMA decay,
  which acts per optimizer step ([training.md](training.md)).
