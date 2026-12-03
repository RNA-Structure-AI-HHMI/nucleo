# 07: Training and evaluation launchers

> LSF only. These launchers submit with `bsub` and expect the `nucleo` env and the training data under
> `$NUCLEO_DATA_ROOT` ([docs/datasets.md](../docs/datasets.md), section 1). Set `#BSUB -P` and `-q` in your copy for
> your cluster ([docs/lsf.md](../docs/lsf.md)). Chapters 01-06 (prediction) need no scheduler.

## Pick a launcher

| You want to | Use |
|---|---|
| Check a launcher works before a long run (about 2.5 h, 1 GPU) | [`launchers/smoke_test.sh`](launchers/smoke_test.sh) |
| Train from the Protenix weights (8 GPUs, up to a week) | [`launchers/train_from_protenix.sh`](launchers/train_from_protenix.sh) |
| Train the confidence heads on the frozen trunk of a chosen step | [`launchers/confidence_stage.sh`](launchers/confidence_stage.sh) |
| Continue a Nucleo checkpoint on new data or with a new module | [`launchers/finetune_from_nucleo.sh`](launchers/finetune_from_nucleo.sh) |
| Fit one checkpoint to one motif (inference-time training) | [`launchers/itt_train.sh`](launchers/itt_train.sh) |
| Score a checkpoint of your training run on the validation sets | [`launchers/eval_checkpoint.sh`](launchers/eval_checkpoint.sh) |
| Train on several nodes | [`launchers/multinode_torchrun.sh`](launchers/multinode_torchrun.sh) around any training launcher |

Each launcher is a template: copy it, fill the `CONFIG` block, keep the rest. Required values are `${VAR:?}`
placeholders, so an unedited copy stops with a message instead of running the wrong thing.

## Launch a training run

1. Copy the launcher:
   `mkdir -p lsf/myrun && cp tutorial/launchers/train_from_protenix.sh lsf/myrun/`
2. Set `#BSUB -P` and `-q`, and edit its `CONFIG` block.
3. Read the exact options it will run:
   `PRINT_OPTIONS=1 EXP=myrun RUN_NAME=v1 bash lsf/myrun/train_from_protenix.sh`
4. Smoke-test it on 1 GPU:
   `mkdir -p output/smoke && LAUNCHER=lsf/myrun/train_from_protenix.sh EXP=myrun RUN_NAME=v1 bsub -P <your_project> -W 4:00 -q <gpu_queue> < tutorial/launchers/smoke_test.sh`
   (about 2.5 h on an A100; `-P` and `-q` replace the launcher's placeholder `#BSUB` lines)
5. Launch:
   `mkdir -p output && EXP=myrun RUN_NAME=v1 bsub < lsf/myrun/train_from_protenix.sh`
   The launchers log to wandb (`--use_wandb true`, your login's default entity unless `--wandb_entity <yours>` is
   given): add `--use_wandb false` to the copy's options to run without wandb (the smoke test runs without wandb).

The smoke test passes when the loss is finite, every eval set reports at steps 0 / 149 / 299, and `overlap_check.tsv`
lists only overlaps you expected.

## The recipe the launchers carry

The default training recipe, the one behind Nucleo post-CASP and the repository's training defaults
([docs/training.md](../docs/training.md), section 4). The launchers state every flag.

| Setting | Value |
|---|---|
| Init | `protenix_base_20250630_v1.0.0.pt`, weights only; the template embedder starts fresh |
| Batch | 32 structures per optimizer step (one node: 8 GPUs x accumulation 4; two nodes: x 2) |
| LR | 1.8e-3, x0.95 every 10k steps, 1,000 warmup steps |
| EMA | 0.999 per optimizer step |
| Crop | 512 tokens |
| Training data | `train_pdb` 70 / `distill_zwd` 8 / `distill_rfam` 9 / `distill_openknot_r9` 8 / `distill_openknotbench` 5 / `distill_ribonanza2` 20 |
| Confidence | PAE head trained jointly (`alpha_pae 1`); the joint run trains pLDDT / PDE / resolved at weight 1e-4; a confidence stage on the frozen trunk follows (`confidence_stage.sh`; [docs/training.md](../docs/training.md), section 9) |
| Eval / checkpoint | every 500 steps, raw and EMA weights |
| Validation | `eval_external`, and `eval_internal` where its data are present |
| Checkpoint choice | in-training `tmscore_casp`, then confirm with the 15-seed cell ([docs/training.md](../docs/training.md), section 8) |

The training cells are cleaned copies, not released yet ([docs/data.md](../docs/data.md)). To predict with,
evaluate or fine-tune a released checkpoint, read [docs/checkpoints.md](../docs/checkpoints.md).

## Gotchas

Each one also sits next to its flag in the launchers.

1. **`--model_name` selects the architecture.** Keep `protenix_base_default_v1.0.0`; the weights come from the
   checkpoint flags. Eval and prediction must repeat the training run's `--model.*` flags exactly, or you run a
   different model without an error.
2. **Conditioning defaults are on** in `configs_data.py` (MSA, templates, chemical mapping). State every one you
   want, and turn off what an ablation does not test.
3. **EMA decays per optimizer step.** Changing the batch changes the EMA window in structures: 0.999 at batch 32
   averages 4x more structures than at batch 8. To match a batch-8 run at batch 32, use 0.999^4.
4. **Every run writes `overlap_check.tsv`**, the validation targets whose PDB id or RNA chain sequence a training cell
   holds (`data.overlap_check`, default `warn`).
5. **GPU types.** H100 / H200 / A100 run `nucleo`; B300 and RTX PRO 6000 run `nucleo_bw`, which the launchers pick from
   the GPU (`launchers/nucleo_env.sh`). Never write files the job reads under `/tmp` (compute nodes cannot see it).
   Compare numbers only within one GPU type.

## Evaluate a checkpoint

One job is one seed. The reported cell is 15 seeds (101-115) x 5 samples:

```bash
C=output/<exp>/<run>/<run>_<date>/checkpoints
for s in $(seq 101 115); do
  CKPT_DIR=$C STEP=14499 SEED=$s EXP=my_eval bsub -P <your_project> -q <gpu_queue> < tutorial/launchers/eval_checkpoint.sh
done
```

`-P` and `-q` replace the launcher's `#BSUB` lines (a placeholder project and an example queue).

- Per-sample JSONs carry `tmscore_casp` (the benchmark's own TM).
- For lDDT or any number you will quote, score the CIFs with `benchmark/scoring`:
  `cd benchmark && python -m scoring.score pair --model <pred.cif> --reference <gt>`; the best-of-5 script of
  [docs/evaluation.md](../docs/evaluation.md), section 6, scores the whole cell.
- The sets are defined in `configs/configs_data.py` ([docs/evaluation.md](../docs/evaluation.md), section 2). For the
  release checkpoints and the paper's numbers, use the evals harness ([docs/evaluation.md](../docs/evaluation.md),
  section 5).
