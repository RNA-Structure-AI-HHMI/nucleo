# 04: Troubleshooting

Find your symptom, apply the fix. The full list of messages and fixes: [docs/troubleshooting.md](../docs/troubleshooting.md).

## "CCD files missing; nothing was run"

Symptom: `run_tutorial.sh` stops within seconds with `[ccd] predict_rna.py: chemical component dictionary (CCD) files
missing; nothing was run.`, the files it looked for and the folders it searched, and exits 2.

The runners need the chemical component dictionary before they load a checkpoint. Download it into
`release_data/ccd_cache/` ([docs/install.md](../docs/install.md), section 4):

```bash
mkdir -p release_data/ccd_cache
wget -P release_data/ccd_cache https://af3-dev.tos-cn-beijing.volces.com/release_data/components.v20240608.cif
wget -P release_data/ccd_cache https://af3-dev.tos-cn-beijing.volces.com/release_data/components.v20240608.cif.rdkit_mol.pkl
```

`run_tutorial.sh` exits with `predict_rna.py`'s status when that fails, and with 1 when the run wrote no structure (it
prints this run's `ERR/` files); 0 means at least one structure was written.

## Which GPU

| GPU | Memory | Use it for |
|---|---|---|
| H200, H100, A100 | 141 / 80 / 80 GB | anything, including 8-GPU training |
| L4 | 22 GB | inference up to about 1,000 tokens (larger untested) |
| RTX PRO 6000 | 96 GB | inference and training, 1-8 GPUs and multi-node, with the env `nucleo_bw` |
| B300 | 268 GB | inference and training, 8 GPUs and multi-node, with `nucleo_bw` |

- B300 and RTX PRO 6000 are Blackwell GPUs: use the env `nucleo_bw` (`environment-bw.yml`; the tutorial launchers
  pick it from the GPU through `launchers/nucleo_env.sh`). `nucleo` aborts on B300 and cannot all-reduce on RTX PRO
  6000. Never use `nucleo_bw` on A100 / H100 / H200.
- The Blackwell cards need the plain torch layer norm; the code picks it on them by itself.
- Compare numbers only within one GPU type.
- Tutorial examples 1-4 fit on an L4 (example 5, 32 nt, was not run there).

## Out of memory

Symptom: `[OOM ERROR] Skipping sample ...` in the log (`inference_rna.py`), or `CUDA out of memory` in
`<dump_dir>/ERR/<name>.txt` (`predict_rna.py`).

1. Move the target to a bigger GPU (H100 / H200 / RTX PRO 6000). On an L4, the largest evaluation target predicts but
   its in-loop metrics run out of memory and are skipped; score its CIFs with `benchmark/scoring`.
2. `run_tutorial.sh` sets these (the launchers set the first only); add them if you write your own:
   ```bash
   export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
   export NUCLEO_FORCE_TORCH_TRIMUL_N=4096
   export NUCLEO_EMPTY_CACHE_BETWEEN_BLOCKS=1
   ```
3. Run the diffusion samples one at a time: `--infer_setting.sample_diffusion_chunk_size 1`.
4. Last resort: `--triangle_attention torch --triangle_multiplicative torch` (slower, different memory profile).

`inference_rna.py` skips a sample that runs out of memory and continues with the next one. `predict_rna.py` writes
every per-target error to `ERR/` and continues.

## "MSA query/size mismatch for polyribonucleotide"

The query in the a3m file is not the chain's sequence.

- **Homodimer:** give the MSA on a single entry with `"count": 2`, or the same a3m on each of two entries.
- **Heterodimer:** each chain gets its own MSA. Never share one a3m across two different sequences.

The key is `rnaSequence.unpairedMsaPath`. A JSON that uses `rnaSequence.msa.precomputed_msa_dir` runs without its
MSA.

## Templates

- **`template_chain_mapping` maps query -> template.** Swapped, the model sees a permuted template and often
  collapses. `template_csv_files` avoids the question: its keys are always the query chain letters.
- **`template_gate: "eval"` gives no template at all:** the CSV has no per-slot identity columns (a JohnTBM CSV, such
  as the examples' `template_<chain>.templates.csv`), or no hit passes the gate (the examples' MMseqs2 CSVs, whose hit
  tables are empty). Use the gate only with MMseqs2-format CSVs (chapter 02).
- **Predictions get worse with templates:** a template can encode the wrong state. Run MSA-only, template-only and
  both, and compare them before choosing; judge a template by the structures, not by pLDDT, which a template raises
  ([docs/conditioning.md](../docs/conditioning.md), "Rules and pitfalls").

## Wrong model, no error

- **A checkpoint without its config:** a release file carries its config, so load it by its stem and directory
  (`--load_checkpoint_dir release_data/checkpoints --model_name nucleo_post_casp`). A checkpoint of your own training
  run carries none and runs on the repo defaults with a `WARNING: checkpoint ... carries no config`; pass
  `--ckpt_config <profile>` ([docs/checkpoints.md](../docs/checkpoints.md), section 4).
- **`a release file must load exactly`:** a flag changed the architecture the file's config pins (for example
  `--model.template_embedder.n_blocks`). Drop the flag.
- **A refused flag** (`conflicts with the checkpoint's ...`): the command line contradicts an architecture key of the
  checkpoint's config. Drop the flag rather than passing `--override_ckpt_config true`.

## Scoring your predictions

Score with `benchmark/scoring`:

```bash
cd benchmark && python -m scoring.score pair --model <pred.cif> --reference ../tutorial/examples/01_monomer_9OBM/groundtruth.cif
```

Do not use a bare `USalign` call for numbers you will quote: its defaults score only the first chain, and versions
differ on RNAs under about 50 nt.
