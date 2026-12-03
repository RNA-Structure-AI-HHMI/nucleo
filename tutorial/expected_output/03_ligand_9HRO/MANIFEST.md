# 03_ligand_9HRO: expected output

Measured on one NVIDIA H200 (driver 615.71.09), nucleo env (torch 2.7.1, CUDA 12.8), cuEquivariance 0.9.1 triangle kernels and the prebuilt layer-norm kernel.

Checkpoint `nucleo_post_casp` (the tutorial default), seed 101, 5 samples, `bash tutorial/scripts/run_tutorial.sh`;
the wall time includes loading the checkpoint. Scores against `groundtruth.cif` with `benchmark/scoring`;
"top-1" = the highest-pLDDT prediction. Your numbers will differ: diffusion sampling is not
bit-reproducible across runs or GPU types (README of this folder).

| Variant | Top-1 pLDDT | Top-1 TM-score | Top-1 lDDT | Best TM of 5 | Wall time |
|---|---|---|---|---|---|
| `msa_off_tpl_off` | 81.2 | 0.270 | 0.671 | 0.293 | 2 min 4 s |
| `msa_on_tpl_off` | 79.8 | 0.237 | 0.661 | 0.262 | 1 min 37 s |
| `msa_off_tpl_on` | 83.4 | 0.239 | 0.674 | 0.292 | 1 min 35 s |
| `msa_on_tpl_on` | 79.6 | 0.237 | 0.661 | 0.262 | 1 min 35 s |
