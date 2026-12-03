# 02_protein_complex_9RVP: expected output

Measured on one NVIDIA H200 (driver 615.71.09), nucleo env (torch 2.7.1, CUDA 12.8), cuEquivariance 0.9.1 triangle kernels and the prebuilt layer-norm kernel.

Checkpoint `nucleo_post_casp` (the tutorial default), seed 101, 5 samples, `bash tutorial/scripts/run_tutorial.sh`;
the wall time includes loading the checkpoint. Scores against `groundtruth.cif` with `benchmark/scoring`;
"top-1" = the highest-pLDDT prediction. Your numbers will differ: diffusion sampling is not
bit-reproducible across runs or GPU types (README of this folder).

| Variant | Top-1 pLDDT | Top-1 TM-score | Top-1 lDDT | Best TM of 5 | Wall time |
|---|---|---|---|---|---|
| `msa_off_tpl_off` | 47.6 | 0.358 | 0.673 | 0.374 | 2 min 2 s |
| `msa_on_tpl_off` | 45.9 | 0.377 | 0.672 | 0.381 | 1 min 37 s |
| `msa_off_tpl_on` | 47.2 | 0.366 | 0.674 | 0.391 | 1 min 37 s |
| `msa_on_tpl_on` | 46.1 | 0.371 | 0.653 | 0.387 | 1 min 34 s |
