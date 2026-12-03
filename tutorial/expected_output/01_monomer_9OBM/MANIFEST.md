# 01_monomer_9OBM: expected output

Measured on one NVIDIA H200 (driver 615.71.09), nucleo env (torch 2.7.1, CUDA 12.8), cuEquivariance 0.9.1 triangle kernels and the prebuilt layer-norm kernel.

Checkpoint `nucleo_post_casp` (the tutorial default), seed 101, 5 samples, `bash tutorial/scripts/run_tutorial.sh`;
the wall time includes loading the checkpoint. Scores against `groundtruth.cif` with `benchmark/scoring`;
"top-1" = the highest-pLDDT prediction. Your numbers will differ: diffusion sampling is not
bit-reproducible across runs or GPU types (README of this folder).

| Variant | Top-1 pLDDT | Top-1 TM-score | Top-1 lDDT | Best TM of 5 | Wall time |
|---|---|---|---|---|---|
| `msa_off_tpl_off` | 83.7 | 0.534 | 0.843 | 0.562 | 2 min 1 s |
| `msa_on_tpl_off` | 85.6 | 0.536 | 0.839 | 0.553 | 1 min 31 s |
| `msa_off_tpl_on` | 83.9 | 0.525 | 0.839 | 0.561 | 1 min 33 s |
| `msa_on_tpl_on` | 85.5 | 0.536 | 0.839 | 0.553 | 1 min 30 s |
