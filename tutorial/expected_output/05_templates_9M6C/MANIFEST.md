# 05_templates_9M6C: expected output

Measured on one NVIDIA H200 (driver 615.71.09), nucleo env (torch 2.7.1, CUDA 12.8), cuEquivariance 0.9.1 triangle kernels and the prebuilt layer-norm kernel.

Checkpoint `nucleo_post_casp` (the tutorial default), seed 101, 5 samples, `bash tutorial/scripts/run_tutorial.sh`;
the wall time includes loading the checkpoint. Scores against `groundtruth.cif` with `benchmark/scoring`;
"top-1" = the highest-pLDDT prediction. Your numbers will differ: diffusion sampling is not
bit-reproducible across runs or GPU types (README of this folder).

| Variant | Top-1 pLDDT | Top-1 TM-score | Top-1 lDDT | Best TM of 5 | Wall time |
|---|---|---|---|---|---|
| `msa_off_tpl_off` | 87.1 | 0.434 | 0.757 | 0.468 | 2 min 0 s |
| `msa_on_tpl_off` | 87.1 | 0.435 | 0.757 | 0.457 | 1 min 31 s |
| `msa_off_tpl_on` | 92.6 | 0.547 | 0.897 | 0.635 | 1 min 36 s |
| `msa_on_tpl_on` | 92.6 | 0.542 | 0.897 | 0.636 | 1 min 31 s |
