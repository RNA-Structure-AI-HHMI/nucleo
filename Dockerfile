# Nucleo inference image: runner/predict_rna.py and fleet_predict.py on an NVIDIA GPU (compute capability below 10).
#
# Build, from the repository root:
#   docker build -t nucleo .
# Place the weights as files, not links (a link's target outside the mount is missing in the container), before the
# build, so the prebuilt layer-norm kernel it places in nucleo/model/layer_norm/ enters the image:
#   bash scripts/fetch_weights.sh            (a download places files; with --source DIR, add --copy)
# Run the quickstart (README.md) with the weights and the CCD mounted from the checkout:
#   docker run --rm --gpus all \
#     -v "$PWD/release_data/checkpoints":/app/release_data/checkpoints:ro \
#     -v "$PWD/release_data/ccd_cache":/app/release_data/ccd_cache:ro \
#     -v "$PWD/output":/app/output \
#     nucleo python runner/predict_rna.py --use_wandb False \
#       --input_json_path tutorial/examples/01_monomer_9OBM/input_msa_on_tpl_off.json \
#       --dump_dir output/quickstart --load_checkpoint_dir release_data/checkpoints --model_name nucleo_post_casp \
#       --seeds 101 --sample_diffusion.N_sample 5 --ranking.top_n 5 --ranking.rank_by plddt
#
# The image holds no weights, sidecars or CCD: scripts/fetch_weights.sh and README.md ("Install") put them in
# the checkout, and the two mounts above bring them in.
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# A compiler and ninja for the fused layer-norm kernel, built on first GPU use
RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential ninja-build && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# torch, torchvision and torchaudio 2.7.1 for CUDA 12.8 come with the base image
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md LICENSE LICENSE-PROTENIX NOTICE fleet_predict.py ./
COPY nucleo nucleo
COPY configs configs
COPY runner runner
COPY scripts scripts
COPY benchmark/scoring benchmark/scoring
COPY fleet_specs fleet_specs
COPY release_data/custom_ccd release_data/custom_ccd
COPY tutorial/examples tutorial/examples
RUN pip install --no-cache-dir --no-deps -e .
