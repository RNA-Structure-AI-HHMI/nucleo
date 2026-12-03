# SPDX-FileCopyrightText: Copyright (c) 2026 Stanford University and Howard Hughes Medical Institute. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Source this in a job script (on the GPU host) to activate the Nucleo environment that matches the GPU:
#   A100 / H100 / H200 / L4 (compute capability < 10): nucleo     (CUDA 12.8 build)
#   B300 / RTX PRO 6000 (Blackwell, >= 10):            nucleo_bw  (CUDA 13.0 build; TRITON_PTXAS_PATH set on B300)
# CONDA_ENV set beforehand wins (e.g. to run nucleo on a 1-GPU RTX PRO 6000 job on purpose). Never run nucleo_bw on
# A100 / H100 / H200 (docs/install.md).
# Site setup: NUCLEO_ENV_SETUP (before nucleo) and NUCLEO_BW_ENV_SETUP (before nucleo_bw) hold a shell command that puts
# the matching CUDA toolkit and GCC 12 on the path, for a cluster that provides them as environment modules; unset,
# nothing runs.
# The job's first visible GPU (CUDA_VISIBLE_DEVICES: an index or a UUID); where nvidia-smi does not know that id (a
# device cgroup renumbers the GPUs), the first GPU it lists.
_dev=${CUDA_VISIBLE_DEVICES:-}; _dev=${_dev%%,*}
_nucleo_cap() { nvidia-smi "$@" --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | grep -m1 -E '^[0-9]+\.[0-9]+$' || true; }
_cap=""
if [ -n "$_dev" ]; then _cap=$(_nucleo_cap -i "$_dev"); fi
if [ -z "$_cap" ]; then _cap=$(_nucleo_cap); fi
_major=${_cap%%.*}
if [ -n "$_major" ] && [ "$_major" -ge 10 ] 2>/dev/null; then
  CONDA_ENV=${CONDA_ENV:-${NUCLEO_BW_ENV:-nucleo_bw}}; _setup=${NUCLEO_BW_ENV_SETUP:-}
  # Triton's bundled ptxas does not know sm_103a (B300); CUDA 13.0's does.
  [ "$_cap" = "10.3" ] && export TRITON_PTXAS_PATH=${TRITON_PTXAS_PATH:-/usr/local/cuda-13.0/bin/ptxas}
else
  CONDA_ENV=${CONDA_ENV:-${NUCLEO_INFER_ENV:-nucleo}}; _setup=${NUCLEO_ENV_SETUP:-}
fi
[ -n "$_setup" ] && eval "$_setup"
if command -v mamba >/dev/null 2>&1; then
  eval "$(mamba shell hook --shell bash)"; mamba activate "$CONDA_ENV"
else
  eval "$(conda shell.bash hook)"; conda activate "$CONDA_ENV"
fi
echo "[nucleo_env] GPU capability ${_cap:-unknown}: env $CONDA_ENV${_setup:+, setup: $_setup}${TRITON_PTXAS_PATH:+, TRITON_PTXAS_PATH=$TRITON_PTXAS_PATH}"
unset _cap _major _setup _dev; unset -f _nucleo_cap
