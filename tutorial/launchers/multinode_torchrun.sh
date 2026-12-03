#!/bin/bash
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

#BSUB -gpu "num=8"
#BSUB -W 168:00
#BSUB -J nucleo_multinode
#BSUB -P <your_project>
#BSUB -o output/lsf_multinode_%J.out
#BSUB -e output/lsf_multinode_%J.err
# =====================================================================================================================
# MULTI-NODE TRAINING: run any training launcher's options on N whole nodes x 8 GPUs (one torchrun per node).
# NUMA binding and 100 MB DDP buckets are the defaults here / in configs_base.py.
#
# Use (queue, -app and -n on the command line; -gpu "num=8" above is per host), from the repo root after mkdir -p output:
#   H200 / H100: LAUNCHER=<launcher> EXP=... RUN_NAME=... bsub -q gpu_h200_parallel -app parallel-96 -n $((96 * NODES)) < tutorial/launchers/multinode_torchrun.sh
#   B300:        LAUNCHER=... EXP=... RUN_NAME=... bsub -q gpu_b300_parallel -app parallel-96 -n $((96 * NODES)) < tutorial/launchers/multinode_torchrun.sh
#   RTX6000:     LAUNCHER=... EXP=... RUN_NAME=... bsub -q gpu_rtx6000_parallel -app parallel-128 -n $((128 * NODES)) < tutorial/launchers/multinode_torchrun.sh
#                (untested; 128-slot nodes)
#   Queue and application profile names are those of the cluster these launchers were written on; use your own.
#   The env follows the GPU (nucleo_env.sh: nucleo_bw on B300 / RTX6000, else nucleo; CONDA_ENV overrides).
#   The launcher must support PRINT_OPTIONS=1 (all tutorial launchers do); pass every env var it requires.
#   Smoke-test the launcher first (smoke_test.sh).
#
# GOTCHAS
# - Global batch = nodes x 8 GPUs x ACCUM (the launcher's iters_to_accumulate); keep 32: ACCUM=2 on 2 nodes. A bigger
#   batch is a NEW run, not a resume: rescale lr and decay_every_n_steps, and the EMA decay, which acts per OPTIMIZER step.
# - Tested on 2 nodes: H200, B300 with nucleo_bw (pass --diffusion_chunk_size None) and RTX PRO 6000 with nucleo_bw.
#   Never nucleo_bw on A100 / H100 / H200, never nucleo on B300 or multi-GPU RTX PRO 6000.
# - The rendezvous is static on the first host (port 29500 + jobid % 2000). One worker per host via blaunch.
# - Each node writes its own log: output/<EXP>/<RUN_NAME>/multinode_logs/train_<host>.log. Rank 0's log is the
#   one with the step lines; the LSF .out only has the launcher's own lines.
# - LSF reads this file when the job STARTS: do not edit it while a submission is pending.
# =====================================================================================================================
set -u
LAUNCHER=${LAUNCHER:?set LAUNCHER=<path of the training launcher>}
EXP=${EXP:?set EXP=<YYYYMMDD>_<experiment name>}
RUN_NAME=${RUN_NAME:?set RUN_NAME=<run name>}
GPUS=${GPUS:-8}
NUMA_BIND=${NUMA_BIND:-1}
WORK_DIR=$(git rev-parse --show-toplevel 2>/dev/null || pwd)
cd "$WORK_DIR"

options=$(PRINT_OPTIONS=1 bash "$LAUNCHER" | tail -1)
[ -n "$options" ] || { echo "$LAUNCHER printed no options (does it support PRINT_OPTIONS=1?)"; exit 1; }
if [ -n "${PRINT_OPTIONS:-}" ]; then echo "$options"; exit 0; fi

: "${NUCLEO_DATA_ROOT:?set NUCLEO_DATA_ROOT to the data root (docs/datasets.md, section 1)}"
source "$WORK_DIR/tutorial/launchers/nucleo_env.sh"   # nucleo, or nucleo_bw on B300 / RTX PRO 6000 (all hosts are one type)
HOSTS=($(awk '{print $1}' $LSB_DJOB_HOSTFILE | uniq))
NUM_NODES=${#HOSTS[@]}
MASTER_ADDR=$(getent ahostsv4 ${HOSTS[0]} | awk 'NR==1{print $1}')
MASTER_PORT=$((29500 + LSB_JOBID % 2000))
LOGD=$WORK_DIR/output/$EXP/$RUN_NAME/multinode_logs
mkdir -p "$LOGD" "$WORK_DIR/output/$EXP/results"

export PYTHONPATH="${PYTHONPATH:-}:$WORK_DIR"
PYTHONHASHSEED=0 python scripts/preflight_cells.py $options || { echo "PREFLIGHT FAILED: not launching"; exit 1; }
{ echo "head_sha: $(git rev-parse HEAD)"; echo "branch: $(git rev-parse --abbrev-ref HEAD)"
  echo "launched: $(date -u +%Y-%m-%dT%H:%M:%SZ)"; echo "launcher: $LAUNCHER via multinode_torchrun.sh"
  echo "hosts: ${HOSTS[*]} ($NUM_NODES x $GPUS GPUs) env $CONDA_ENV numa $NUMA_BIND"
  echo "options: $options"; git status --porcelain; git diff HEAD; } \
  > "$WORK_DIR/output/$EXP/results/${RUN_NAME}_${LSB_JOBID:-local}.gitstate.txt"

# Per-node environment and worker; NCCL: InfiniBand with GPUDirect RDMA (NVLS inside the node is NCCL's default).
# Each node sources nucleo_env.sh with this host's choice of env and the site setup commands.
cat > $LOGD/env_${LSB_JOBID}.sh <<ENV
$(declare -p CONDA_ENV NUCLEO_ENV_SETUP NUCLEO_BW_ENV_SETUP 2>/dev/null)
source $WORK_DIR/tutorial/launchers/nucleo_env.sh
cd $WORK_DIR
export PYTHONPATH=${PYTHONPATH} NUCLEO_DATA_ROOT=$NUCLEO_DATA_ROOT PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MASTER_ADDR=$MASTER_ADDR MASTER_PORT=$MASTER_PORT GPUS=$GPUS NUMA_BIND=$NUMA_BIND OMP_NUM_THREADS=1
export NCCL_IB_DISABLE=0 NCCL_NET_GDR_LEVEL=SYS NCCL_SOCKET_IFNAME=^docker,lo TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG=WARN
${TRITON_PTXAS_PATH:+export TRITON_PTXAS_PATH=$TRITON_PTXAS_PATH}
${EXTRA_ENV:-}
ENV
cat > $LOGD/worker_${LSB_JOBID}.sh <<'WRK'
#!/bin/bash
NODE_RANK=$1; NUM_NODES=$2; ENVF=$3; LOGD=$4; shift 4
source $ENVF
H=$(hostname -s)
if [ "$NUMA_BIND" = 1 ]; then RUNNER="--no-python ./tutorial/launchers/numa_exec.sh ./runner/train_rna.py"; else RUNNER="./runner/train_rna.py"; fi
PYTHONHASHSEED=0 torchrun --nproc_per_node=$GPUS --nnodes=$NUM_NODES --node_rank=$NODE_RANK --master_addr=$MASTER_ADDR \
  --master_port=$MASTER_PORT $RUNNER "$@" > $LOGD/train_${H}.log 2>&1
rc=$?
echo "node_rank $NODE_RANK host $H exit $rc $(date -Is)"
exit $rc
WRK
echo "Job $LSB_JOBID: $NUM_NODES nodes (${HOSTS[*]}), master $MASTER_ADDR:$MASTER_PORT, logs $LOGD, $(date)"
eval "set -- $(python3 -c 'import shlex,sys; print(" ".join(shlex.quote(x) for x in shlex.split(sys.argv[1])))' "$options")"
for i in "${!HOSTS[@]}"; do
  blaunch -z "${HOSTS[$i]}" bash $LOGD/worker_${LSB_JOBID}.sh $i $NUM_NODES $LOGD/env_${LSB_JOBID}.sh $LOGD "$@" &
  PIDS+=($!)
done
rc=0
for p in "${PIDS[@]}"; do wait "$p" || rc=$?; done   # any node's failure fails the job
echo "Finished with exit code $rc at $(date)"
exit $rc
