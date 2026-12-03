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

# torchrun --no-python target: bind each rank's process (and its data-loader children) to the CPU socket and memory of
# its GPU, then run python with the args.
# Usage: torchrun --nproc_per_node=8 ... --no-python ./tutorial/launchers/numa_exec.sh ./runner/train_rna.py ...
# The GPU's NUMA node comes from sysfs; unknown (-1) or a node outside the job's CPU set runs unbound.
IFS=, read -ra VIS <<< "${CUDA_VISIBLE_DEVICES:-}"
GPU=${VIS[$LOCAL_RANK]:-$LOCAL_RANK}
BUS=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i "$GPU" | tr 'A-F' 'a-f' | sed 's/^0000\(....:\)/\1/')
N=$(cat /sys/bus/pci/devices/$BUS/numa_node 2>/dev/null || echo -1)
echo "numa_exec local_rank $LOCAL_RANK gpu $GPU bus $BUS numa_node $N" >&2
# Bind only to a NUMA node the job's CPU set includes (a queue can fence CPUs; a host's GPUs can sit on several nodes).
ALLOWED=" $(numactl --show 2>/dev/null | awk '/^nodebind:/{$1=""; print}') "
case "$ALLOWED" in *" $N "*) ;; *) N=-1 ;; esac
if [ "$N" -ge 0 ] 2>/dev/null; then
  exec numactl --cpunodebind=$N --membind=$N python "$@"
fi
exec python "$@"
