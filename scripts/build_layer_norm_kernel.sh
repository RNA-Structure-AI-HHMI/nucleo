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

# Build the fused layer-norm kernel (nucleo/model/layer_norm/kernel/) as a prebuilt fast_layer_norm_cuda_v2.so, the
# way the release's kernels/torch2.7.1_cu128/fast_layer_norm_cuda_v2.so was built (docs/install.md, section 5).
#
# Usage, from any directory, in the env that will load the kernel:
#   bash scripts/build_layer_norm_kernel.sh [--python PY] [--torch VER] [--cuda VER] [--arch LIST] [--out DIR]
#                                           [--cuda-home DIR] [--cudart-include DIR] [--cudart-lib FILE]
#                                           [--install] [--dry-run]
#
#   --python PY           the env's python (default: python)
#   --torch VER           stop unless the env's torch is this version (e.g. 2.7.1; default: no check)
#   --cuda VER            stop unless torch's CUDA and nvcc are this major.minor (e.g. 12.8; default: torch's CUDA,
#                         and nvcc must match it)
#   --arch LIST           compute capabilities to compile for, ';'-separated (default: 8.0;9.0, as the release build;
#                         code for 8.0 and 9.0 runs on every 8.x and 9.x GPU)
#   --out DIR             build folder (default: build/layer_norm_kernel/torch<torch>_cu<cuda> of this checkout)
#   --cuda-home DIR       CUDA toolkit root (default: $CUDA_HOME, else the folder of the nvcc on PATH)
#   --cudart-include DIR  extra include folder with the CUDA runtime headers, for a toolkit that lacks them
#   --cudart-lib FILE     a versioned libcudart (e.g. .../libcudart.so.12) to link against when the toolkit has no
#                         unversioned libcudart.so
#   --install             copy the built .so to nucleo/model/layer_norm/, where the model loads it first
#   --dry-run             print the settings and the build step, check the env, build nothing
#
# Needs nvcc of the env's CUDA version, a C++ compiler (GCC 12 works), ninja and the CUDA runtime headers. The build
# uses the release's own compile flags (nucleo/model/layer_norm/torch_ext_compile.py) and maps the build paths out of
# the binary (-ffile-prefix-map), then reports the linked libraries, the embedded GPU code and the sha256.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
NAME=fast_layer_norm_cuda_v2

py=python
want_torch=
want_cuda=
arch="8.0;9.0"
out=
cuda_home=${CUDA_HOME:-}
cudart_inc=
cudart_lib=
install=0
dry=0
need() { [ $# -ge 2 ] && [ -n "$2" ] && [ "${2#--}" = "$2" ] || { echo "$1 needs a value" >&2; exit 2; }; }
while [ $# -gt 0 ]; do
  case $1 in
    --python) need "$@"; py=$2; shift 2;;
    --torch) need "$@"; want_torch=$2; shift 2;;
    --cuda) need "$@"; want_cuda=$2; shift 2;;
    --arch) need "$@"; arch=$2; shift 2;;
    --out) need "$@"; out=$2; shift 2;;
    --cuda-home) need "$@"; cuda_home=$2; shift 2;;
    --cudart-include) need "$@"; cudart_inc=$2; shift 2;;
    --cudart-lib) need "$@"; cudart_lib=$2; shift 2;;
    --install) install=1; shift;;
    --dry-run) dry=1; shift;;
    -h|--help) sed -n '2,26p' "$0"; exit 0;;
    *) echo "unknown option: $1" >&2; exit 2;;
  esac
done

[[ $arch =~ ^[0-9]+\.[0-9]+(\;[0-9]+\.[0-9]+)*$ ]] || { echo "--arch: expected e.g. 8.0;9.0, got '$arch'" >&2; exit 2; }
[ -z "$want_cuda" ] || [[ $want_cuda =~ ^[0-9]+\.[0-9]+$ ]] \
  || { echo "--cuda: expected major.minor, got '$want_cuda'" >&2; exit 2; }
[ -z "$cudart_inc" ] || [ -d "$cudart_inc" ] || { echo "--cudart-include: no such folder: $cudart_inc" >&2; exit 2; }
[ -z "$cudart_lib" ] || [ -f "$cudart_lib" ] || { echo "--cudart-lib: no such file: $cudart_lib" >&2; exit 2; }
command -v "$py" >/dev/null || { echo "--python: not found: $py" >&2; exit 2; }

read -r torch_ver torch_cuda < <("$py" -c 'import torch; print(torch.__version__, torch.version.cuda)') \
  || { echo "$py cannot import torch" >&2; exit 1; }
[ "$torch_cuda" != None ] || { echo "torch $torch_ver is a CPU build: no CUDA kernel to build" >&2; exit 1; }
[ -z "$want_torch" ] || [ "${torch_ver%%+*}" = "$want_torch" ] || [ "$torch_ver" = "$want_torch" ] \
  || { echo "torch is $torch_ver, --torch asks for $want_torch" >&2; exit 1; }
cuda=${want_cuda:-$torch_cuda}
[ "$torch_cuda" = "$cuda" ] || { echo "torch is built for CUDA $torch_cuda, --cuda asks for $cuda" >&2; exit 1; }
tag="torch${torch_ver%%+*}_cu${cuda//./}"
out=${out:-$REPO/build/layer_norm_kernel/$tag}

if [ -z "$cuda_home" ] && command -v nvcc >/dev/null; then
  cuda_home=$(cd "$(dirname "$(command -v nvcc)")/.." && pwd)
fi
nvcc_ver=
if [ -n "$cuda_home" ] && [ -x "$cuda_home/bin/nvcc" ]; then
  nvcc_ver=$("$cuda_home/bin/nvcc" --version | sed -n 's/.*release \([0-9]*\.[0-9]*\).*/\1/p')
fi

echo "repo:            $REPO"
echo "python:          $(command -v "$py")"
echo "torch:           $torch_ver (CUDA $torch_cuda)"
echo "CUDA toolkit:    ${cuda_home:-not found} (nvcc ${nvcc_ver:-not found})"
echo "capabilities:    $arch"
echo "build folder:    $out"
echo "runtime headers: ${cudart_inc:-from the toolkit}"
echo "libcudart:       ${cudart_lib:-from the toolkit}"
echo "install:         $([ "$install" = 1 ] && echo "$REPO/nucleo/model/layer_norm/$NAME.so" || echo no)"

if [ "$dry" = 0 ]; then
  [ -n "$nvcc_ver" ] || { echo "no nvcc: pass --cuda-home or put the CUDA $cuda toolkit on PATH" >&2; exit 1; }
  [ "$nvcc_ver" = "$cuda" ] || { echo "nvcc is CUDA $nvcc_ver, torch needs $cuda" >&2; exit 1; }
  command -v c++ >/dev/null || { echo "no C++ compiler (c++) on PATH" >&2; exit 1; }
fi

read -r -d '' BUILD_PY <<'PYEOF' || true
import os
import sys

repo, build_dir, arch, cudart_inc = sys.argv[1:5]
sys.path.insert(0, repo)
import torch  # noqa: E402

import nucleo.model.layer_norm.torch_ext_compile as tec  # noqa: E402

src = os.path.join(repo, "nucleo", "model", "layer_norm")
# keep build paths out of the binary
maps = [f"{sys.prefix}=/opt/conda", f"{src}=nucleo/model/layer_norm", f"{build_dir}=build"]
if cudart_inc:
    maps.append(f"{cudart_inc}=/usr/local/cuda/include")
host = [f"-ffile-prefix-map={m}" for m in maps]
orig = tec.load


def load(**kw):
    kw["extra_cflags"] = list(kw["extra_cflags"]) + host
    kw["extra_cuda_cflags"] = list(kw["extra_cuda_cflags"]) + [x for h in host for x in ("-Xcompiler", h)]
    if cudart_inc:
        kw["extra_include_paths"] = list(kw["extra_include_paths"]) + [cudart_inc]
    return orig(**kw)


tec.load = load
os.makedirs(build_dir, exist_ok=True)
caps = [tuple(int(x) for x in c.split(".")) for c in arch.split(";")]
mod = tec.compile(
    name="fast_layer_norm_cuda_v2",
    sources=[os.path.join(src, "kernel", f) for f in ("layer_norm_cuda.cpp", "layer_norm_cuda_kernel.cu")],
    extra_include_paths=[os.path.join(src, "kernel")],
    build_directory=build_dir,
    capabilities=caps,
)
print("built", mod.__file__)
PYEOF

if [ "$dry" = 1 ]; then
  echo "build step:      $py -I -B -c <build> $REPO $out '$arch' '${cudart_inc}'"
  echo "dry run: nothing built"
  exit 0
fi

mkdir -p "$out"
out=$(cd "$out" && pwd)
if [ -n "$cudart_lib" ]; then
  mkdir -p "$out/libshim"
  ln -sfn "$(cd "$(dirname "$cudart_lib")" && pwd)/$(basename "$cudart_lib")" "$out/libshim/libcudart.so"
  export LIBRARY_PATH=$out/libshim${LIBRARY_PATH:+:$LIBRARY_PATH}
fi
export CUDA_HOME=$cuda_home PATH=$cuda_home/bin:$PATH PYTHONDONTWRITEBYTECODE=1
"$py" -I -B -c "$BUILD_PY" "$REPO" "$out" "$arch" "$cudart_inc"

so=$out/$NAME.so
[ -f "$so" ] || { echo "build produced no $so" >&2; exit 1; }
echo "linked libraries:"; readelf -d "$so" | grep NEEDED || true
if command -v cuobjdump >/dev/null; then echo "GPU code:"; cuobjdump --list-elf "$so" || true; fi
echo -n "build paths in the binary: "
strings "$so" | grep -F -e "$REPO" -e "$out" -e "$HOME" | sort -u || echo none
sha256sum "$so"
if [ "$install" = 1 ]; then
  cp -f "$so" "$REPO/nucleo/model/layer_norm/$NAME.so"
  echo "installed $REPO/nucleo/model/layer_norm/$NAME.so"
fi
