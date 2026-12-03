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

# Copyright 2024 ByteDance and/or its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import os
from typing import Any

from torch.utils.cpp_extension import load


def compile(
    name: str, sources: list[str], extra_include_paths: list[str], build_directory: str, capabilities: list
) -> Any:
    """Build (or load an up-to-date build of) the extension for the given compute capabilities [(major, minor), ...]:
    torch derives the nvcc arch flags from TORCH_CUDA_ARCH_LIST, set to those capabilities for this call only."""
    # torch's FileBaton waits on this lock without a timeout, and a build killed mid-way leaves it behind.
    lock = os.path.join(build_directory, "lock")
    if os.path.exists(lock):
        raise RuntimeError(
            f"{lock} exists: a kernel build is running or was interrupted (delete it if none is running)"
        )
    prev = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = ";".join(f"{a}.{b}" for a, b in capabilities)
    try:
        return load(
            name=name,
            sources=sources,
            extra_include_paths=extra_include_paths,
            extra_cflags=[
                "-O3",
                "-DVERSION_GE_1_1",
                "-DVERSION_GE_1_3",
                "-DVERSION_GE_1_5",
            ],
            extra_cuda_cflags=[
                "-O3",
                "--use_fast_math",
                "-DVERSION_GE_1_1",
                "-DVERSION_GE_1_3",
                "-DVERSION_GE_1_5",
                "-std=c++17",
                "-maxrregcount=32",
                "-U__CUDA_NO_HALF_OPERATORS__",
                "-U__CUDA_NO_HALF_CONVERSIONS__",
                "--expt-relaxed-constexpr",
                "--expt-extended-lambda",
            ],
            verbose=True,
            build_directory=build_directory,
        )
    finally:
        if prev is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = prev
