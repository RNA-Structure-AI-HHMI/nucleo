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

# Copyright 2024 ByteDance and/or its affiliates.
#
# Copyright 2021- HPC-AI Technology Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http:#www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import importlib.util
import numbers
import os
from typing import Any, Optional, Union

import torch
from torch.nn.parameter import Parameter

NAME = "fast_layer_norm_cuda_v2"
_KERNEL = None


def host_capabilities():
    """(major, minor) compute capabilities of every GPU on the host, read through NVML (no CUDA context is created). An
    import-time prefilter only: NVML indices are physical GPUs, not the ones CUDA_VISIBLE_DEVICES gives this process."""
    import pynvml

    pynvml.nvmlInit()
    return sorted(
        {
            tuple(pynvml.nvmlDeviceGetCudaComputeCapability(pynvml.nvmlDeviceGetHandleByIndex(i)))
            for i in range(pynvml.nvmlDeviceGetCount())
        }
    )


def device_capabilities():
    """(major, minor) compute capabilities of the GPUs this process can use, as torch enumerates them
    (CUDA_VISIBLE_DEVICES and its order applied); empty without CUDA."""
    if not torch.cuda.is_available():
        return []
    return sorted({tuple(torch.cuda.get_device_capability(i)) for i in range(torch.cuda.device_count())})


def cache_dir(capabilities):
    """The build dir: $NUCLEO_KERNEL_CACHE (default ~/.cache/nucleo/kernels)/<torch>_<cuda>_sm<cc>[_sm<cc>...]/."""
    root = os.environ.get("NUCLEO_KERNEL_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "nucleo", "kernels")
    sms = "_".join(f"sm{a}{b}" for a, b in capabilities)
    tag = f"{torch.__version__}_{torch.version.cuda}_{sms}".replace("+", "_")
    return os.path.join(root, tag)


def kernel():
    """The fused layer norm extension, loaded on first use when every GPU this process can use has compute capability
    8.x or 9.x: a prebuilt fast_layer_norm_cuda_v2*.so beside this file, else (none, or one that does not load in this
    env: another torch, CUDA or C library) built for exactly those capabilities into cache_dir()."""
    global _KERNEL
    if _KERNEL is not None:
        return _KERNEL
    caps = device_capabilities()
    if not caps:
        raise RuntimeError("no CUDA device visible to this process")
    bad = [f"{a}.{b}" for a, b in caps if a not in (8, 9)]
    if bad:
        raise RuntimeError(f"compute capability {', '.join(bad)}: the kernel is built for 8.x and 9.x only")
    here = os.path.dirname(os.path.abspath(__file__))
    prebuilt = sorted(f for f in os.listdir(here) if f.startswith(NAME) and f.endswith(".so"))
    if prebuilt:
        try:
            spec = importlib.util.spec_from_file_location(NAME, os.path.join(here, prebuilt[0]))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _KERNEL = mod
            return _KERNEL
        except Exception as e:
            print(f"[layer_norm] prebuilt {prebuilt[0]} does not load ({type(e).__name__}: {e}): building the kernel")
    from nucleo.model.layer_norm.torch_ext_compile import compile

    build_dir = cache_dir(caps)
    os.makedirs(build_dir, exist_ok=True)
    _KERNEL = compile(
        name=NAME,
        sources=[os.path.join(here, "kernel", f) for f in ("layer_norm_cuda.cpp", "layer_norm_cuda_kernel.cu")],
        extra_include_paths=[os.path.join(here, "kernel")],
        build_directory=build_dir,
        capabilities=caps,
    )
    return _KERNEL


class FusedLayerNormAffineFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        input: torch.Tensor,
        weight: Optional[torch.Tensor],
        bias: Optional[torch.Tensor],
        normalized_shape: torch.Size,
        eps: float,
    ) -> torch.Tensor:
        d = input.dtype

        ctx.normalized_shape = normalized_shape
        ctx.eps = eps
        input_ = input.contiguous()

        if weight is None:
            if bias is None:
                output, mean, invvar = kernel().forward_none_affine(input_, ctx.normalized_shape, ctx.eps)
            else:
                output, mean, invvar = kernel().forward_with_bias_affine(
                    input_, ctx.normalized_shape, bias.to(d), ctx.eps
                )
        else:
            if bias is None:
                (
                    output,
                    mean,
                    invvar,
                ) = kernel().forward_with_weight_affine(input_, ctx.normalized_shape, weight.to(d), ctx.eps)
            else:
                output, mean, invvar = kernel().forward_with_both_affine(
                    input_,
                    ctx.normalized_shape,
                    weight.to(d),
                    bias.to(d),
                    ctx.eps,
                )
        ctx.save_for_backward(input_, weight, bias, mean, invvar)
        return output

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Optional[torch.Tensor], ...]:
        d = grad_output.dtype
        input_, weight_, bias_, mean, invvar = ctx.saved_tensors
        grad_input = grad_weight = grad_bias = None

        if weight_ is None:
            if bias_ is None:
                (
                    grad_input,
                    grad_weight,
                    grad_bias,
                ) = kernel().backward_none_affine(
                    grad_output.contiguous(),
                    mean,
                    invvar,
                    input_,
                    ctx.normalized_shape,
                    ctx.eps,
                )
            else:
                (
                    grad_input,
                    grad_weight,
                    grad_bias,
                ) = kernel().backward_with_bias_affine(
                    grad_output.contiguous(),
                    mean,
                    invvar,
                    input_,
                    ctx.normalized_shape,
                    bias_.to(dtype=d),
                    ctx.eps,
                )
        else:
            if bias_ is None:
                (
                    grad_input,
                    grad_weight,
                    grad_bias,
                ) = kernel().backward_with_weight_affine(
                    grad_output.contiguous(),
                    mean,
                    invvar,
                    input_,
                    ctx.normalized_shape,
                    weight_.to(dtype=d),
                    ctx.eps,
                )
            else:
                (
                    grad_input,
                    grad_weight,
                    grad_bias,
                ) = kernel().backward_with_both_affine(
                    grad_output.contiguous(),
                    mean,
                    invvar,
                    input_,
                    ctx.normalized_shape,
                    weight_.to(dtype=d),
                    bias_.to(dtype=d),
                    ctx.eps,
                )
        return (
            grad_input,
            None if weight_ is None else grad_weight,
            None if bias_ is None else grad_bias,
            None,
            None,
            None,
        )


class FusedLayerNorm(torch.nn.Module):
    """
    Args:
        normalized_shape (int or list or torch.Size) input shape from an expected input of size
        create_scale (bool) If set to False, the layer will not learn an additive weight, Default: True
        create_offset (bool) If set to False, the layer will not learn an additive bias, Default: True
        eps (float) a value added to the denominator for numerical stability. Default: 1e-5
    """

    def __init__(
        self,
        normalized_shape: Union[int, list[int], torch.Size],
        create_scale: bool = True,
        create_offset: bool = True,
        eps: float = 1e-5,
    ) -> None:
        super(FusedLayerNorm, self).__init__()

        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = torch.Size(normalized_shape)
        self.eps = eps
        if create_scale:
            self.weight = Parameter(torch.ones(*normalized_shape))
        else:
            self.weight = None

        if create_offset:
            self.bias = Parameter(torch.zeros(*normalized_shape))
        else:
            self.bias = None

        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.weight is not None:
            torch.nn.init.ones_(self.weight)
        if self.bias is not None:
            torch.nn.init.zeros_(self.bias)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if not input.is_cuda:
            # CPU fallback: the kernel is CUDA-only.
            return torch.nn.functional.layer_norm(input, self.normalized_shape, self.weight, self.bias, self.eps)
        return FusedLayerNormAffineFunction.apply(input, self.weight, self.bias, self.normalized_shape, self.eps)
