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

"""Fused layer norm loading (nucleo/model/triangular/layers.py, layer_norm/layer_norm.py, torch_ext_compile.py).

Importing the model builds nothing: the kernel loads on the first fused layer norm built, from a prebuilt
fast_layer_norm_cuda_v2*.so beside layer_norm.py, else built for the GPUs this process can use (torch's view:
CUDA_VISIBLE_DEVICES applied, not NVML index 0) into $NUCLEO_KERNEL_CACHE/<torch>_<cuda>_sm<cc>/. A host without NVML,
a visible GPU outside compute capability 8.x / 9.x (faked devices, CPU), a stale
lock (a build killed mid-way; torch's FileBaton would wait on it without a timeout) or a failed build select the torch
layer norm instead of hanging or raising; a prebuilt kernel is still used next to a lock, and one that does not load
(built for another torch, CUDA or C library) leads to the build. Each case imports a copy of
nucleo/ in a subprocess with a timeout and its own cache dir, so the repo's layer_norm dir and the user cache are
never touched.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
KERNEL_SO = REPO / "nucleo/model/layer_norm/fast_layer_norm_cuda_v2.so"
BUILD_ARTIFACTS = ("*.so", "*.o", "build.ninja", ".ninja_deps", ".ninja_log", "lock", "build_torch_*", "__pycache__")
PROBE = """
import os, torch
cache = os.environ["NUCLEO_KERNEL_CACHE"]
import nucleo.model.triangular.layers as L
print("FILE", L.__file__)
print("ARCH", L._fast_layernorm_arch_ok())
print("BUILT_AT_IMPORT", any(f != "lock" for _, _, fs in os.walk(cache) for f in fs))   # a test may have planted a lock
ln = L.LayerNorm(64)
print("FASTLN", L.fastln_is_installed)
print("LN", type(ln).__name__)
if L.fastln_is_installed and torch.cuda.is_available():
    try:
        torch.zeros(1, device="cuda")
    except RuntimeError as e:
        if "busy or unavailable" not in str(e):
            raise
        print("CUDA_BUSY", str(e).splitlines()[0])
        raise SystemExit(0)
    ln = ln.cuda()
    torch.nn.init.normal_(ln.weight)
    torch.nn.init.normal_(ln.bias)
    ref = L.OpenFoldLayerNorm(64).cuda()
    ref.load_state_dict(ln.state_dict())
    x = torch.randn(3, 7, 64, device="cuda")
    print("DIFF", (ln(x) - ref(x)).abs().max().item())
"""
KEYS = ("FILE", "ARCH", "BUILT_AT_IMPORT", "FASTLN", "LN", "DIFF", "CUDA_BUSY")


def _run(tmp_path, setup, timeout, need_arch=True, extra_path=None):
    root = tmp_path / "tree"
    shutil.copytree(REPO / "nucleo", root / "nucleo", ignore=shutil.ignore_patterns(*BUILD_ARTIFACTS))
    ln_dir = root / "nucleo/model/layer_norm"
    cache = tmp_path / "cache"
    setup(ln_dir, cache)
    path = os.pathsep.join([str(p) for p in (extra_path, root) if p])
    env = {**os.environ, "PYTHONPATH": path, "LAYERNORM_TYPE": "fast_layernorm", "NUCLEO_KERNEL_CACHE": str(cache)}
    try:
        p = subprocess.run(
            [sys.executable, "-c", PROBE], cwd=root, env=env, capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"building the first layer norm hung for {timeout} s")
    print(p.stdout[-3000:], p.stderr[-3000:])
    assert p.returncode == 0, p.stderr[-3000:]
    out = dict(line.split(" ", 1) for line in p.stdout.splitlines() if line.split(" ")[0] in KEYS)
    assert out["FILE"].startswith(str(root)), out["FILE"]
    assert out["BUILT_AT_IMPORT"] == "False", out
    if need_arch and (out["ARCH"] != "True" or _cache_tag() is None):
        pytest.skip(
            "no 8.x / 9.x GPU on the host, or none visible to this process (CUDA_VISIBLE_DEVICES): the torch "
            "layer norm is chosen"
        )
    return out, p.stdout, cache


def _cache_tag():
    """The cache dir name the child process uses, computed in a subprocess so that this pytest process never initialises
    CUDA (an Exclusive_Process GPU would then be busy for the child); None without a visible GPU."""
    code = (
        "from nucleo.model.layer_norm.layer_norm import cache_dir, device_capabilities as d; c = d(); "
        "print(cache_dir(c) if c else '')"
    )
    p = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO,
        env={**os.environ, "PYTHONPATH": str(REPO)},
        capture_output=True,
        text=True,
        timeout=120,
    )
    return Path(p.stdout.strip()).name if p.returncode == 0 and p.stdout.strip() else None


def _build_dir(cache):
    return Path(cache) / _cache_tag()


def _touch_lock(ln_dir, cache):
    tag = _cache_tag()
    if tag is None:
        return  # no visible GPU here: _run skips before the lock matters
    d = Path(cache) / tag
    d.mkdir(parents=True, exist_ok=True)
    (d / "lock").touch()


# Faked devices (CPU): NVML reports the host's GPUs in physical order, torch the ones this process can use. The kernel
# must follow torch's view for eligibility, the arch list and the cache dir; the build itself is stubbed.
FAKE = """
import json, os, sys, torch
host, visible = json.loads(os.environ["FAKE_HOST"]), json.loads(os.environ["FAKE_VISIBLE"])
torch.cuda.is_available = lambda: bool(visible)
torch.cuda.device_count = lambda: len(visible)
torch.cuda.get_device_capability = lambda i=None: tuple(visible[0 if i is None else int(i)])
import nucleo.model.layer_norm.torch_ext_compile as T
calls = []
T.compile = lambda **kw: calls.append(kw) or object()
import nucleo.model.triangular.layers as L
ln = L.LayerNorm(64)
caps = [list(c) for c in (calls[0].get("capabilities") or [calls[0].get("capability")])] if calls else None
print("FAKE " + json.dumps({"ln": type(ln).__name__, "caps": caps,
                            "dir": os.path.basename(calls[0]["build_directory"]) if calls else None}))
"""
NVML_STUB = """
_host = __import__("json").loads(__import__("os").environ["FAKE_HOST"])
def nvmlInit(): pass
def nvmlDeviceGetCount(): return len(_host)
def nvmlDeviceGetHandleByIndex(i): return i
def nvmlDeviceGetCudaComputeCapability(h): return tuple(_host[h])
"""


@pytest.mark.parametrize(
    "host, visible, want_ln, want_caps",
    [
        ([[8, 0], [9, 0]], [[9, 0]], "FusedLayerNorm", [[9, 0]]),  # GPU 0 is 8.0, this process has the 9.0 one
        ([[9, 0], [12, 0]], [[12, 0]], "OpenFoldLayerNorm", None),  # GPU 0 is 9.0, this process has a 12.0 one
        ([[12, 0], [9, 0]], [[9, 0]], "FusedLayerNorm", [[9, 0]]),  # GPU 0 is 12.0, this process has the 9.0 one
        ([[8, 0], [9, 0]], [[8, 0], [9, 0]], "FusedLayerNorm", [[8, 0], [9, 0]]),  # both visible: both architectures
    ],
)
def test_kernel_follows_the_visible_devices(tmp_path, host, visible, want_ln, want_caps):
    import json

    root = tmp_path / "tree"
    shutil.copytree(REPO / "nucleo", root / "nucleo", ignore=shutil.ignore_patterns(*BUILD_ARTIFACTS))
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "pynvml.py").write_text(NVML_STUB)
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(stub), str(root)]),
        "LAYERNORM_TYPE": "fast_layernorm",
        "NUCLEO_KERNEL_CACHE": str(tmp_path / "cache"),
        "FAKE_HOST": json.dumps(host),
        "FAKE_VISIBLE": json.dumps(visible),
    }
    p = subprocess.run([sys.executable, "-c", FAKE], cwd=root, env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr[-3000:]
    out = json.loads(next(l for l in p.stdout.splitlines() if l.startswith("FAKE "))[5:])
    assert (out["ln"], out["caps"]) == (want_ln, want_caps), (out, p.stdout[-2000:])
    if want_caps:
        assert out["dir"].endswith("_" + "_".join(f"sm{a}{b}" for a, b in want_caps)), out["dir"]


def test_no_nvml_selects_torch_layer_norm(tmp_path):
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "pynvml.py").write_text("raise ImportError('no NVML on this host')\n")
    out, _, cache = _run(tmp_path, lambda d, c: None, timeout=120, need_arch=False, extra_path=stub)
    assert (out["ARCH"], out["FASTLN"], out["LN"]) == ("False", "False", "OpenFoldLayerNorm"), out
    assert not cache.exists()


def test_stale_lock_without_kernel_falls_back(tmp_path):
    out, stdout, cache = _run(tmp_path, _touch_lock, timeout=120)
    assert out["FASTLN"] == "False" and out["LN"] == "OpenFoldLayerNorm", out
    assert "lock exists" in stdout and "using torch layer norm" in stdout
    assert (_build_dir(cache) / "lock").exists()  # left for the user: it may belong to a build that is still running


def test_build_failure_falls_back(tmp_path):
    def broken_sources(d, cache):
        for f in ("layer_norm_cuda.cpp", "layer_norm_cuda_kernel.cu"):
            with open(d / "kernel" / f, "a") as fh:
                fh.write("\n#error simulated build failure\n")

    out, stdout, cache = _run(tmp_path, broken_sources, timeout=600)
    assert out["FASTLN"] == "False" and out["LN"] == "OpenFoldLayerNorm", out
    assert "fast_layer_norm kernel unavailable" in stdout
    assert not (_build_dir(cache) / "lock").exists()
    assert not list(_build_dir(cache).glob("fast_layer_norm_cuda_v2*.so"))


def test_prebuilt_that_does_not_load_leads_to_the_build(tmp_path):
    def unloadable(d, cache):
        (d / "fast_layer_norm_cuda_v2.so").write_bytes(b"not a shared library\n")
        for f in ("layer_norm_cuda.cpp", "layer_norm_cuda_kernel.cu"):  # and the build fails: torch layer norm
            with open(d / "kernel" / f, "a") as fh:
                fh.write("\n#error simulated build failure\n")

    out, stdout, cache = _run(tmp_path, unloadable, timeout=600)
    assert "prebuilt fast_layer_norm_cuda_v2.so does not load" in stdout and "building the kernel" in stdout, stdout
    assert out["FASTLN"] == "False" and out["LN"] == "OpenFoldLayerNorm", out
    assert "fast_layer_norm kernel unavailable" in stdout


@pytest.mark.parametrize("with_lock", [False, True])
def test_prebuilt_kernel_is_used(tmp_path, with_lock):
    if not KERNEL_SO.exists():
        pytest.skip(f"no built kernel at {KERNEL_SO}")

    def built(d, cache):
        shutil.copy2(KERNEL_SO, d / KERNEL_SO.name)
        if with_lock:
            _touch_lock(d, cache)

    out, stdout, _ = _run(tmp_path, built, timeout=120)
    assert out["FASTLN"] == "True" and out["LN"] == "FusedLayerNorm", out
    if "CUDA_BUSY" in out and torch.cuda.is_initialized():
        pytest.skip(
            "Exclusive_Process GPU held by this pytest process (an earlier test used CUDA), so the child cannot "
            "open it to compare the kernel; run this file in its own pytest"
        )
    assert "CUDA_BUSY" not in out, out["CUDA_BUSY"]
    assert "unavailable" not in stdout and "lock exists" not in stdout
    if "DIFF" in out:
        assert float(out["DIFF"]) < 1e-4, out["DIFF"]


def test_cache_build_is_used(tmp_path):
    """No prebuilt kernel: the first layer norm builds it for this device into the cache dir, and it matches torch's."""
    if shutil.which("nvcc") is None:
        pytest.skip("no nvcc on PATH (install or load a CUDA toolkit)")
    from torch.utils.cpp_extension import CUDA_HOME

    if not (CUDA_HOME and Path(CUDA_HOME, "include", "cuda_runtime_api.h").exists()):
        pytest.skip(f"the CUDA toolkit at {CUDA_HOME} has no cuda_runtime_api.h: no kernel can be built on this host")
    out, stdout, cache = _run(tmp_path, lambda d, c: None, timeout=900)
    assert out["FASTLN"] == "True" and out["LN"] == "FusedLayerNorm", out
    assert list(_build_dir(cache).glob("fast_layer_norm_cuda_v2*.so")), sorted(cache.rglob("*"))
    if "DIFF" in out:
        assert float(out["DIFF"]) < 1e-4, out["DIFF"]


BUILD_SCRIPT = REPO / "scripts/build_layer_norm_kernel.sh"


def _build_script(*args):
    return subprocess.run(["bash", str(BUILD_SCRIPT), *args], capture_output=True, text=True, timeout=120)


def test_build_script_arguments():
    """scripts/build_layer_norm_kernel.sh: --help, argument errors (exit 2), and a dry run that checks the env and
    builds nothing (CPU)."""
    r = _build_script("--help")
    assert r.returncode == 0 and "--dry-run" in r.stdout and "--arch LIST" in r.stdout, r
    for bad in (["--bogus"], ["--out"], ["--arch", "8"], ["--cuda", "12"], ["--cudart-lib", "/nonexistent/libcudart"]):
        r = _build_script(*bad)
        assert r.returncode == 2, (bad, r)
    r = _build_script("--python", sys.executable, "--arch", "8.0;9.0", "--dry-run")
    if torch.version.cuda is None:
        assert r.returncode == 1 and "CPU build" in r.stderr, r
        return
    assert r.returncode == 0 and "dry run: nothing built" in r.stdout, r
    assert f"torch:           {torch.__version__}" in r.stdout, r.stdout
    r = _build_script("--python", sys.executable, "--torch", "0.0.0", "--dry-run")
    assert r.returncode == 1 and "--torch asks for 0.0.0" in r.stderr, r
