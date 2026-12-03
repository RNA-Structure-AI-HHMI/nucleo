# Copied from benchmark/scoring/tools.py by evals/lib/vendor/sync.py. Do not edit here: re-copy. Never run its main().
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

"""USalign and OpenStructure wrappers.

Both tools can fail quietly, in ways that produce a number rather than an
error. Each guard below answers an observed failure.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from .contract import MetricValue, Status

# Binaries: $NUCLEO_USALIGN / $NUCLEO_OST if set, else USalign / ost on PATH.
USALIGN = os.environ.get("NUCLEO_USALIGN") or shutil.which("USalign") or "USalign"
USALIGN_VERSION = "20241108"
# Call the env's ost directly rather than through `mamba run`: the JSON is the same
# apart from the output path, and each call skips the `mamba run` startup.
OST_BIN = os.environ.get("NUCLEO_OST") or shutil.which("ost") or "ost"
OST_ENV = OST_BIN  # recorded in each score's provenance: the ost binary used


def _require(binary: str, env_var: str, name: str) -> None:
    if not (Path(binary).is_file() or shutil.which(binary)):
        raise RuntimeError(
            f"{name} not found ({binary!r}): set {env_var} to its path or put "
            f"{name} on PATH (see benchmark/scoring/README.md)"
        )


TM_RE = re.compile(r"TM-score=\s*([\d.]+)")
LEN_RE = re.compile(r"Length of Structure_(\d):\s*(\d+)")
SEQID_RE = re.compile(r"Seq_ID=n_identical/n_aligned=\s*([\d.]+)")
ALN_RE = re.compile(r"Aligned length=\s*(\d+),\s*RMSD=\s*([\d.]+)")

# `-rna` is NOT "RNA mode" -- it is --residue-number-alignment, which forces
# pairing by residue number instead of a sequence alignment. On references whose
# numbering does not match the model it is the root cause of the whole
# lddt-0.0-with-status-SUCCESS class. Never pass it here.
OST_FORBIDDEN = {
    "-rna",
    "--residue-number-alignment",
    "--chem-map-seqid-thresh=0",
    "--chem-group-seqid-thresh=0",
    "--patch-scores",
}


class ToolError(Exception):
    def __init__(self, status: Status, detail: str):
        super().__init__(f"{status.value}: {detail}")
        self.status = status
        self.detail = detail


_ENV_CACHE: tuple[str, str] | None = None
OST_VERSION = "2.11.1"  # benchmark/env/nucleo_ost.yml; evals/scoring checks the same version


def assert_environment() -> tuple[str, str]:
    """Refuse to run against the wrong USalign or OpenStructure. USalign v20230609
    reads up to +0.240 TM high at L=25 (d0=1.50 vs the published RNA-align
    d0=0.70), and the evaluation set has short targets. OpenStructure must be
    OST_VERSION and its --version must succeed."""
    global _ENV_CACHE
    if _ENV_CACHE is not None:  # versions cannot change mid-run
        return _ENV_CACHE
    _require(USALIGN, "NUCLEO_USALIGN", "USalign")
    _require(OST_BIN, "NUCLEO_OST", "OpenStructure (ost)")
    r = subprocess.run([USALIGN], capture_output=True, text=True, timeout=120)
    blob = (r.stdout or "") + (r.stderr or "")
    if USALIGN_VERSION not in blob:
        raise RuntimeError(f"{USALIGN} is not version {USALIGN_VERSION}")
    o = subprocess.run([OST_BIN, "--version"], capture_output=True, text=True, timeout=600)
    ver = ((o.stdout or "") + (o.stderr or "")).strip().splitlines()
    ost = ver[-1] if ver else "unknown"
    if o.returncode != 0 or OST_VERSION not in ost.split():
        raise RuntimeError(f"{OST_BIN} --version reports {ost!r} (exit {o.returncode}), not OpenStructure {OST_VERSION}")
    _ENV_CACHE = (USALIGN_VERSION, ost)
    return _ENV_CACHE


_UA_CACHE: str | None = None


def assert_usalign() -> str:
    """The USalign half of assert_environment, for TM-only scoring (no OST)."""
    global _UA_CACHE
    if _UA_CACHE is None:
        _require(USALIGN, "NUCLEO_USALIGN", "USalign")
        r = subprocess.run([USALIGN], capture_output=True, text=True, timeout=120)
        if USALIGN_VERSION not in (r.stdout or "") + (r.stderr or ""):
            raise RuntimeError(f"{USALIGN} is not version {USALIGN_VERSION}")
        _UA_CACHE = USALIGN_VERSION
    return _UA_CACHE


def _run_usalign(args: list[str], timeout: int = 600) -> str:
    try:
        r = subprocess.run([USALIGN, *args], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise ToolError(Status.TOOL_TIMEOUT, f"USalign > {timeout}s")
    # rc is NOT a failure test: repeated runs of one degenerate input can return
    # 139 or 0, and other inputs return rc 0 with no TM-score line at all. The
    # test is whether the expected output parses.
    err = (r.stderr or "").strip()
    if err and ("Cannot parse" in err or "too short" in err or "Duplicated" in err):
        raise ToolError(Status.TOOL_PARSE_FAIL, err.splitlines()[0][:160])
    return r.stdout or ""


def usalign_onregister(model_cif: Path, ref_cif: Path, *, n_matched: int, n_ref: int, timeout: int = 600) -> dict:
    """TM-score under the correspondence we established, not one USalign invents.

    `-TMscore 6` derives an optimal chain mapping then superposes residues with
    equal IDs; `-TMscore 2` superposes on equal (chain, ID) directly. Both are
    sequence-DEPENDENT given our renumbering, so both must report Seq_ID 1.000.
    We take the max: 6 > 2 means the chain-mapping search helped, 2 > 6 means
    6's superposition search under-reported (measured up to 0.017).
    """
    out: dict[str, MetricValue] = {}
    vals: dict[str, float] = {}
    for mode in ("6", "2"):
        args = [str(model_cif), str(ref_cif), "-atom", " C1'", "-mol", "RNA", "-TMscore", mode]
        try:
            txt = _run_usalign(args, timeout)
        except ToolError as e:
            out[f"tm_tmscore{mode}"] = MetricValue.fail(e.status, e.detail)
            continue
        tms = TM_RE.findall(txt)
        lens = {int(a): int(b) for a, b in LEN_RE.findall(txt)}
        if len(tms) != 2:
            out[f"tm_tmscore{mode}"] = MetricValue.fail(
                Status.TOOL_PARSE_FAIL, f"{len(tms)} TM-score lines, expected 2"
            )
            continue
        if lens.get(1) != n_matched or lens.get(2) != n_ref:
            out[f"tm_tmscore{mode}"] = MetricValue.fail(
                Status.LENGTH_ASSERTION_FAILED,
                f"USalign saw L1={lens.get(1)} L2={lens.get(2)}, we wrote {n_matched}/{n_ref}",
            )
            continue
        seqid = float(SEQID_RE.search(txt).group(1)) if SEQID_RE.search(txt) else 0.0
        # Strict. The on-register pair's shared residue IDs carry zero chemical
        # mismatches, so anything below 1.000 means USalign paired differently
        # than the file says (for example a residue-ID collision across chains,
        # which align.renumber_map prevents).
        if abs(seqid - 1.0) > 1e-9:
            out[f"tm_tmscore{mode}"] = MetricValue.fail(Status.SEQID_MISMATCH, f"Seq_ID={seqid:.3f}, expected 1.000")
            continue
        # second line is normalised by Structure_2 = the reference
        vals[mode] = float(tms[1])
        out[f"tm_tmscore{mode}"] = MetricValue.ok(vals[mode])
        out.setdefault("tm_seqid", MetricValue.ok(seqid))
        m = ALN_RE.search(txt)
        if m and mode == "6":
            out["usalign_core_rmsd"] = MetricValue.ok(float(m.group(2)))

    if vals:
        out["tm"] = MetricValue.ok(max(vals.values()))
    else:
        worst = next((v for v in out.values() if not v.is_ok), None)
        out["tm"] = MetricValue.fail(
            worst.status if worst else Status.TOOL_FAILURE, worst.detail if worst else "no TM computed"
        )
    return out


def usalign_seqindep(model_cif: Path, ref_cif: Path, timeout: int = 600) -> MetricValue:
    """Sequence-INDEPENDENT MM-align TM. Diagnostic only, never a headline.

    It pairs chemically different residues (Seq_ID down to 0.115 on 9G4Q), so it
    is an upper bound on fold similarity, not an assessment of the prediction.
    """
    try:
        txt = _run_usalign(
            [str(model_cif), str(ref_cif), "-atom", " C1'", "-mol", "RNA", "-mm", "1", "-ter", "0"], timeout
        )
    except ToolError as e:
        return MetricValue.fail(e.status, e.detail)
    tms = TM_RE.findall(txt)
    if len(tms) < 2:
        return MetricValue.fail(Status.TOOL_PARSE_FAIL, f"{len(tms)} TM lines")
    return MetricValue.ok(float(tms[1]))


OST_BASE_FLAGS = [
    "-mf",
    "mmcif",
    "-rf",
    "mmcif",
    "-ft",
    "--lddt",
    "--ilddt",
    "--tm-score",
    "--rigid-scores",
    "--dockq",
    "--chem-group-seqid-thresh",
    "95",
    "--chem-map-seqid-thresh",
    "70",
    "--min-nuc-length",
    "4",
    "--lddt-inclusion-radius",
    "15.0",
]


def run_ost(model_cif: Path, ref_cif: Path, work: Path, *, nostereo: bool = False, timeout: int = 1800) -> dict:
    """OST on the ORIGINAL numbering. No -rna, no thresh 0, no pre-renumbering.

    OST's own NUC44 chem mapper recovers the correspondence correctly when it is
    allowed to; forcing it (`--chem-map-seqid-thresh 0`) turns a loud 0.0 into a
    plausible wrong number.
    """
    out_json = Path(work) / ("ost_nostereo.json" if nostereo else "ost.json")
    flags = list(OST_BASE_FLAGS) + (["--lddt-no-stereochecks"] if nostereo else [])
    bad = OST_FORBIDDEN.intersection(flags)
    if bad:
        raise RuntimeError(f"forbidden OST flags: {bad}")
    cmd = [
        OST_BIN,
        "compare-structures",
        "-m",
        str(model_cif),
        "-r",
        str(ref_cif),
        *flags,
        "-o",
        str(out_json),
        "-v",
        "0",
    ]
    # OST spawns many threads per process by default, which oversubscribes a node
    # running one process per worker. One thread each: the parallelism belongs to
    # the worker pool.
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
    )
    try:
        subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        raise ToolError(Status.TOOL_TIMEOUT, f"OST > {timeout}s")
    if not out_json.exists() or out_json.stat().st_size == 0:
        raise ToolError(Status.TOOL_FAILURE, "OST produced no JSON")
    return json.loads(out_json.read_text())


def _first(v):
    """dockq/irmsd/lrmsd/fnat are ARRAYS index-aligned to dockq_interfaces."""
    if isinstance(v, list):
        return v[0] if v else None
    return v


def parse_ost(d: dict, *, n_ref_chains: int) -> dict:
    """Pull the fields we report, with the two parsing traps handled."""
    status = d.get("status", "")
    if status != "SUCCESS":
        return {"__fail": MetricValue.fail(Status.TOOL_FAILURE, f"OST status {status}")}
    chem = d.get("chem_mapping")
    unmapped = d.get("mdl_chains_without_chem_mapping") or []
    if chem in ([[]], [], None) or not any(chem):
        return {"__fail": MetricValue.fail(Status.CHEM_MAPPING_FAILED, f"chem_mapping={chem} unmapped={unmapped}")}
    # A PARTIAL failure is different from a total one and must not withhold the
    # score: a short chain that does not chem-map leaves OST at SUCCESS with a
    # valid lDDT over the chains that do. Flag it so a reader can filter;
    # withhold only when NOTHING mapped.
    partial = list(unmapped)

    res: dict[str, MetricValue] = {}
    res["lddt_ost"] = MetricValue.ok(d.get("lddt"))
    # rmsd / oligo_gdtts / oligo_gdtha are TOP-LEVEL keys. There is no
    # "rigid_scores" object, despite the flag being called --rigid-scores.
    res["rmsd_ost"] = MetricValue.ok(d.get("rmsd"))
    res["gdtts_ost"] = MetricValue.ok(d.get("oligo_gdtts"))

    if n_ref_chains < 2:
        # OST returns a literal 0.0 for dockq/ics/ips on a monomer. Averaging
        # those zeros over a set of mostly monomers would scale the true
        # multimer value by the monomer fraction.
        na = MetricValue.fail(Status.NOT_APPLICABLE, "single-chain reference")
        res.update(ilddt_ost=na, dockq=na, irmsd=na, lrmsd=na, fnat=na)
    else:
        res["ilddt_ost"] = MetricValue.ok(d.get("ilddt"))
        res["dockq"] = MetricValue.ok(_first(d.get("dockq")))
        res["irmsd"] = MetricValue.ok(_first(d.get("irmsd")))
        res["lrmsd"] = MetricValue.ok(_first(d.get("lrmsd")))
        res["fnat"] = MetricValue.ok(_first(d.get("fnat")))

    # OST returns the full clash/bond LISTS; a score table wants the counts.
    # The lists stay in the raw OST json next to the run for anyone who needs them.
    res["model_clashes"] = MetricValue.ok(len(d.get("model_clashes") or []))
    res["model_bad_bonds"] = MetricValue.ok(len(d.get("model_bad_bonds") or []))
    res["__flags"] = [f"OST_CHAINS_UNMAPPED:{'/'.join(partial)}"] if partial else []
    res["__chain_mapping"] = d.get("chain_mapping")
    res["__tm_ost"] = d.get("tm_score")
    res["__status"] = status
    return res
