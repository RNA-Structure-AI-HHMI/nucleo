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

"""Score CASP submission files with OpenStructure (daslab_tools recipe).

--models takes submission files, or directories searched for <TARGET>TS* and <TARGET>_DASLAB_*.pdb files: the
casp17/<TARGET>/<arm>/submission/ folders (one model per file) or the multi-MODEL <run>/casp/<TARGET>TS<group>.pdb
that scripts/casp/casp_build.py writes. Each file is split into its MODEL records (ATOM and HETATM, so ligands stay),
CASP's numeric RNA chain ids are remapped to letters no other chain of the model uses ('0'->'A', '1'->'B' on an
RNA-only model; protein chains keep theirs), and `ost compare-structures -ft -rna --lddt --ilddt --tm-score --ips --ics`
runs against the supplied GT. Stereochemistry filtering is ON by default
(see https://github.com/DasLab/daslab_tools/blob/main/structure/ost.py). Exits 1 when no model is found.

Writes --out, a TSV with columns submission, rank, lddt, ilddt, tm_score, ics, ips, status.

ost is $NUCLEO_OST (docs/install.md), else `ost` on PATH (the nucleo_ost conda env).

Usage:
    python scripts/ost_score_submissions.py \
        --target R2341 \
        --models casp17/R2341/base/submission \
        --gt <experimental_R2341>.pdb \
        --out R2341_ost.tsv
"""

from __future__ import annotations
import argparse, json, os, string, subprocess, sys, tempfile
from pathlib import Path


def remap_chains(lines: list[str]) -> list[str]:
    """CASP's numeric (RNA) chain ids, in order, to the letters no other chain of the model uses."""
    used = {ln[21] for ln in lines}
    free = iter(c for c in string.ascii_uppercase if c not in used)
    remap = {c: next(free) for c in sorted(c for c in used if c.isdigit())}
    return [ln[:21] + remap.get(ln[21], ln[21]) + ln[22:] for ln in lines]


def split_models(pdb: Path, out_dir: Path) -> list[tuple[int, Path]]:
    """[(MODEL number, single-model PDB)]; a model ends at ENDMDL, or at END when the file has no ENDMDL."""
    out_dir.mkdir(parents=True, exist_ok=True)
    files: list[tuple[int, Path]] = []
    in_model = False
    cur: list[str] = []
    idx = 0
    for ln in pdb.read_text().splitlines():
        if ln.startswith("MODEL "):
            in_model = True
            idx = int(ln.split()[1])
            cur = []
            continue
        if ln.startswith("ENDMDL") or (in_model and ln.strip() == "END"):
            if cur:
                rewritten = remap_chains(cur) + ["END"]
                f = out_dir / f"model_{idx:02d}.pdb"
                f.write_text("\n".join(rewritten))
                files.append((idx, f))
            in_model = False
            continue
        if in_model and ln.startswith(("ATOM", "HETATM")):
            cur.append(ln)
    return files


def ost_score(model: Path, gt: Path, no_stereo: bool) -> dict:
    """OpenStructure scores of one model against `gt` (lDDT, ilDDT, TM-score, ICS, IPS, status); with `no_stereo`
    the stereochemistry checks are off. A failed run returns its status and the end of its stderr.
    """
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        out_json = Path(tmp.name)
    cmd = [
        os.environ.get("NUCLEO_OST", "ost"),
        "compare-structures",
        "-m",
        str(model),
        "-r",
        str(gt),
        "-mf",
        "pdb",
        "-rf",
        "pdb",
        "-ft",
        "-rna",
        "--lddt",
        "--ilddt",
        "--tm-score",
        "--ips",
        "--ics",
        "-o",
        str(out_json),
        "-v",
        "0",
    ]
    if no_stereo:
        cmd.append("--lddt-no-stereochecks")
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if not out_json.exists() or out_json.stat().st_size == 0:
            return {"status": f"rc={r.returncode}", "stderr_tail": (r.stderr or "")[-200:]}
        d = json.loads(out_json.read_text())
    finally:
        out_json.unlink(missing_ok=True)
    return {
        "lddt": d.get("lddt"),
        "ilddt": d.get("ilddt"),
        "tm_score": d.get("tm_score"),
        "ics": d.get("ics"),
        "ips": d.get("ips"),
        "status": d.get("status", "ok"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--target", required=True, help="CASP target id used to find files in a --models directory (e.g. R2341, M2415)"
    )
    ap.add_argument(
        "--models",
        type=Path,
        nargs="+",
        required=True,
        help="Submission files, or directories holding <TARGET>TS* / <TARGET>_DASLAB_*.pdb files",
    )
    ap.add_argument("--gt", type=Path, required=True, help="Ground truth PDB")
    ap.add_argument("--out", type=Path, required=True, help="Output TSV")
    ap.add_argument("--no-stereo", action="store_true", help="Disable LDDT stereochemistry filtering (else ON)")
    ap.add_argument(
        "--work-dir", type=Path, default=None, help="Where the split models go (default: a new temporary directory)"
    )
    args = ap.parse_args()

    work_dir = args.work_dir or Path(tempfile.mkdtemp(prefix="ost_score_"))
    work_dir.mkdir(parents=True, exist_ok=True)
    pdbs = []
    for p in args.models:
        if p.is_dir():
            pdbs += sorted(
                f
                for pat in (f"{args.target}TS*", f"{args.target}_DASLAB_*.pdb")
                for f in p.glob(pat)
                if f.is_file() and not f.name.endswith(".draft.pdb")
            )
        elif p.is_file():
            pdbs.append(p)
        else:
            sys.exit(f"--models: no such file or directory: {p}")
    if not pdbs:
        sys.exit(f"no submission files for {args.target} in {[str(p) for p in args.models]}")
    rows = ["submission\trank\tlddt\tilddt\ttm_score\tics\tips\tstatus"]
    for pdb in pdbs:
        sub = pdb.stem if pdb.suffix == ".pdb" else pdb.name
        models = split_models(pdb, work_dir / sub)
        if not models:
            sys.exit(f"{pdb}: no MODEL records with ATOM / HETATM lines")
        for i, m in models:
            r = ost_score(m, args.gt, args.no_stereo)

            def fmt(x):
                return f"{x:.4f}" if isinstance(x, (int, float)) else "nan"

            row = "\t".join(
                [
                    sub,
                    str(i),
                    fmt(r.get("lddt")),
                    fmt(r.get("ilddt")),
                    fmt(r.get("tm_score")),
                    fmt(r.get("ics")),
                    fmt(r.get("ips")),
                    r.get("status", "?"),
                ]
            )
            rows.append(row)
            print(row, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(rows) + "\n")
    print(f"==> {args.out}", flush=True)


if __name__ == "__main__":
    main()
