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

"""Shared helpers for the selection gates and per-run score columns.

Structure parsing (PDB or mmCIF, through gemmi), residue selections, distances, Kabsch superposition, a
strict DSSR runner with chain-aware parsers, and the pool plumbing every tool shares: inputs from positional
files or a pool.tsv (pred_id, pdb_path), one output row per structure, and a non-zero exit when any
structure fails (a failed detector must never read as "feature absent").

Selections: comma-separated `CHAIN:LO-HI`, `CHAIN:N` or `CHAIN` (whole chain), in the file's author
numbering. The chain may be left out (`5-12`) when the structure has a single polymer chain.
"""

from __future__ import annotations

import csv
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import gemmi
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rna_detectors  # noqa: E402  (DSSR_BIN)

PURINE_RING = ("N9", "C8", "N7", "C5", "C6", "N1", "C2", "N3", "C4")
PYRIMIDINE_RING = ("N1", "C2", "N3", "C4", "C5", "C6")


@dataclass(eq=False)  # identity equality: residues are compared by object, not by coordinates
class Res:
    """One residue: chain, author number and insertion code, name, kind (nuc, protein or ligand) and its heavy
    atoms' coordinates and elements.
    """
    chain: str
    num: int
    icode: str
    name: str
    kind: str  # nuc / protein / ligand
    atoms: dict = field(default_factory=dict)  # atom name -> xyz (heavy atoms)
    elems: dict = field(default_factory=dict)  # atom name -> element symbol

    @property
    def key(self):
        return (self.chain, self.num)

    def label(self):
        return f"{self.chain}:{self.name}{self.num}{self.icode.strip()}"


def read(path) -> list:
    """Model 1 of a PDB or mmCIF file as residues in file order: heavy atoms, first altloc, no water."""
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    out = []
    for ch in st[0]:
        for r in ch:
            if r.is_water() or len(r) == 0:
                continue
            atoms = {a.name: np.array([a.pos.x, a.pos.y, a.pos.z]) for a in r}
            polymer = r.entity_type == gemmi.EntityType.Polymer or (
                r.entity_type == gemmi.EntityType.Unknown and r.het_flag == "A"
            )
            if polymer and "C1'" in atoms:
                kind = "nuc"
            elif polymer and "CA" in atoms:
                kind = "protein"
            else:
                kind = "ligand"
            out.append(
                Res(ch.name, r.seqid.num, r.seqid.icode, r.name, kind, atoms, {a.name: a.element.name for a in r})
            )
    if not out:
        raise ValueError(f"{path}: no residues")
    return out


def chain_ids(res, kinds=("nuc", "protein")) -> list:
    out = []
    for r in res:
        if r.kind in kinds and r.chain not in out:
            out.append(r.chain)
    return out


def chain_residues(res, chain, kinds=("nuc",)) -> list:
    return [r for r in res if r.chain == chain and r.kind in kinds]


def _parse_selection(spec):
    out = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        chain, _, rng = part.rpartition(":")
        if not chain and not re.fullmatch(r"-?\d+(--?\d+)?", rng):
            chain, rng = rng, ""  # bare chain id
        if not rng:
            out.append((chain or None, None, None))
            continue
        m = re.fullmatch(r"(-?\d+)(?:-(-?\d+))?", rng)
        if not m:
            raise ValueError(f"bad selection {part!r}: use CHAIN:LO-HI, CHAIN:N or CHAIN")
        lo = int(m.group(1))
        hi = int(m.group(2)) if m.group(2) is not None else lo
        out.append((chain or None, lo, hi))
    if not out:
        raise ValueError(f"empty selection {spec!r}")
    return out


def select(res, spec, kinds=("nuc", "protein", "ligand")) -> list:
    """Residues matching a selection string, in file order. Raises when nothing matches."""
    poly = chain_ids(res)
    picked = []
    for chain, lo, hi in _parse_selection(spec):
        if chain is None:
            if len(poly) != 1:
                raise ValueError(f"selection {spec!r} has no chain but the structure has chains {poly}")
            chain = poly[0]
        hit = [r for r in res if r.chain == chain and r.kind in kinds and (lo is None or lo <= r.num <= hi)]
        if not hit:
            raise ValueError(f"selection {chain}:{lo}-{hi} matches no residue")
        picked += [r for r in hit if r not in picked]
    return picked


def pick_one(res, spec) -> Res:
    """One residue by `CHAIN:NUM` or by residue name (which must occur exactly once)."""
    if ":" in spec or spec.lstrip("-").isdigit():
        hit = select(res, spec)
    else:
        hit = [r for r in res if r.name == spec]
    if len(hit) != 1:
        raise ValueError(
            f"{spec!r} matches {len(hit)} residues ({[r.label() for r in hit][:6]}); give one as CHAIN:NUM"
        )
    return hit[0]


def coords(res_list, names=None) -> np.ndarray:
    """Heavy-atom coordinates of the residues (only the atoms in `names` when given)."""
    P = [x for r in res_list for n, x in r.atoms.items() if names is None or n in names]
    return np.array(P).reshape(-1, 3)


def c1(res_list) -> np.ndarray:
    return coords([r for r in res_list if "C1'" in r.atoms], ("C1'",))


def min_dist(X, Y):
    """(closest distance, index in X, index in Y)."""
    d, j = cKDTree(Y).query(X)
    i = int(np.argmin(d))
    return float(d[i]), i, int(j[i])


def n_pairs_within(X, Y, r) -> int:
    """Number of (x, y) atom pairs at distance <= r."""
    if not len(X) or not len(Y):
        return 0
    return int(cKDTree(X).count_neighbors(cKDTree(Y), r))


def rg(X) -> float:
    return float(np.sqrt(((X - X.mean(0)) ** 2).sum(1).mean()))


def expected_rg(n) -> float:
    """Compact-RNA radius of gyration, 5.5 * N^(1/3) A (Hyeon, Dima and Thirumalai 2006)."""
    return 5.5 * n ** (1 / 3)


def kabsch(P, Q):
    """Rotation R and translation t that best map P onto Q (P @ R.T + t ~ Q), and the RMSD after the fit."""
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    t = qc - pc @ R.T
    rmsd = float(np.sqrt((((P @ R.T + t) - Q) ** 2).sum(1).mean()))
    return R, t, rmsd


def ring_plane(atoms, names):
    """(centroid, unit normal) of the named atoms, or (None, None) with fewer than 3 present."""
    P = np.array([atoms[n] for n in names if n in atoms])
    if len(P) < 3:
        return None, None
    c = P.mean(0)
    n = np.linalg.svd(P - c)[2][-1]
    return c, n / np.linalg.norm(n)


def base_ring(r: Res):
    """Ring atom names of a nucleotide base: the purine ring when N9 and C8 are present, else the pyrimidine."""
    return PURINE_RING if "N9" in r.atoms and "C8" in r.atoms else PYRIMIDINE_RING


def one_letter(r: Res) -> str:
    t = gemmi.find_tabulated_residue(r.name)
    return t.one_letter_code.upper() if t and t.one_letter_code.strip() else "N"


# ----------------------------- DSSR -----------------------------------------
def dssr_bin() -> str:
    b = rna_detectors.DSSR_BIN
    found = b if os.path.isfile(b) else shutil.which(b)
    if not found:
        raise RuntimeError(f"DSSR not found ({b!r}): set DSSR_BIN (site config) or put x3dna-dssr on PATH")
    return found


def run_dssr(path, extra=("--more",)) -> str:
    """DSSR text output for one structure, run in a private temp dir. Raises on any failure."""
    td = tempfile.mkdtemp(prefix="dssr_")
    out = os.path.join(td, "out.txt")
    try:
        r = subprocess.run(
            [dssr_bin(), f"-i={os.path.abspath(path)}", f"-o={out}", *extra], cwd=td, capture_output=True, timeout=600
        )
        if not os.path.exists(out):
            raise RuntimeError(
                f"DSSR wrote nothing for {path}: rc={r.returncode} {r.stderr.decode(errors='replace')[:300]}"
            )
        txt = open(out).read()
        if "List of" not in txt and "****" not in txt:
            raise RuntimeError(f"DSSR output for {path} has no sections")
        return txt
    finally:
        shutil.rmtree(td, ignore_errors=True)


_NT = re.compile(
    r"^(?:\d+:)?(?P<chain>[^.]+)\.(?:(?P<n1>[^/]+)/(?P<r1>-?\d+)|(?P<n2>.*?[A-Za-z_])(?P<r2>-?\d+))"
    r"(?:\^\w)?$"
)


def parse_nt(tok):
    """DSSR nucleotide token (A.G12, B.GTP1, A.5BU/7) -> (chain, name, num), or None."""
    m = _NT.match(tok)
    if not m:
        return None
    if m.group("n1") is not None:
        return m.group("chain"), m.group("n1"), int(m.group("r1"))
    return m.group("chain"), m.group("n2"), int(m.group("r2"))


def _section(txt, title_re):
    m = re.search(r"^List of \d+ " + title_re, txt, re.M)
    if not m:
        return []
    lines = []
    for ln in txt[m.end() :].splitlines()[1:]:
        if ln.startswith("****") or ln.startswith("List of"):
            break
        lines.append(ln)
    return lines


def dssr_pairs(txt) -> list:
    """Every DSSR base pair as ((chain, num), (chain, num))."""
    out = []
    for ln in _section(txt, r"base pairs?"):
        t = ln.split()
        if len(t) >= 3 and t[0].isdigit():
            a, b = parse_nt(t[1]), parse_nt(t[2])
            if a and b:
                out.append(((a[0], a[2]), (b[0], b[2])))
    return out


def dssr_stacks(txt) -> list:
    """DSSR stack columns (stacking outside stems), each an ordered list of (chain, name, num)."""
    out = []
    for ln in _section(txt, r"stacks?"):
        if "Nucleotides not involved" in ln:
            break
        m = re.match(r"\s*\d+\s+nts=\d+\s+\S+\s+(\S+)", ln)
        if m:
            col = [parse_nt(t) for t in m.group(1).split(",")]
            out.append([x for x in col if x])
    return out


def dssr_count(txt, word) -> int:
    """N from DSSR's `List of N <word>` header (0 when the section is absent)."""
    m = re.search(rf"^List of (\d+) {word}", txt, re.M)
    return int(m.group(1)) if m else 0


# ----------------------------- pool plumbing ---------------------------------
def add_io_args(ap):
    ap.add_argument("structures", nargs="*", help="PDB or mmCIF files")
    ap.add_argument("--pool", help="pool.tsv with pdb_path (and pred_id) columns, e.g. from build_pool.py")
    ap.add_argument("--out", default="-", help="output TSV (default stdout)")
    ap.add_argument("--workers", type=int, default=1)


def inputs(a) -> list:
    """[(pred_id, path)] from --pool and the positional files."""
    items = []
    if a.pool:
        with open(a.pool) as f:
            for row in csv.DictReader(f, delimiter="\t"):
                if "pdb_path" not in row:
                    sys.exit(f"ERROR {a.pool}: no pdb_path column")
                items.append((row.get("pred_id") or Path(row["pdb_path"]).stem, row["pdb_path"]))
    items += [(Path(p).stem, p) for p in a.structures]
    if not items:
        sys.exit("ERROR: no structures (give files or --pool)")
    missing = [p for _, p in items if not os.path.exists(p)]
    if missing:
        sys.exit(f"ERROR: {len(missing)} missing files, first {missing[0]}")
    return items


def _call(job):
    fn, pred_id, path, kw = job
    try:
        rows = fn(path, **kw)
        rows = rows if isinstance(rows, list) else [rows]
        return [{"pred_id": pred_id, "path": path, **r} for r in rows], None
    except Exception as e:
        return [], f"{pred_id}\t{path}\t{type(e).__name__}: {e}"


def run_all(fn, items, workers=1, **kw) -> list:
    """fn(path, **kw) -> dict or list of dicts for every input; exits 1 listing failures if any fail."""
    jobs = [(fn, pid, p, kw) for pid, p in items]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(_call, jobs, chunksize=4))
    else:
        res = [_call(j) for j in jobs]
    errs = [e for _, e in res if e]
    if errs:
        for e in errs[:10]:
            print("FAIL", e, file=sys.stderr)
        sys.exit(f"ERROR: {len(errs)} of {len(items)} structures failed; no table written")
    return [r for rows, _ in res for r in rows]


def fmt(v):
    if isinstance(v, float):
        return "NA" if np.isnan(v) else f"{v:.3f}"
    if v is None:
        return "NA"
    return str(v)


def write_tsv(rows, out="-"):
    """Write rows (dicts) as a TSV to `out` or stdout; the columns are the union of the rows' keys in first-seen
    order.
    """
    if not rows:
        sys.exit("ERROR: no rows")
    cols = list(rows[0])
    for r in rows[1:]:
        cols += [c for c in r if c not in cols]
    f = sys.stdout if out == "-" else open(out, "w")
    f.write("\t".join(cols) + "\n")
    for r in rows:
        f.write("\t".join(fmt(r.get(c)) for c in cols) + "\n")
    if f is not sys.stdout:
        f.close()
        print(f"wrote {out} ({len(rows)} rows)", file=sys.stderr)
