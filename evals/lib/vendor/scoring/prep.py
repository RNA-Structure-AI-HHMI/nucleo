# Copied from benchmark/scoring/prep.py by evals/lib/vendor/sync.py. Do not edit here: re-copy. Never run its main().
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

"""Load structures, select the RNA, precheck the geometry, write the files the tools read.

The comments name the failure each rule guards against.
"""

from __future__ import annotations

import dataclasses
import math
import os
import tempfile
from pathlib import Path

import gemmi
import numpy as np

from .contract import Status

CANON = {"A", "C", "G", "U"}
ORIGIN_TOL = 1e-6
MIN_CHAIN_RES = 3  # USalign refuses "Sequence is too short <3!"
RG_FLOOR = 2.0  # A; below this the model has collapsed to a point


class PrepError(Exception):
    def __init__(self, status: Status, detail: str):
        super().__init__(f"{status.value}: {detail}")
        self.status = status
        self.detail = detail


@dataclasses.dataclass
class Chain:
    """One polymer chain as loaded: residue names, reference numbering (seqids) and the gemmi residues, in order."""
    cid: str
    resnames: list[str]
    seqids: list[int]
    residues: list  # gemmi.Residue

    @property
    def seq(self) -> str:
        # Fall back to atom-based inference only for residues the name tables
        # cannot place; a known name always wins.
        out = []
        for n, r in zip(self.resnames, self.residues):
            c = one_letter(n)
            out.append(c if c != "N" else letter_from_atoms(r))
        return "".join(out)

    def __len__(self) -> int:
        return len(self.residues)


@dataclasses.dataclass
class Structure:
    """One loaded structure: its RNA chains and what loading removed (origin atoms, extra models, short chains)."""
    path: Path
    chains: list[Chain]
    n_origin_stripped: int = 0
    stripped: dict[str, int] = dataclasses.field(default_factory=dict)
    has_modified: bool = False
    n_states_dropped: int = 0
    dropped_short_chains: dict = dataclasses.field(default_factory=dict)

    @property
    def n_res(self) -> int:
        return sum(len(c) for c in self.chains)


def letter_from_atoms(res) -> str:
    """Parent base inferred from the base-ring atoms, when the NAME is unknown.

    A hand-maintained alias table always lags the CCD. gemmi tabulates B8H
    (1-methylpseudouridine: `type: RNA linking`, a 1-methyl-pyrimidine-2,4-dione
    C-nucleoside) with `one_letter_code = ' '` and `is_nucleic_acid() = False`. Unmapped residues become 'N' and `_align_pair`
    drops every 'N' pair, so a reference rich in B8H would fall below the
    coverage floor.

    The ring atoms settle it without knowing the name: a purine carries N9 and C8,
    and A vs G is N6 vs O6; a pyrimidine carries N1 and C2, and C vs U is N4 vs O4.
    Works for a C-glycoside like B8H, where the sugar attaches at C5 rather than N1.
    """
    names = {a.name for a in res}
    if {"N9", "C8"} & names:
        return "A" if "N6" in names else ("G" if "O6" in names else "N")
    if {"N1", "C2"} <= names:
        return "C" if "N4" in names else ("U" if "O4" in names else "N")
    return "N"


def one_letter(resname: str) -> str:
    """Parent base for a residue name, so modified nucleotides align to canonicals.

    `gemmi.find_tabulated_residue(...).is_nucleic_acid()` returns False for B8H,
    CBV and even 5MC, so filtering on that, or on `name in {A,C,G,U}`, deletes
    modified residues.
    """
    n = resname.strip().upper()
    if n in CANON:
        return n
    info = gemmi.find_tabulated_residue(n)
    if info is not None:
        p = (info.one_letter_code or "").upper()
        if p in CANON:
            return p
    # Nucleo/PDB conventions for the common aliases
    return {
        "RA": "A",
        "RC": "C",
        "RG": "G",
        "RU": "U",
        "5MC": "C",
        "PSU": "U",
        "5MU": "U",
        "1MA": "A",
        "7MG": "G",
        "2MG": "G",
        "OMG": "G",
        "OMC": "C",
        "H2U": "U",
        "4SU": "U",
    }.get(n, "N")


def _is_rna_residue(res, *, is_reference: bool) -> bool:
    """RNA by chemistry, and the test is deliberately ASYMMETRIC.

    Both RNA and DNA carry a C1', so "has a C1'" admits DNA. On a protein-DNA-RNA
    complex that scores the deoxy residues as RNA, outside this module's RNA-only
    scope, and makes the same target measure different molecules depending on
    the checkpoint (`rnaonly` members drop DNA at inference, `complex` members
    predict it).

    Requiring the 2'-OH fixes it on the REFERENCE side (no deoxy residue has one,
    and a modified ribonucleotide like B8H does). It must NOT be required on the
    MODEL side: some predictors omit O2' on a small fraction of residues, so a
    symmetric rule would cut their coverage and not that of other methods. Model
    DNA has no reference counterpart, and the alignment drops it.
    """
    if res.find_atom("C1'", "*") is None:
        return False
    if is_reference and res.find_atom("O2'", "*") is None:
        return False
    return True


def _sniff_format(path: Path):
    """CASP submission files have no extension, so gemmi cannot infer a format."""
    head = path.read_text(errors="replace")[:4096]
    if head.lstrip().startswith("data_"):
        return gemmi.CoorFormat.Mmcif
    for ln in head.splitlines():
        if ln[:6] in ("ATOM  ", "HETATM", "MODEL ", "HEADER", "REMARK", "SEQRES", "CRYST1"):
            return gemmi.CoorFormat.Pdb
    return gemmi.CoorFormat.Unknown


def _read_structure(path: Path) -> tuple:
    """Returns (structure, extra_states_discarded_during_recovery).

    Two shapes gemmi rejects that CASP submissions have: no filename extension,
    and MODEL records with no ENDMDL (two concatenated models). load() keeps only
    the first model, so this function recovers both instead of losing the row.
    """
    try:
        return gemmi.read_structure(str(path)), 0
    except RuntimeError as e:
        err = str(e)
    fmt = _sniff_format(path)
    if fmt != gemmi.CoorFormat.Unknown:
        try:
            return gemmi.read_structure(str(path), format=fmt), 0
        except RuntimeError as e:
            err = str(e)
    lines = path.read_text(errors="replace").splitlines(keepends=True)
    starts = [i for i, ln in enumerate(lines) if ln.startswith("MODEL ")]
    if "ENDMDL" not in err or len(starts) < 2 or fmt != gemmi.CoorFormat.Pdb:
        raise PrepError(Status.PARSE_FAILED, f"{path.name}: {err}") from None
    fd, tmp = tempfile.mkstemp(suffix=".pdb")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.writelines(lines[: starts[1]])
            fh.write("ENDMDL\nEND\n")
        # The truncation discards the later states, so count them here: load()
        # can no longer see them to count them itself.
        return gemmi.read_structure(tmp), len(starts) - 1
    except RuntimeError as e2:
        raise PrepError(Status.PARSE_FAILED, f"{path.name}: {e2}") from None
    finally:
        os.unlink(tmp)


def load(path: Path, *, is_reference: bool) -> Structure:
    """FIRST state, RNA only, altlocs resolved, hydrogens dropped, sentinels stripped."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        raise PrepError(Status.MISSING_REFERENCE if is_reference else Status.MISSING_MODEL, f"{path} missing or empty")
    st, n_recovery_dropped = _read_structure(path)
    st.setup_entities()
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    # POLICY: one state per structure. When a file carries several (an NMR
    # ensemble, or two concatenated conformers), we take the FIRST and record how
    # many we dropped. Conformers shipped as separate FILES are a caller-side
    # choice we do not make; the evaluation references are single-state.
    n_states_dropped = n_recovery_dropped + (len(st) - 1 if len(st) > 1 else 0)
    while len(st) > 1:
        del st[1]

    stripped: dict[str, int] = {}
    n_origin = 0
    chains: list[Chain] = []
    has_mod = False
    for ch in st[0]:
        keep_res, keep_names, keep_ids = [], [], []
        for r in ch:
            # A ligand deposited in the RNA's chain (2GIS: SAM as residue A301) is merged into it by gemmi and has a
            # C1': it is non-polymer after setup_entities, so it is dropped here, not scored as an extra nucleotide.
            if r.entity_type == gemmi.EntityType.NonPolymer or not _is_rna_residue(r, is_reference=is_reference):
                stripped[r.name.strip()] = stripped.get(r.name.strip(), 0) + 1
                continue
            nm = r.name.strip().upper()
            if nm not in CANON:
                has_mod = True
            # Unresolved-atom sentinels sit at exactly the origin. Many cryo-EM
            # references carry them, and read as coordinates they inflate the RMSD.
            # Models get the same treatment rather than a rejection: some CASP
            # submissions place only P/OP1/OP2 of residue 1 there (a dropped
            # 5'-phosphate, not a broken fold), and CASP scores them. The
            # distinct-coordinate and radius-of-gyration prechecks still catch a
            # collapsed model.
            drop = [
                a for a in r if abs(a.pos.x) < ORIGIN_TOL and abs(a.pos.y) < ORIGIN_TOL and abs(a.pos.z) < ORIGIN_TOL
            ]
            if drop:
                n_origin += len(drop)
                nr = gemmi.Residue()
                nr.name, nr.seqid, nr.het_flag = r.name, r.seqid, "A"
                for a in r:
                    if a not in drop:
                        nr.add_atom(a)
                r = nr
            if len(r) == 0:
                continue
            keep_res.append(r)
            keep_names.append(r.name.strip().upper())
            keep_ids.append(r.seqid.num)
        if keep_res:
            chains.append(Chain(ch.name, keep_names, keep_ids, keep_res))

    # A nucleotide-like LIGAND has a ribose C1' and so passes the RNA test: a
    # model can carry SAM or GTP as a 1-residue chain. Left in, it trips the
    # short-chain precheck and fails the whole target. It has no counterpart in
    # an RNA-only reference, so drop any chain too short to score and flag it.
    dropped_short = {c.cid: len(c) for c in chains if len(c) < MIN_CHAIN_RES}
    chains = [c for c in chains if len(c) >= MIN_CHAIN_RES]
    if not chains:
        raise PrepError(Status.INPUT_TOO_SHORT, f"{path}: no RNA residues")
    return Structure(path, chains, n_origin, stripped, has_mod, n_states_dropped, dropped_short)


def precheck(s: Structure, *, is_reference: bool) -> list[str]:
    """Refuse inputs that downstream tools would silently absorb.

    Both USalign and OST accept NaN coordinates without complaint (TM unchanged,
    rc 0; OST lddt 0.801 vs 0.802, status SUCCESS), so those stay fatal.

    Collapsed geometry is different, and only fatal in a REFERENCE. A collapsed
    MODEL gets valid low numbers out of both tools (CASP16 publishes such an
    lDDT 0.000 as a real value). Withholding true zeros biases a reported mean
    upward, so this returns a flag and score_pair drops only the interface
    metrics, which a collapse can flatter.
    """
    seen: set[tuple[str, int]] = set()
    xyz = []
    for c in s.chains:
        if len(c) < MIN_CHAIN_RES:
            raise PrepError(Status.INPUT_TOO_SHORT, f"chain {c.cid} has {len(c)} residues (<{MIN_CHAIN_RES})")
        for r in c.residues:
            key = (c.cid, r.seqid.num)
            if key in seen:
                raise PrepError(Status.DUPLICATE_RESIDUE_KEY, f"{c.cid}/{r.seqid.num} twice")
            seen.add(key)
            for a in r:
                if not (math.isfinite(a.pos.x) and math.isfinite(a.pos.y) and math.isfinite(a.pos.z)):
                    raise PrepError(Status.NON_FINITE_COORDINATE, f"{c.cid}/{r.seqid.num}/{a.name}")
                xyz.append((a.pos.x, a.pos.y, a.pos.z))

    P = np.asarray(xyz)
    flags: list[str] = []
    rg = float(np.sqrt(((P - P.mean(0)) ** 2).sum(1).mean()))
    if rg < RG_FLOOR:
        if is_reference:
            raise PrepError(Status.DEGENERATE_GEOMETRY, f"radius of gyration {rg:.2f} A")
        flags.append(f"DEGENERATE_MODEL_GEOMETRY:rg={rg:.2f}A")
    n_distinct = len({tuple(np.round(p, 3)) for p in P})
    if n_distinct < 0.9 * len(P):
        if is_reference:
            raise PrepError(Status.DEGENERATE_GEOMETRY, f"only {n_distinct}/{len(P)} distinct coordinates")
        flags.append(f"DEGENERATE_MODEL_GEOMETRY:{n_distinct}/{len(P)}_distinct")
    return flags


def write_cif(chains: list[tuple[str, list[tuple[int, object]]]], dst: Path, *, canonical_names: bool) -> None:
    """Write via gemmi. Never build PDB records by hand.

    PDB is column-sensitive (resName 18-20, chainID 22) and USalign's
    `-atom " C1'"` matches columns 13-16 verbatim, so a left-justified atom name
    silently matches nothing and returns TM 0. mmCIF sidesteps the whole class,
    and also the hybrid-36 overflow above 9999 residues.
    """
    out = gemmi.Structure()
    out.add_model(gemmi.Model("1"))
    for cid, items in chains:
        nc = gemmi.Chain(cid)
        for num, r in items:
            nr = gemmi.Residue()
            if canonical_names:
                # Same fallback as Chain.seq, or the on-register file carries 'N'
                # where the sequence carried a real base and USalign's Seq_ID
                # assertion fails.
                c = one_letter(r.name)
                nr.name = c if c != "N" else letter_from_atoms(r)
            else:
                nr.name = r.name
            nr.seqid = gemmi.SeqId(num, " ")
            nr.het_flag = "A"
            for a in r:
                nr.add_atom(a)
            nc.add_residue(nr)
        out[0].add_chain(nc)
    out.setup_entities()
    dst = Path(dst)
    doc = out.make_mmcif_document()
    doc.write_file(str(dst))
