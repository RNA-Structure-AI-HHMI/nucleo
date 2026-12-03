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

"""Validation in two tiers.

HERMETIC (`run_hermetic`): synthetic structures, no external data. Covers the
correspondence stage, TM, RMSD and the failure policy.

DATA-BACKED (`run_data`): needs real reference files. OST is chemistry-aware:
it runs stereochemistry checks against the CCD, so a synthetic residue with a
handful of invented atoms makes it abort ("need at least one array to
concatenate") no matter how good the geometry is. You cannot validate a
chemistry-aware tool with fake chemistry, so every lDDT check lives here. It
reads two references shipped in benchmark/data/gt/internal/.
"""

from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path

import gemmi
import numpy as np

from . import prep
from .contract import Status
from .score import score_pair

RNG = np.random.default_rng(20260909)


def _helix(n: int, seq: str | None = None, *, chain="A", start=1, o2prime: bool = True) -> gemmi.Chain:
    """A-form-ish backbone; enough atoms per residue for lDDT to be meaningful."""
    seq = seq or "".join(RNG.choice(list("ACGU"), n))
    ch = gemmi.Chain(chain)
    for i, base in enumerate(seq):
        t = i * 0.55
        r = gemmi.Residue()
        r.name, r.seqid, r.het_flag = base, gemmi.SeqId(start + i, " "), "A"
        # O2' is not decoration: the reference-side RNA test requires a 2'-OH to
        # keep DNA out of the ground truth, so a fixture without one loads as
        # "no RNA residues" and every hermetic check fails.
        atoms = [("P", 9.5, 0.0), ("C1'", 8.0, 0.6), ("C3'", 8.6, 0.2), ("N1", 6.2, 0.9), ("C4", 5.4, 1.2)]
        if o2prime:
            atoms.insert(3, ("O2'", 8.3, 1.1))
        for nm, dr, dz in atoms:
            a = gemmi.Atom()
            a.name, a.element, a.occ, a.b_iso = nm, gemmi.Element("C"), 1.0, 30.0
            a.pos = gemmi.Position(dr * math.cos(t), dr * math.sin(t), 2.8 * i + dz)
            r.add_atom(a)
        ch.add_residue(r)
    return ch


def _write(chains, path: Path) -> Path:
    st = gemmi.Structure()
    st.add_model(gemmi.Model("1"))
    for c in chains:
        st[0].add_chain(c)
    st.setup_entities()
    st.make_mmcif_document().write_file(str(path))
    return path


def _transform(ch: gemmi.Chain, R: np.ndarray, t: np.ndarray, cid=None) -> gemmi.Chain:
    out = gemmi.Chain(cid or ch.name)
    for r in ch:
        nr = gemmi.Residue()
        nr.name, nr.seqid, nr.het_flag = r.name, r.seqid, "A"
        for a in r:
            v = R @ np.array([a.pos.x, a.pos.y, a.pos.z]) + t
            na = gemmi.Atom()
            na.name, na.element, na.occ, na.b_iso = a.name, a.element, 1.0, 30.0
            na.pos = gemmi.Position(*v)
            nr.add_atom(na)
        out.add_residue(nr)
    return out


def _rand_rotation() -> np.ndarray:
    q, _ = np.linalg.qr(RNG.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


CHECKS: list[tuple[str, str]] = []


def _chk(name: str, ok: bool, detail: str = "") -> bool:
    CHECKS.append((name, "PASS" if ok else f"FAIL {detail}"))
    return ok


def run_hermetic() -> bool:
    tmp = Path(tempfile.mkdtemp(prefix="scoring_selftest_"))
    seq = "".join(RNG.choice(list("ACGU"), 40))
    ref_ch = _helix(40, seq)
    ref = _write([ref_ch], tmp / "ref.cif")
    ok = True

    # 1. Identity.
    r = score_pair(ref, ref)
    ok &= _chk(
        "identity: TM == 1",
        r.tm.is_ok and abs(r.tm.value - 1.0) < 1e-3,
        f"{r.tm.value} {r.tm.status.value} {r.tm.detail}",
    )
    ok &= _chk(
        "identity: RMSD == 0", r.rmsd_c1p_kabsch.is_ok and r.rmsd_c1p_kabsch.value < 1e-3, str(r.rmsd_c1p_kabsch.value)
    )
    ok &= _chk("identity: coverage == 1", abs(r.coverage - 1.0) < 1e-9, str(r.coverage))
    ok &= _chk("identity: Seq_ID == 1", r.tm_seqid.is_ok and abs(r.tm_seqid.value - 1.0) < 1e-9, str(r.tm_seqid.value))

    # 2. Rigid-transform invariance: a rotated+translated copy is the same structure.
    moved = _write([_transform(ref_ch, _rand_rotation(), RNG.normal(scale=25, size=3))], tmp / "moved.cif")
    r2 = score_pair(moved, ref)
    ok &= _chk("rigid transform: TM unchanged", r2.tm.is_ok and abs(r2.tm.value - 1.0) < 1e-3, str(r2.tm.value))
    ok &= _chk(
        "rigid transform: RMSD == 0",
        r2.rmsd_c1p_kabsch.is_ok and r2.rmsd_c1p_kabsch.value < 1e-3,
        str(r2.rmsd_c1p_kabsch.value),
    )

    # 3. Chirality guard: a mirrored copy must NOT score as the original.
    mirrored = _write([_transform(ref_ch, np.diag([1.0, 1.0, -1.0]), np.zeros(3))], tmp / "mirror.cif")
    r3 = score_pair(mirrored, ref)
    ok &= _chk(
        "chirality: mirror RMSD > 1 A",
        r3.rmsd_c1p_kabsch.is_ok and r3.rmsd_c1p_kabsch.value > 1.0,
        str(r3.rmsd_c1p_kabsch.value),
    )

    # 4. Offset numbering: the model numbers the full construct, the reference the
    #    resolved subset.
    full = _helix(60, "".join(RNG.choice(list("ACGU"), 10)) + seq + "".join(RNG.choice(list("ACGU"), 10)), start=1)
    r4 = score_pair(_write([full], tmp / "offset.cif"), ref)
    ok &= _chk(
        "offset numbering: TM still 1",
        r4.tm.is_ok and abs(r4.tm.value - 1.0) < 1e-3,
        f"{r4.tm.value} {r4.tm.status.value} {r4.tm.detail}",
    )
    ok &= _chk("offset numbering: coverage == 1", abs(r4.coverage - 1.0) < 1e-9, str(r4.coverage))

    # 5. Homodimer with a swapped chain assignment. The identity-mapping trap.
    R = _rand_rotation()
    dim_a, dim_b = _helix(30, seq[:30], chain="A"), None
    dim_b = _transform(dim_a, R, np.array([40.0, 0, 0]), cid="B")
    ref2 = _write([dim_a, dim_b], tmp / "dimer_ref.cif")
    swapped = _write(
        [_transform(dim_b, np.eye(3), np.zeros(3), cid="A"), _transform(dim_a, np.eye(3), np.zeros(3), cid="B")],
        tmp / "dimer_swapped.cif",
    )
    r5 = score_pair(swapped, ref2)
    ok &= _chk(
        "homodimer swap: TM == 1",
        r5.tm.is_ok and abs(r5.tm.value - 1.0) < 1e-2,
        f"{r5.tm.value} {r5.tm.status.value} {r5.tm.detail}",
    )
    ok &= _chk("homodimer: both chains scored", r5.n_ref_res == 60, str(r5.n_ref_res))
    # The metric the geometric tiebreak exists for. TM survives a wrong chain
    # assignment because USalign runs its own chain search; our Kabsch RMSD does
    # not, so it is the one that reads a large number under the identity mapping.
    ok &= _chk(
        "homodimer swap: RMSD == 0 via geometric tiebreak",
        r5.rmsd_c1p_kabsch.is_ok and r5.rmsd_c1p_kabsch.value < 1e-2,
        f"rmsd={r5.rmsd_c1p_kabsch.value} src={r5.chain_map_source} flags={r5.flags}",
    )

    # 6. A collapsed model is scoreable and flagged, not refused. Collapse to a
    # NON-origin point: at exactly (0,0,0) every atom looks like an unresolved
    # sentinel and is stripped instead, which is a different pathology (checked
    # separately below).
    bad = _helix(40, seq)  # full coverage: only degeneracy under test
    for r_ in bad:
        for a in r_:
            a.pos = gemmi.Position(10.0, 10.0, 10.0)
    r6 = score_pair(_write([bad], tmp / "collapsed.cif"), ref)
    ok &= _chk(
        "collapsed model: flagged, TM still reported",
        r6.tm.is_ok and any(f.startswith("DEGENERATE_MODEL_GEOMETRY") for f in r6.flags),
        f"tm={r6.tm.value} {r6.tm.status.value} flags={r6.flags}",
    )
    ok &= _chk("collapsed model: interface metrics withheld", not r6.dockq.is_ok, r6.dockq.status.value)

    allzero = _helix(40, seq)
    for r_ in allzero:
        for a in r_:
            a.pos = gemmi.Position(0.0, 0.0, 0.0)
    r6b = score_pair(_write([allzero], tmp / "all_origin.cif"), ref)
    ok &= _chk("all-origin model: nothing left to score", r6b.tm.status is Status.INPUT_TOO_SHORT, r6b.tm.status.value)

    # A nucleotide-like ligand (SAM, GTP) has a ribose C1' and so reads as a
    # 1-residue RNA chain. It must be dropped, not fail the target.
    lig = _helix(3, "ACG", chain="L")
    while len(lig) > 1:
        del lig[1]
    withlig = _write([_helix(40, seq), lig], tmp / "with_ligand.cif")
    r8 = score_pair(withlig, ref)
    ok &= _chk(
        "ligand-like 1-residue chain: dropped, target still scored",
        r8.tm.is_ok and abs(r8.tm.value - 1.0) < 1e-3 and any(f.startswith("SHORT_CHAINS_DROPPED") for f in r8.flags),
        f"tm={r8.tm.value} {r8.tm.status.value} flags={r8.flags}",
    )

    # A couple of mismatched residues is an alignment wobble, not a different
    # molecule. The pairs scored are identical by construction either way.
    mut = list(seq)
    mut[7] = "A" if mut[7] != "A" else "C"
    mut[19] = "G" if mut[19] != "G" else "U"
    r9 = score_pair(_write([_helix(40, "".join(mut))], tmp / "two_mut.cif"), ref)
    ok &= _chk(
        "two mismatched residues: scored, identity reported",
        r9.tm.is_ok and r9.identity < 1.0 and r9.coverage > 0.9,
        f"tm={r9.tm.value} identity={r9.identity} cov={r9.coverage}",
    )

    # A reference the model covers only partially is INCOMPLETE, not wrong: the
    # pairs found are exact. A fragmented reference of a long construct has this
    # shape (coverage 0.86).
    partial = _helix(40, seq)
    for _ in range(5):
        del partial[18]
    r10 = score_pair(_write([partial], tmp / "partial.cif"), ref)
    ok &= _chk(
        "86% coverage: scored, flagged incomplete",
        r10.tm.is_ok and 0.85 <= r10.coverage < 0.90 and "COVERAGE_INCOMPLETE" in r10.flags,
        f"tm={r10.tm.value} {r10.tm.status.value} cov={r10.coverage}",
    )

    # DNA must not enter the REFERENCE (it shares C1' with RNA), and O2' must not
    # be required on the MODEL side.
    dna = _helix(12, "ACGUACGUACGU", chain="D", o2prime=False)
    mixed_ref = _write([_helix(40, seq), dna], tmp / "rna_plus_dna_ref.cif")
    r11 = score_pair(_write([_helix(40, seq)], tmp / "rna_only_model.cif"), mixed_ref)
    ok &= _chk(
        "DNA excluded from the reference (RNA-only scope)",
        r11.n_ref_res == 40 and abs(r11.coverage - 1.0) < 1e-9,
        f"n_ref_res={r11.n_ref_res} (expected 40) cov={r11.coverage}",
    )
    # ... and a MODEL residue missing O2' is still scored: requiring it would
    # penalise only the methods that omit it.
    r12 = score_pair(_write([_helix(40, seq, o2prime=False)], tmp / "model_no_o2prime.cif"), ref)
    ok &= _chk(
        "model missing O2' is still scored (no method penalty)",
        r12.tm.is_ok and abs(r12.coverage - 1.0) < 1e-9,
        f"tm={r12.tm.value} {r12.tm.status.value} cov={r12.coverage}",
    )

    nan_ch = _helix(20)
    nan_ch[0][0].pos = gemmi.Position(float("nan"), 0.0, 0.0)
    r7 = score_pair(_write([nan_ch], tmp / "nan.cif"), ref)
    ok &= _chk("NaN coordinate: rejected", r7.tm.status is Status.NON_FINITE_COORDINATE, r7.tm.status.value)

    r8 = score_pair(tmp / "does_not_exist.cif", ref)
    ok &= _chk("missing model: rejected", r8.tm.status is Status.MISSING_MODEL, r8.tm.status.value)

    # 7. Wrong molecule: a different sequence must fail the identity floor rather
    #    than quietly scoring an off-register alignment.
    other = _write([_helix(40, "".join(RNG.choice(list("ACGU"), 40)))], tmp / "other.cif")
    r9 = score_pair(other, ref)
    ok &= _chk(
        "wrong sequence: not silently scored",
        (not r9.tm.is_ok) or r9.identity >= 0.98,
        f"identity={r9.identity:.3f} tm={r9.tm.value}",
    )

    # 8. CASP submission shapes gemmi rejects: no filename extension, and two
    # MODEL records with no ENDMDL. score_pair must score both, not lose the row.
    pdb = tmp / "ref.pdb"
    st = gemmi.read_structure(str(ref))
    st.setup_entities()
    pdb.write_text(st.make_pdb_string())
    # The submission shape: ATOM/TER records only, no END and no ENDMDL.
    # Leaving gemmi's END in the body makes it stop there and never see state 2.
    body = "".join(
        ln + "\n"
        for ln in pdb.read_text().splitlines()
        if ln[:6] in ("ATOM  ", "HETATM", "TER   ") or ln.startswith("TER")
    )
    doubled = tmp / "casp_submission_no_ext"
    doubled.write_text("MODEL        1\n" + body + "MODEL        2\n" + body)
    r = score_pair(doubled, ref)
    ok &= _chk(
        "extensionless 2-MODEL PDB: first model scored",
        r.tm.is_ok and abs(r.tm.value - 1.0) < 1e-3,
        f"{r.tm.value} {r.tm.status.value} {r.tm.detail}",
    )
    ok &= _chk(
        "2-MODEL PDB: dropped state is flagged, not silent",
        any(f.startswith("EXTRA_STATES_DROPPED_MODEL") for f in r.flags),
        str(r.flags),
    )

    # 9. An unparseable file must still be a typed failure, never an exception
    # that escapes score_pair.
    junk = tmp / "junk_not_a_structure"
    junk.write_text("this is not a structure\n" * 20)
    r = score_pair(junk, ref)
    ok &= _chk(
        "unparseable input: typed failure, no exception",
        (not r.tm.is_ok) and r.tm.status is Status.PARSE_FAILED,
        f"{r.tm.status.value} {r.tm.detail}",
    )

    return _report(ok, "HERMETIC")


def _report(ok: bool, tier: str) -> bool:
    width = max(len(n) for n, _ in CHECKS)
    print(f"\n{'check':{width}s}  result")
    for n, s in CHECKS:
        print(f"{n:{width}s}  {s}")
    print(f"\n{tier}: {sum(1 for _, s in CHECKS if s == 'PASS')}/{len(CHECKS)} passed")
    return ok


# public references shipped in the repository: a monomer and a homodimer, both with origin sentinels
GT = Path(__file__).resolve().parents[1] / "data" / "gt" / "internal"


def run_data() -> bool:
    """Checks that need chemically valid residues, i.e. everything touching OST."""
    CHECKS.clear()
    ok = True
    mono, dimer = GT / "mol9.pdb", GT / "mol11bamhidimer.pdb"
    if not mono.exists():
        # A skip is not a pass: this tier is the ONLY coverage of OST, and a
        # skipped tier must not read like a clean run. Set SELFTEST_ALLOW_SKIP=1
        # to downgrade it deliberately.
        msg = f"data tier CANNOT RUN: {mono} not found"
        if os.environ.get("SELFTEST_ALLOW_SKIP") == "1":
            print(f"{msg} -- skipped by SELFTEST_ALLOW_SKIP=1")
            return True
        print(msg)
        print(
            "  nothing touching OpenStructure was tested. "
            "Re-run in a checkout that has benchmark/data/gt/, or set "
            "SELFTEST_ALLOW_SKIP=1 if you accept that."
        )
        return False
    tmp = Path(tempfile.mkdtemp(prefix="scoring_data_"))

    def as_model(gt: Path, name: str) -> Path:
        """A sentinel-free copy of the reference, to use as a perfect model.

        The references carry unresolved-atom sentinels at the origin. prep
        strips origin atoms from models and references
        alike, so stripping them here first is what makes "identity" mean
        identity on the coordinates that are actually compared.
        """
        st = prep.load(gt, is_reference=True)
        out = tmp / name
        prep.write_cif([(c.cid, [(r.seqid.num, r) for r in c.residues]) for c in st.chains], out, canonical_names=False)
        return out

    r = score_pair(as_model(mono, "mono_model.cif"), mono)
    ok &= _chk("real monomer identity: TM == 1", r.tm.is_ok and abs(r.tm.value - 1.0) < 1e-3, str(r.tm.value))
    ok &= _chk(
        "real monomer identity: lDDT == 1",
        r.lddt_ost.is_ok and r.lddt_ost.value > 0.99,
        f"{r.lddt_ost.value} {r.lddt_ost.status.value} {r.lddt_ost.detail}",
    )
    ok &= _chk(
        "real monomer identity: RMSD == 0",
        r.rmsd_c1p_kabsch.is_ok and r.rmsd_c1p_kabsch.value < 1e-3,
        str(r.rmsd_c1p_kabsch.value),
    )
    ok &= _chk(
        "monomer: iLDDT NOT_APPLICABLE (never 0.0)",
        r.ilddt_ost.status is Status.NOT_APPLICABLE and r.ilddt_ost.value is None,
        f"{r.ilddt_ost.value} {r.ilddt_ost.status.value}",
    )
    ok &= _chk(
        "monomer: DockQ NOT_APPLICABLE (never 0.0)",
        r.dockq.status is Status.NOT_APPLICABLE and r.dockq.value is None,
        f"{r.dockq.value} {r.dockq.status.value}",
    )

    ok &= _chk("homodimer reference present", dimer.exists(), str(dimer))
    if dimer.exists():
        r2 = score_pair(as_model(dimer, "dimer_model.cif"), dimer)
        ok &= _chk("real homodimer identity: TM == 1", r2.tm.is_ok and abs(r2.tm.value - 1.0) < 1e-3, str(r2.tm.value))
        ok &= _chk(
            "real homodimer identity: lDDT == 1",
            r2.lddt_ost.is_ok and r2.lddt_ost.value > 0.99,
            f"{r2.lddt_ost.value} {r2.lddt_ost.status.value}",
        )
        ok &= _chk("homodimer: iLDDT is a number", r2.ilddt_ost.is_ok, r2.ilddt_ost.status.value)
        ok &= _chk("homodimer: both chains scored", r2.n_ref_chains == 2, str(r2.n_ref_chains))
    return _report(ok, "DATA")


if __name__ == "__main__":
    a = run_hermetic()
    b = run_data()
    raise SystemExit(0 if (a and b) else 1)
