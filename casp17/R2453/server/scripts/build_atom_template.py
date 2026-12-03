#!/usr/bin/env python3
"""Build the ATOM-LEVEL template arm for R2453 / R2454.

Why. The C1'-only token-3D template pins the tetrad COLUMNS but carries no per-atom
geometry, and the pool shows a specific, systematic deficiency it cannot fix:
the 3'-outer tetrad area is 48.6 A^2 in our predictions versus 42.25 +- 0.44 A^2
measured over all 60 NMR frames (3 entries x 20 models) -- about 14 sigma out.
Tetrad area is a packing/proximity property, which is exactly what an atom template
controls (an atom template sets PROXIMITY; it cannot set base ORIENTATION).

Design decisions:
  - THREE slots = the three independent structure determinations 7Q6L / 7Q48 / 7QA2,
    not three frames of one entry. max_atom_templates = 3, and using three separate
    experiments is strictly more information than three correlated frames of one.
    (Per-entry frame spread of the core is only 0.19-0.21 A, so intra-ensemble frame
    choice is not the axis that matters; inter-entry difference is up to ~1.8 A.)
  - Only the 12 CORE guanines are revealed. The loops are measured to be disordered
    (ensemble RMSF 3-6.7 A) so revealing them would inject force-field noise as if
    it were experiment.
  - Mapping is by TETRAD ROLE, matching the token-3D template: all depositions fold
    tract2 = G9-G10-G11, both targets force tract2 = G8-G9-G10 via 11A.

Emits, per (target, register): the 3 core-only CIFs plus a conditioning JSON that
carries atom_template_cif + atom_template_mappings AND the token-3D CSV
(shipping the atom template ALONGSIDE the token-3D pin is load-bearing, INV-6).
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import gemmi

PROJ = Path(__file__).resolve().parent.parent

SEQ = {"R2453": "GGGCCAUGGGAUGGGGUCUGGG", "R2454": "GGGCCAUGGGAUGGGAUCUGGG"}
TEMPLATE_TRACTS = [(1, 2, 3), (9, 10, 11), (13, 14, 15), (20, 21, 22)]
TARGET_TRACTS = {
    ("R2454", "A"): [(1, 2, 3), (8, 9, 10), (13, 14, 15), (20, 21, 22)],
    ("R2453", "A"): [(1, 2, 3), (8, 9, 10), (13, 14, 15), (20, 21, 22)],
    ("R2453", "B"): [(1, 2, 3), (8, 9, 10), (14, 15, 16), (20, 21, 22)],
    # bulged register C: tract 3 draws 3 of the 4 guanines G13-G16 and everts the fourth.
    # Positional mapping onto the template's (13,14,15) column places the everted guanine
    # outside the stack; it is deliberately left unpinned so the model can place it.
    ("R2453", "C15"): [(1, 2, 3), (8, 9, 10), (13, 14, 16), (20, 21, 22)],   # G15 everted
    ("R2453", "C14"): [(1, 2, 3), (8, 9, 10), (13, 15, 16), (20, 21, 22)],   # G14 everted
}
ENTRIES = ["7Q6L", "7Q48", "7QA2"]


def medoid(st, core):
    def xyz(m):
        return np.array([[m[0][r - 1].find_atom("C1'", "*").pos.x,
                          m[0][r - 1].find_atom("C1'", "*").pos.y,
                          m[0][r - 1].find_atom("C1'", "*").pos.z] for r in core])
    X = np.array([xyz(m) for m in st])
    Xc = X - X.mean(axis=1, keepdims=True)
    ref = Xc[0]; al = []
    for x in Xc:
        U, _, Vt = np.linalg.svd(x.T @ ref)
        d = np.sign(np.linalg.det(U @ Vt))
        al.append(x @ (U @ np.diag([1, 1, d]) @ Vt))
    A = np.array(al)
    rms = np.sqrt(((A - A.mean(axis=0)) ** 2).sum(axis=2).mean(axis=1))
    return int(np.argmin(rms))


def write_core_cif(entry, out_cif):
    """Extract the 12 core guanines (all heavy atoms) of the medoid frame, original numbering."""
    st = gemmi.read_structure(str(PROJ / "templates/cif" / f"{entry}.cif"))
    st.setup_entities()
    core = [r for t in TEMPLATE_TRACTS for r in t]
    mi = medoid(st, core)
    src = st[mi][0]
    out = gemmi.Structure()
    out.name = out_cif.stem
    mdl = gemmi.Model("1")
    ch = gemmi.Chain("A")
    n = 0
    for rid in core:
        r = src[rid - 1]
        assert r.name.strip() == "G", f"{entry} residue {rid} is {r.name}, expected G"
        nr = gemmi.Residue()
        nr.name = "G"
        nr.seqid = gemmi.SeqId(rid, " ")
        for a in r:
            if a.element.name == "H":
                continue
            nr.add_atom(a)
            n += 1
        ch.add_residue(nr)
    mdl.add_chain(ch)
    out.add_model(mdl)
    out.setup_entities()
    out_cif.parent.mkdir(parents=True, exist_ok=True)
    out.make_mmcif_document().write_file(str(out_cif))
    return mi + 1, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, choices=sorted(SEQ))
    ap.add_argument("--register", required=True, choices=["A", "B", "C15", "C14"])
    ap.add_argument("--outdir", required=True)
    a = ap.parse_args()

    outdir = PROJ / a.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    cifdir = PROJ / "templates/atomtpl"

    # role-based mapping target_resid -> template_resid
    mapping = {}
    for t_tgt, t_tpl in zip(TARGET_TRACTS[(a.target, a.register)], TEMPLATE_TRACTS):
        for rt, rp in zip(t_tgt, t_tpl):
            mapping[rt] = rp

    # one mapping list, shared by every slot (all three CIFs keep the deposited numbering)
    maps = [{"template_chain": "A", "template_res": rp,
             "query_chain": "A", "query_res": rt}
            for rt, rp in sorted(mapping.items())]

    # MULTI-SLOT SHAPE: when atom_template_cif is a LIST the pipeline expects a list of
    # {"cif": path, "mappings": [...]} DICTS, one slot each in its own coordinate frame
    # (infer_data_pipeline_rna.py:900). A list of bare path strings raises
    # "TypeError: string indices must be integers". The flat `atom_template_mappings` key is
    # only read in the SINGLE-cif form.
    slots = []
    for e in ENTRIES:
        p = cifdir / f"{e}_core.cif"
        if not p.exists():
            m, n = write_core_cif(e, p)
            print(f"  {e}: medoid model {m}, {n} heavy atoms over 12 core guanines -> {p.name}")
        slots.append({"cif": str(p), "mappings": maps})

    seq = SEQ[a.target]
    tokcsv = PROJ / f"templates/{a.target}_reg{a.register}.templates.csv"
    inp = [{
        "name": f"{a.target}_atomtpl_reg{a.register}",
        "sequences": [{"rnaSequence": {"sequence": seq, "count": 1}}],
        "conditioning": {
            "atom_template_cif": slots,
            "atom_template_residue_offset": {},
            # NB the key is template_csv_files, NOT template_csv (silently ignored).
            "template_csv_files": {"A": str(tokcsv)},
        },
    }]
    cifs = [s["cif"] for s in slots]
    out = outdir / "atomtpl_input.json"
    out.write_text(json.dumps(inp, indent=2))
    print(f"wrote {out}")
    print(f"  {len(cifs)} atom-template slots, {len(maps)} residue mappings, "
          f"token-3D pin = {tokcsv.name}")
    print(f"  mapping (query->template): " +
          ", ".join(f"{k}->{v}" for k, v in sorted(mapping.items())))


if __name__ == "__main__":
    main()
