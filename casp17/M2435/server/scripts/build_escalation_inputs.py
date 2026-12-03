#!/usr/bin/env python3
"""Build the M2435 escalation cells: atom-level RNA template, and atom template + cross-chain contacts.

WHY these cells exist (measured, `analysis/pool_screen.tsv`, 450 predictions):
  - the token-3D template gives the C+.G-C triple 76.9% of the time and the free arm 0%,
  - but the protein reads a *base* atom of that triple in only 6.7% of templated models, versus
    40% of free models, so only **5.6% (20/360)** have BOTH,
  - and every confidence channel is blind to the triple (|r| <= 0.11), so selection alone cannot fix it.

The two levers are aimed at the two halves of that tension:
  ATOM TEMPLATE  -> the exact local geometry of the identity element (obeyed LOCALLY, and the
                    p@0.95 ITT checkpoint obeys atomic conditioning far more literally than the fleet)
  CROSS-CHAIN CONTACTS -> where the protein sits, which the token-3D template says nothing about.
                    The contact specialist is the checkpoint for inter-chain contacts.

CONTROLS ARE NOT OPTIONAL:
  none   `use_atom_template: true` with NO atom template. The template pathway shifts predictions even
         when its content is blank, so without this a pathway artifact reads as atom-level obedience.
  decoy  the SAME nine residues, but coordinates from one of our own models that gets the triple
         WRONG (chosen in analysis/decoy_choice.txt: obedience 0.691, 10/12 triples, cgc_pair=0).
         Genuine obedience means the model tracks whichever geometry it is handed. If `roi` and
         `decoy` both land on the crystal answer, the atom template is not what is doing the work.

RNA MSA is OFF in every escalation cell: the matched wave-1 comparison measured the real chain-C rMSA
costing 22-29 points of C+.G-C formation at unchanged obedience and total triple count.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import gemmi

ROOT = Path(__file__).resolve().parent.parent
TOKEN3D = ROOT / "templates" / "M2435_token3d.cif"

# The 9-residue region of interest: the C+.G-C triple, the adjacent C-G reset doublet, and one
# flanking triple on each side. Keeping it local preserves the model's freedom everywhere else.
ROI = [("B", 11), ("B", 12), ("B", 13),
       ("C", 7), ("C", 8), ("C", 9),
       ("C", 36), ("C", 37), ("C", 38)]
FULL = [("B", i) for i in range(1, 19)] + [("C", i) for i in range(1, 43)]

SEQ_B = "GGAAGGUUUUUCUUUUCC"
SEQ_C = "GGUUUUGCUUUUUGGCCUUUCUUAAAAAAAAAAAAAGCAAAA"

# --- the KA-1 RNA-binding face, from scripts/derive_ka1_face.py (AF frame, both 9M86 copies) ---
RRR = [378, 379, 380, 381, 382, 383, 386, 387, 390]     # the loop that orders on RNA binding
VCR2 = [542, 545, 546, 549, 550, 552, 553, 557]
# RNA side: the Mut3 site. Mut3 changes five nucleotides -- the triple proper AND the reset doublet --
# and abolishes binding, so the experiment cannot say which of the five the protein reads.
TRIPLE_SITE = [("B", 12), ("C", 37), ("C", 8)]
DOUBLET_SITE = [("C", 7), ("C", 38)]

# Contact hypotheses = the docking modes the bundle must hedge across. Kept SPARSE deliberately:
# dense contact sets over-constrain, and the measured benefit of contacts is at low density.
CONTACT_SETS = {
    "h1_rrr_triple":  [(r, n) for r in (382, 383, 386) for n in TRIPLE_SITE],
    "h2_rrr_vcr2":    ([(r, n) for r in (382, 383) for n in TRIPLE_SITE]
                       + [(r, n) for r in (550, 553) for n in [("B", 12)]]),
    "h3_rrr_doublet": [(r, n) for r in (378, 380, 382) for n in DOUBLET_SITE + [("C", 37)]],
    # h4 is the EVIDENCE-LED hypothesis, added after the literature pass:
    #   protein side  -- only Delta-RRR (382-388 = RRKKRER) changes METTL16's RNA activity
    #     (K_m for U6 up 12x, isolated VCR loses binding; Aoyama 2020 Fig 3B-D). W378A/H380A,
    #     K310A/R541A and R552A/R557A were all tested and showed NO significant loss, which is why
    #     h3's W378/H380 is the weakest of these hypotheses despite the spatial transfer placing them
    #     on the face -- proximity is not requirement.
    #   RNA side -- Warda 2017 EMBO Rep Fig 4A,B nucleotide-resolution UV-CRAC: crosslinks fall on the
    #     HOOGSTEEN strand (approx 4PLX U7, U9, U11, U13 = chain B) and one A in the A-rich tract
    #     (approx 4PLX A68-A70 = chain C A34-A36), while the Watson-Crick U strand of chain C is
    #     CLEAN. That asymmetry between two U-rich strands is not explained by pyrimidine bias and is
    #     the single best experimental restraint on which face is touched.
    "h4_crac_hoogsteen": [(382, ("B", 7)), (383, ("B", 9)), (385, ("B", 12)),
                          (386, ("B", 13)), (383, ("C", 35))],
}


def mappings(pairs):
    return [{"template_chain": c, "template_res": r, "query_chain": c, "query_res": r}
            for c, r in pairs]


def contact_pairs(pairs, weight=1.0):
    return [{"chain_i": "A", "res_i": int(p), "chain_j": c, "res_j": int(r), "weight": weight}
            for p, (c, r) in pairs]


def extract_atom_template(src: Path, out: Path, scope, label: str) -> None:
    """Write an atom-level template CIF holding exactly `scope`, with a base-identity guard."""
    st = gemmi.read_structure(str(src))
    st.setup_entities()
    st.remove_ligands_and_waters()
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    have = {(ch.name, r.seqid.num): r for ch in st[0] for r in ch}
    new = gemmi.Structure()
    new.name = out.stem
    model = gemmi.Model("1")
    bad, n_at = [], 0
    for cname in ("B", "C"):
        seq = SEQ_B if cname == "B" else SEQ_C
        chain = gemmi.Chain(cname)
        for c, rid in scope:
            if c != cname:
                continue
            r = have.get((c, rid))
            if r is None:
                bad.append(f"{c}{rid} absent from {src.name}")
                continue
            want = seq[rid - 1]
            got = r.name.strip()[-1]
            if got != want:
                bad.append(f"{c}{rid}: donor {r.name} vs target {want}")
                continue
            chain.add_residue(r.clone())
            n_at += len(r)
        model.add_chain(chain)
    if bad:
        raise SystemExit(f"BASE-IDENTITY CHECK FAILED for {label} — refusing to write:\n  "
                         + "\n  ".join(bad))
    new.add_model(model)
    new.setup_entities()
    out.parent.mkdir(parents=True, exist_ok=True)
    new.make_mmcif_document().write_file(str(out))
    print(f"  atom template {label:8s} -> {out.name}  ({sum(len(c) for c in model)} res, {n_at} atoms)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-cell", type=Path, default=ROOT / "fleet_inputs" / "M2435_core",
                    help="templated cell to clone (its a3m / templates.csv / slot groups)")
    ap.add_argument("--decoy", type=Path,
                    default=Path((ROOT / "analysis" / "decoy_choice.txt").read_text().strip())
                    if (ROOT / "analysis" / "decoy_choice.txt").exists() else None)
    a = ap.parse_args()

    tdir = ROOT / "templates"
    extract_atom_template(TOKEN3D, tdir / "atomtpl_roi.cif", ROI, "roi")
    extract_atom_template(TOKEN3D, tdir / "atomtpl_full.cif", FULL, "full")
    if a.decoy and Path(a.decoy).exists():
        extract_atom_template(Path(a.decoy), tdir / "atomtpl_decoy.cif", ROI, "decoy")

    base = json.loads((a.src_cell / "bare_input.json").read_text())

    cells = {
        # (atom-template cif, scope, contact set)
        "at_none":  (None, None, None),                                   # pathway control
        "at_roi":   (tdir / "atomtpl_roi.cif", ROI, None),
        "at_full":  (tdir / "atomtpl_full.cif", FULL, None),
        "at_decoy": (tdir / "atomtpl_decoy.cif", ROI, None),              # content control
    }
    for k, pairs in CONTACT_SETS.items():
        cells[f"atc_{k}"] = (tdir / "atomtpl_roi.cif", ROI, pairs)

    for name, (cif, scope, cset) in cells.items():
        if cif is not None and not cif.exists():
            print(f"  SKIP {name}: {cif.name} missing")
            continue
        d = ROOT / "fleet_inputs" / f"M2435_{name}"
        d.mkdir(parents=True, exist_ok=True)
        for f in a.src_cell.iterdir():
            if f.name != "bare_input.json":
                shutil.copy2(f, d / f.name)
        e = json.loads(json.dumps(base))
        entry = e[0]
        entry["name"] = f"M2435_{name}"
        cond = entry.setdefault("conditioning", {})
        cond.pop("atom_template_cif", None)
        cond.pop("atom_template_mappings", None)
        cond.pop("contact_pairs", None)
        if cif is not None:
            cond["atom_template_cif"] = str(cif.resolve())
            cond["atom_template_mappings"] = mappings(scope)
        if cset is not None:
            cond["contact_pairs"] = contact_pairs(cset)
        (d / "bare_input.json").write_text(json.dumps(e, indent=2))
        print(f"{d.name:22s} atom_tpl={'-' if cif is None else cif.name:20s} "
              f"mapped={0 if scope is None else len(scope):3d}  contacts={0 if cset is None else len(cset)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
