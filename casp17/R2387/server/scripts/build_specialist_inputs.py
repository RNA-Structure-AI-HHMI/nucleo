#!/usr/bin/env python3
"""Build NAD+ conditioning inputs for the atom-template/contact specialist ckpt
(RNAnix-ITT-...atomT_contact...) for R2387.

Derives the bound NAD+ pose + nicotinamide pocket from the 8HBA holo structure,
maps the pocket residues to R2387 numbering by alignment, and emits:

  atom_templates/nad_pocket_8hba.cif   atom-level template: NAD (chain B res 1)
                                       + base-conserved pocket readers (chain A,
                                       R2387 numbering), all in the 8HBA frame.
  fleet_inputs/specialist/atomtpl_nad.json          RNA + CCD_NAD + atom-template
  fleet_inputs/specialist/atomtpl_contact_nad.json  + atom-wise RNA<->NAD contacts
                                                       + conserved PK RNA-RNA contacts
  fleet_inputs/specialist/contact_nad.json          contacts only (no atom-tpl)

Atom-template match rule (infer_data_pipeline_rna._build_atom_template_from_cif):
  matched by (chain, res_id, atom_name). NAD -> NAD: all atoms transfer exactly
  (identical CCD names). RNA pocket reader -> R2387 residue: only safe when the
  base type is CONSERVED (else base-ring atom names collide with wrong geometry);
  we therefore include only base-conserved readers in the atom-template. Contacts
  are residue-level on the RNA side so are base-agnostic.

Ligand contacts are ATOM-wise on the NAD side (atom_j) per
docs/lessons/nucleo_ligand_contact_atomwise_20260611.md — NAD tokenizes one-atom-per-token.
"""
from __future__ import annotations
import gzip, pickle, json, sys
from pathlib import Path
import numpy as np

PROJ = Path("$NUCLEO_REPO/projects/CAMPAIGN")
sys.path.insert(0, str(PROJ / "scripts"))
import nucleo  # noqa: F401
import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
from Bio.Align import PairwiseAligner
import mechanism_score as M

PKL = "$NUCLEO_REPO/release_data/rna_v341_complex/train_processed/8hba.pkl.gz"
SHELL_A = 6.0           # pocket-reader shell around the nicotinamide moiety (A)
NAD_NICOT = M.NAD_RING + M.NAD_AMIDE


def build_aligner():
    a = PairwiseAligner()
    a.mode = "global"
    a.match_score, a.mismatch_score = 2, -1.5
    a.open_gap_score, a.extend_gap_score = -8, -0.4
    for side in ("left", "right"):
        for who in ("query", "target"):
            setattr(a, f"{who}_{side}_open_gap_score", -8)
            setattr(a, f"{who}_{side}_extend_gap_score", -0.4)
    return a


def main():
    with gzip.open(PKL, "rb") as f:
        aa = pickle.load(f)["atom_array"]

    # 8HBA chain A RNA sequence + the NAD copy closest to chain A
    c1 = aa[(aa.atom_name == "C1'") & (aa.chain_id == "A")]
    order = np.argsort(c1.res_id)
    hba_seq = "".join(str(x) for x in c1.res_name[order])
    a_xyz = aa[aa.chain_id == "A"].coord
    nad_chain, best = None, 1e9
    for ch in np.unique(aa.chain_id[aa.res_name == "NAD"]):
        lx = aa[(aa.chain_id == ch) & (aa.res_name == "NAD")].coord
        dmin = float(np.min(np.linalg.norm(lx[:, None] - a_xyz[None], axis=-1)))
        if dmin < best:
            nad_chain, best = ch, dmin
    nad_mask = (aa.chain_id == nad_chain) & (aa.res_name == "NAD")
    print(f"8HBA chain A: {len(hba_seq)} nt; NAD copy = chain {nad_chain} ({best:.1f} A)")

    # alignment R2387 -> 8HBA (and inverse)
    aln = next(iter(build_aligner().align(M.SEQ, hba_seq)))
    q2t, t2q = {}, {}
    hba_resids = [int(x) for x in c1.res_id[order]]
    for (qs, qe), (ts, te) in zip(*aln.aligned):
        for k in range(qe - qs):
            qr, tr = int(qs + k + 1), int(hba_resids[ts + k])
            q2t[qr] = tr
            t2q[tr] = qr

    # nicotinamide atoms (8HBA frame) and pocket readers within SHELL_A
    nicot = aa[nad_mask & np.isin(aa.atom_name, NAD_NICOT)].coord
    readers = []        # (hba_resid, r2387_resid, hba_base, r2387_base, conserved)
    for tr in sorted(set(int(x) for x in aa[(aa.chain_id == "A") &
                          np.isin(aa.res_name, ["A", "C", "G", "U"])].res_id)):
        rmask = (aa.chain_id == "A") & (aa.res_id == tr)
        if np.min(np.linalg.norm(aa[rmask].coord[:, None] - nicot[None], axis=-1)) > SHELL_A:
            continue
        qr = t2q.get(tr)
        if qr is None:
            continue
        hbase = str(aa[rmask].res_name[0])
        qbase = M.SEQ[qr - 1]
        readers.append((tr, qr, hbase, qbase, hbase == qbase))
    print(f"pocket readers within {SHELL_A} A of nicotinamide, mapped to R2387:")
    for tr, qr, hb, qb, cons in readers:
        print(f"  8HBA {hb}{tr} -> R2387 {qb}{qr}  base-conserved={cons}")
    cons_readers = [r for r in readers if r[4]]
    print(f"  -> {len(cons_readers)}/{len(readers)} base-conserved (used in atom-template)")

    # ---- build atom-template CIF: chain A = conserved readers (R2387 numbering),
    #      chain B = NAD (res 1), all in 8HBA frame ----
    keep = np.zeros(len(aa), dtype=bool)
    new_chain = np.array(aa.chain_id, dtype="U4")
    new_res = np.array(aa.res_id, dtype=int)
    for tr, qr, *_ in cons_readers:
        m = (aa.chain_id == "A") & (aa.res_id == tr)
        keep |= m
        new_res[m] = qr          # renumber reader to its R2387 resid
    keep |= nad_mask
    new_chain[nad_mask] = "B"
    new_res[nad_mask] = 1
    tmpl = aa[keep].copy()
    tmpl.chain_id = new_chain[keep]
    tmpl.res_id = new_res[keep]
    (PROJ / "atom_templates").mkdir(exist_ok=True)
    cif_path = PROJ / "atom_templates" / "nad_pocket_8hba.cif"
    cf = pdbx.CIFFile()
    pdbx.set_structure(cf, tmpl)
    cf.write(str(cif_path))
    print(f"wrote {cif_path} ({len(tmpl)} atoms: {len(cons_readers)} readers + NAD)")

    # ---- mappings (identity: template is already R2387-numbered) ----
    mappings = [{"template_chain": "A", "template_res": qr,
                 "query_chain": "A", "query_res": qr} for _, qr, *_ in cons_readers]
    mappings.append({"template_chain": "B", "template_res": 1,
                     "query_chain": "B", "query_res": 1})

    # ---- contacts ----
    # (a) atom-wise RNA(pocket reader) <-> NAD(nearest nicotinamide atom)
    nicot_named = {str(n): aa[nad_mask & (aa.atom_name == n)].coord[0]
                   for n in NAD_NICOT if (nad_mask & (aa.atom_name == n)).any()}
    contacts_lig = []
    for tr, qr, *_ in readers:           # all mapped readers (base-agnostic for contacts)
        rc = aa[(aa.chain_id == "A") & (aa.res_id == tr)].coord
        nearest = min(nicot_named, key=lambda n: np.min(np.linalg.norm(rc - nicot_named[n], axis=1)))
        contacts_lig.append({"chain_i": "A", "res_i": qr,
                             "chain_j": "B", "res_j": 1, "atom_j": nearest, "weight": 1.0})
    # (b) conserved PK RNA-RNA pairs
    contacts_pk = [{"chain_i": "A", "res_i": i, "chain_j": "A", "res_j": j, "weight": 1.0}
                   for i, j in M.PK_PAIRS]
    print(f"contacts: {len(contacts_lig)} atom-wise RNA<->NAD + {len(contacts_pk)} PK RNA-RNA")

    # ---- write the three input variants ----
    base_seq = [{"rnaSequence": {"sequence": M.SEQ, "count": 1}},
                {"ligand": {"ligand": "CCD_NAD", "count": 1}}]
    cif_abs = str(cif_path)
    variants = {
        "atomtpl_nad.json": {
            "atom_template_cif": cif_abs, "atom_template_mappings": mappings},
        "atomtpl_contact_nad.json": {
            "atom_template_cif": cif_abs, "atom_template_mappings": mappings,
            "contact_pairs": contacts_lig + contacts_pk},
        "contact_nad.json": {
            "contact_pairs": contacts_lig + contacts_pk},
    }
    outdir = PROJ / "fleet_inputs" / "specialist"
    outdir.mkdir(parents=True, exist_ok=True)
    for fn, cond in variants.items():
        obj = [{"name": "R2387", "sequences": base_seq, "conditioning": cond}]
        (outdir / fn).write_text(json.dumps(obj, indent=1))
        print(f"wrote {outdir / fn}")


if __name__ == "__main__":
    main()
