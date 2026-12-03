#!/usr/bin/env python3
"""Augmented NAD+ conditioning for the specialist ckpt: pocket readers + NAD pose
+ THE CORE QUARTET (U8.G15.A19.A38) — so the model is conditioned on BOTH the ligand
pose AND the correct core, fixing the v1 split (the original `nad_pocket_8hba.cif`
templated only the nicotinamide pocket readers 5-7/20-22/33-35 + NAD, leaving the
quartet residues free → the specialist's prior formed the U8.A36 mispair).

Extends build_specialist_inputs.py: adds the quartet residues (8HBA frame, base-
conserved, renumbered to R2387) to the atom-template, and adds the three quartet
H-bond pairs as RNA-RNA contacts. Emits:
  atom_templates/nad_pocket_quartet_8hba.cif
  fleet_inputs/specialist/atomtpl_contact_nad_quartet.json
"""
from __future__ import annotations
import gzip, pickle, json, sys
from pathlib import Path
import numpy as np

PROJ = Path("$NUCLEO_REPO/projects/CAMPAIGN")
sys.path.insert(0, str(PROJ / "scripts"))
import nucleo  # noqa: F401
import biotite.structure.io.pdbx as pdbx
from Bio.Align import PairwiseAligner
import mechanism_score as M

PKL = "$NUCLEO_REPO/release_data/rna_v341_complex/train_processed/8hba.pkl.gz"
SHELL_A = 6.0
NAD_NICOT = M.NAD_RING + M.NAD_AMIDE
QUARTET = [8, 15, 19, 38]                       # R2387 core tetrad
QUARTET_PAIRS = [(8, 38), (8, 15), (15, 19)]    # U8.A38, U8.G15, G15.A19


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
    c1 = aa[(aa.atom_name == "C1'") & (aa.chain_id == "A")]
    order = np.argsort(c1.res_id)
    hba_seq = "".join(str(x) for x in c1.res_name[order])
    hba_resids = [int(x) for x in c1.res_id[order]]
    a_xyz = aa[aa.chain_id == "A"].coord
    nad_chain, best = None, 1e9
    for ch in np.unique(aa.chain_id[aa.res_name == "NAD"]):
        lx = aa[(aa.chain_id == ch) & (aa.res_name == "NAD")].coord
        dmin = float(np.min(np.linalg.norm(lx[:, None] - a_xyz[None], axis=-1)))
        if dmin < best:
            nad_chain, best = ch, dmin
    nad_mask = (aa.chain_id == nad_chain) & (aa.res_name == "NAD")

    aln = next(iter(build_aligner().align(M.SEQ, hba_seq)))
    q2t, t2q = {}, {}
    for (qs, qe), (ts, te) in zip(*aln.aligned):
        for k in range(qe - qs):
            qr, tr = int(qs + k + 1), int(hba_resids[ts + k])
            q2t[qr] = tr; t2q[tr] = qr

    # pocket readers (within SHELL_A of nicotinamide, base-conserved) — as before
    nicot = aa[nad_mask & np.isin(aa.atom_name, NAD_NICOT)].coord
    cons_readers = []
    for tr in sorted(set(int(x) for x in aa[(aa.chain_id == "A") &
                          np.isin(aa.res_name, ["A", "C", "G", "U"])].res_id)):
        rmask = (aa.chain_id == "A") & (aa.res_id == tr)
        if np.min(np.linalg.norm(aa[rmask].coord[:, None] - nicot[None], axis=-1)) > SHELL_A:
            continue
        qr = t2q.get(tr)
        if qr is not None and str(aa[rmask].res_name[0]) == M.SEQ[qr - 1]:
            cons_readers.append((tr, qr))

    # quartet residues — verify base-conserved, then include
    quartet_keep = []
    print("quartet residue conservation (R2387 -> 8HBA):")
    for qr in QUARTET:
        tr = q2t.get(qr)
        if tr is None:
            print(f"  R2387 {qr}: no 8HBA mapping — SKIP"); continue
        hbase = str(aa[(aa.chain_id == "A") & (aa.res_id == tr)].res_name[0])
        cons = hbase == M.SEQ[qr - 1]
        print(f"  R2387 {M.SEQ[qr-1]}{qr} -> 8HBA {hbase}{tr}  conserved={cons}")
        if cons:
            quartet_keep.append((tr, qr))
    print(f"  -> {len(quartet_keep)}/{len(QUARTET)} quartet residues added to atom-template")

    # build augmented atom-template
    keep = np.zeros(len(aa), dtype=bool)
    new_chain = np.array(aa.chain_id, dtype="U4")
    new_res = np.array(aa.res_id, dtype=int)
    for tr, qr in cons_readers + quartet_keep:
        m = (aa.chain_id == "A") & (aa.res_id == tr)
        keep |= m; new_res[m] = qr
    keep |= nad_mask
    new_chain[nad_mask] = "B"; new_res[nad_mask] = 1
    tmpl = aa[keep].copy(); tmpl.chain_id = new_chain[keep]; tmpl.res_id = new_res[keep]
    cif_path = PROJ / "atom_templates" / "nad_pocket_quartet_8hba.cif"
    cf = pdbx.CIFFile(); pdbx.set_structure(cf, tmpl); cf.write(str(cif_path))
    print(f"wrote {cif_path} ({len(tmpl)} atoms: {len(cons_readers)} readers + "
          f"{len(quartet_keep)} quartet + NAD)")

    all_rna = cons_readers + quartet_keep
    mappings = [{"template_chain": "A", "template_res": qr,
                 "query_chain": "A", "query_res": qr} for _, qr in all_rna]
    mappings.append({"template_chain": "B", "template_res": 1,
                     "query_chain": "B", "query_res": 1})

    # contacts: atom-wise RNA<->NAD (readers) + PK + quartet H-bond pairs
    nicot_named = {str(n): aa[nad_mask & (aa.atom_name == n)].coord[0]
                   for n in NAD_NICOT if (nad_mask & (aa.atom_name == n)).any()}
    contacts_lig = []
    for tr, qr in cons_readers:
        rc = aa[(aa.chain_id == "A") & (aa.res_id == tr)].coord
        nearest = min(nicot_named, key=lambda n: np.min(np.linalg.norm(rc - nicot_named[n], axis=1)))
        contacts_lig.append({"chain_i": "A", "res_i": qr, "chain_j": "B",
                             "res_j": 1, "atom_j": nearest, "weight": 1.0})
    contacts_pk = [{"chain_i": "A", "res_i": i, "chain_j": "A", "res_j": j, "weight": 1.0}
                   for i, j in M.PK_PAIRS]
    contacts_q = [{"chain_i": "A", "res_i": i, "chain_j": "A", "res_j": j, "weight": 1.0}
                  for i, j in QUARTET_PAIRS]
    print(f"contacts: {len(contacts_lig)} RNA<->NAD + {len(contacts_pk)} PK + {len(contacts_q)} quartet")

    base_seq = [{"rnaSequence": {"sequence": M.SEQ, "count": 1}},
                {"ligand": {"ligand": "CCD_NAD", "count": 1}}]
    cond = {"atom_template_cif": str(cif_path), "atom_template_mappings": mappings,
            "contact_pairs": contacts_lig + contacts_pk + contacts_q}
    out = PROJ / "fleet_inputs" / "specialist" / "atomtpl_contact_nad_quartet.json"
    out.write_text(json.dumps([{"name": "R2387", "sequences": base_seq, "conditioning": cond}], indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
