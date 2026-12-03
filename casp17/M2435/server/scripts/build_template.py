#!/usr/bin/env python3
"""Build the M2435 token-3D template CIF in TARGET numbering, from scratch.

Donors (each independently verified by RCSB title + by sequence match in scripts/inspect_donors.py):

  4PLX  2014-06-25  1.4 A   MALAT1 ENE+A triple helix, FREE RNA (76 nt, chain A is the only
                            complete NCS copy).  -> target chain B (1-18) and chain C (1-42)
  6DU4  2018-09-26  1.7 A   hMETTL16 catalytic domain + MAT2A hairpin. Protein auth == target
                            numbering, modelled 5-301.  -> target chain A MTD slot.
                            its RNA chain B is the MAT2A hairpin, a DIFFERENT RNA -- excluded.
  6M1U  2020-04-01  2.8 A   human METTL16 vertebrate-conserved region (VCR/KA-1), apo. Protein
                            auth == target numbering, modelled 310-381 and 513-562 (the 382-512
                            stretch is absent -- the RRR loop is disordered when apo).
                            -> target chain A VCR slot.

The two protein domains come from UNRELATED crystals, so their relative arrangement is meaningless
and they are placed in SEPARATE slots by bare_input.json's `template_slot_groups`; only chains B+C
share a slot, because every third-strand contact of the triple helix is INTER-chain and a
chain-isolated slot would convey none of them.

Polymer templates are consumed as C1' coordinates only (infer_data_pipeline_rna.py:136), so protein
CA is renamed to C1'. RNA keeps all atoms so this same file can seed the atom-level template.

Refuses to write on any residue-identity mismatch.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import gemmi

ROOT = Path(__file__).resolve().parent.parent

TARGET = {
    "A": ("MALSKSMHARNRYKDKPPDFAYLASKYPDFKQHVQINLNGRVSLNFKDPEAVRALTCTLLREDFGLSIDIPLERLIPTVPLRL"
          "NYIHWVEDLIGHQDSDKSTLRRGIDIGTGASCIYPLLGATLNGWYFLATEVDDMCFNYAKKNVEQNNLSDLIKVVKVPQKTLL"
          "MDALKEESEIIYDFCMCNPPFFANQLEAKGVNSRNPRRPPPSSVNTGGITEIMAEGGELEFVKRIIHDSLQLKKRLRWYSCML"
          "GKKCSLAPLKEELRIQGVPKVTYTEFCQGRTMRWALAWSFYDDVTVPSPPSKRRKLEKPRKPITFVVLASVMKELSLKASPLR"
          "SETAEGIVVVTTWIEKILTDLKVQHKRVPCGKEEVSLFLTAIENSWIHLRRKKRERVRQLREVPRAPEDVIQALEEKKPTPKE"
          "SGNSQELARGPQERTPCGPALREGEAAAVEGPCPSQESLSQEENPEPTEDERSEEKGGVEVLESCQGSSNGAQDQEASEQFGS"
          "PVAERGKRLPGVAGQYLFKCLINVKKEVDDALVEMHWVEGQNRDLMNQLCTYIRNQIFRLVAVN"),
    "B": "GGAAGGUUUUUCUUUUCC",
    "C": "GGUUUUGCUUUUUGGCCUUUCUUAAAAAAAAAAAAAGCAAAA",
}

# Modified residues in 4PLX that are the standard base chemically. Verified by inspection:
# res 1 = GTP (5'-triphosphate guanosine), res 76 = A23 (3'-terminal adenosine variant).
RNA_ALIAS = {"GTP": "G", "A23": "A"}

# Atoms of a standard ribonucleotide. Anything else on an aliased residue (the extra
# triphosphate arms of GTP, etc.) is dropped so the residue is chemically a plain nucleotide.
STD_RNA_ATOMS = {
    "P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'",
    "N1", "C2", "O2", "N2", "N3", "C4", "O4", "N4", "C5", "C6", "O6", "N6", "N7", "C8", "N9",
}


def one_letter(resname: str) -> str:
    info = gemmi.find_tabulated_residue(resname)
    if info is None:
        return "?"
    c = info.one_letter_code
    return c.upper() if c else "?"


def load(pdb_id: str) -> gemmi.Structure:
    for cand in (ROOT / "templates" / "cif" / f"{pdb_id.lower()}.cif",
                 ROOT / "templates" / "cif" / f"{pdb_id.upper()}.cif"):
        if cand.exists():
            st = gemmi.read_structure(str(cand))
            st.setup_entities()
            st.remove_alternative_conformations()
            st.remove_hydrogens()
            return st
    raise SystemExit(f"missing template CIF for {pdb_id}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "templates" / "M2435_token3d.cif")
    ap.add_argument("--map-out", type=Path, default=ROOT / "templates" / "M2435_token3d.mapping.tsv")
    a = ap.parse_args()

    errs: list[str] = []
    rows: list[tuple] = []
    out = gemmi.Structure()
    out.name = "M2435_token3d"
    model = gemmi.Model("1")
    chains: dict[str, gemmi.Chain] = {c: gemmi.Chain(c) for c in ("A", "B", "C")}

    # ---------------- RNA: 4PLX chain A -> target B (1-18) and C (1-42) ----------------
    plx = load("4PLX")
    src = {r.seqid.num: r for r in plx[0]["A"]}
    rna_spec = [("B", list(range(1, 19)), 0),      # 4PLX 1..18  -> B 1..18   (offset 0)
                ("C", list(range(35, 77)), 34)]    # 4PLX 35..76 -> C 1..42   (target = auth - 34)
    for tchain, auth_ids, off in rna_spec:
        tseq = TARGET[tchain]
        for auth in auth_ids:
            r = src.get(auth)
            tres = auth - off
            if r is None:
                errs.append(f"4PLX/A {auth}: absent")
                continue
            name = RNA_ALIAS.get(r.name.strip(), r.name.strip())
            got = one_letter(name)
            want = tseq[tres - 1]
            if got != want:
                errs.append(f"4PLX/A {auth} -> {tchain}{tres}: donor {r.name}({got}) != target {want}")
                continue
            nr = gemmi.Residue()
            nr.name = name
            nr.seqid = gemmi.SeqId(tres, " ")
            nr.het_flag = "A"
            for at in r:
                if at.name in STD_RNA_ATOMS:
                    nr.add_atom(at)
            if not any(at.name == "C1'" for at in nr):
                errs.append(f"4PLX/A {auth} -> {tchain}{tres}: no C1'")
                continue
            chains[tchain].add_residue(nr)
            rows.append((tchain, tres, want, "4PLX", "A", auth, r.name.strip(), len(nr)))

    # ---------------- protein: 6DU4 (MTD) and 6M1U (VCR) -> target A, CA renamed C1' -----------
    prot_spec = [("6DU4", "A", list(range(5, 302)), 0, "MTD"),
                 ("6M1U", "A", list(range(310, 382)) + list(range(513, 563)), 0, "VCR")]
    for pdb_id, dchain, auth_ids, off, tag in prot_spec:
        st = load(pdb_id)
        srcp = {r.seqid.num: r for r in st[0][dchain]}
        tseq = TARGET["A"]
        for auth in auth_ids:
            r = srcp.get(auth)
            if r is None:
                continue                              # unmodelled gap: legitimately absent
            tres = auth - off
            got = one_letter(r.name.strip())
            want = tseq[tres - 1]
            if got != want:
                errs.append(f"{pdb_id}/{dchain} {auth} -> A{tres}: donor {r.name}({got}) != target {want}")
                continue
            ca = next((at for at in r if at.name == "CA"), None)
            if ca is None:
                continue
            nr = gemmi.Residue()
            nr.name = r.name.strip()
            nr.seqid = gemmi.SeqId(tres, " ")
            nr.het_flag = "A"
            nat = gemmi.Atom()
            nat.name = "C1'"                          # token-3D reads C1' only
            nat.element = ca.element
            nat.pos = ca.pos
            nat.b_iso = ca.b_iso
            nat.occ = 1.0
            nr.add_atom(nat)
            chains["A"].add_residue(nr)
            rows.append(("A", tres, want, pdb_id, dchain, auth, r.name.strip(), 1))

    if errs:
        print("RESIDUE-IDENTITY CHECK FAILED - refusing to write:", file=sys.stderr)
        for e in errs[:40]:
            print("   " + e, file=sys.stderr)
        print(f"   ({len(errs)} problems)", file=sys.stderr)
        return 1

    for c in ("A", "B", "C"):
        model.add_chain(chains[c])
    out.add_model(model)
    out.setup_entities()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.make_mmcif_document().write_file(str(a.out))

    with a.map_out.open("w") as fh:
        fh.write("target_chain\ttarget_res\ttarget_base\tdonor_pdb\tdonor_chain\tdonor_res\tdonor_name\tn_atoms\n")
        for r in rows:
            fh.write("\t".join(str(x) for x in r) + "\n")

    print(f"wrote {a.out}")
    for c in ("A", "B", "C"):
        n = len(chains[c])
        got = sorted(r.seqid.num for r in chains[c])
        covered = f"{got[0]}..{got[-1]}" if got else "-"
        print(f"   chain {c}: {n:4d} residues  ({covered})  of {len(TARGET[c])} target residues")
    print(f"   residue-identity check PASSED for all {len(rows)} mapped residues")
    print(f"   mapping table -> {a.map_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
