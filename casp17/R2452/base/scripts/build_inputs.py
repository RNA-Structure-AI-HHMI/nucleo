#!/usr/bin/env python3
"""Stage every fleet input for CASP17 R2452 (drz-Mtgn-1, minimal HDV-like ribozyme).

  1. bare_input.json          -- AF3-style monomer, 51 nt, one rnaSequence count=1
  2. MSA/R2452_A.a3m          -- canonicalised from the rMSA (T->U, uniform width,
                                 ungapped query == target sequence)
  3. templates/*.templates.csv -- C1' token-3D templates built from the genomic HDV
                                 ribozyme crystal structures under a STRUCTURE-GUIDED
                                 residue map (NOT a naive sequence alignment: R2452 and
                                 genomic HDV are ~30% identical and a sequence aligner
                                 mis-registers every element).

The map is derived element-by-element from DSSR on 1DRZ/1CX0/1VC7/1SJ3/4PRF, all five of
which give the identical canonical topology.  Template residue numbering convention:
PDB resnum = 100 + ribozyme nucleotide index (verified index 1 == G101).

Usage: python3 build_inputs.py
"""
import csv
import json
import os

import gemmi

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
TARGET = "R2452"
SEQ = "GGUAGCACACCUAUGCGUUCCCGUCGCGCUACUGAUUUAGACUAAAUAGGU"
assert len(SEQ) == 51

# ---------------------------------------------------------------------------
# Structure-guided map  R2452 nt -> genomic-HDV ribozyme nt   (add 100 for PDB resnum)
#
#   element      R2452      HDV        evidence
#   P1a          1-6        1-6        covariation (3,4,5) + RNet + nt1 = cleavage-site 5' end
#   J1/2         7-8        9-10       HDV has one extra nt
#   P2a          9-14       11-16      covariation (9,10,11,12,14) + RNet
#   P3a          15-17      17-19      covariation (17) + RNet
#   L3[1]        18         20         reverse-wobble partner (U20.G25 tWW in HDV)
#   P1.1a        19-20      21-22      immediately 3' of L3[1], as in HDV
#   L3 loop      21-24      23,24,25,27  G23<->G25 anchors the tWW
#   P3b          25-27      28-30
#   P1b          28-33      32-37      pair (1,33)<->(1,37) stacks on P1.1; HDV's extra
#                                      P1 pair (7,31) is at the distal end
#   P1.1b        34-35      38-39      immediately 3' of P1b, as in HDV
#   P4-replacing 36-39      40-43      ["ext" map only]  C1'(43)-C1'(62) is only 12.3-12.9 A
#                                      across all 5 structures, so deleting P4 closes a small
#                                      gap and HDV 40-43 is a defensible positional prior
#   (unmapped)   40         -
#   J4/2         41-45      62-66      42<->63 catalytic C; 44<->65 and 45<->66 A-minor into P3
#   P2b          46-51      67-72      covariation + RNet
# ---------------------------------------------------------------------------
MAP_CORE = {}
for r, h in zip(range(1, 7), range(1, 7)):
    MAP_CORE[r] = h                      # P1a
MAP_CORE[7], MAP_CORE[8] = 9, 10         # J1/2
for r, h in zip(range(9, 15), range(11, 17)):
    MAP_CORE[r] = h                      # P2a
for r, h in zip(range(15, 18), range(17, 20)):
    MAP_CORE[r] = h                      # P3a
MAP_CORE[18] = 20                        # L3[1]
MAP_CORE[19], MAP_CORE[20] = 21, 22      # P1.1a
MAP_CORE[21], MAP_CORE[22], MAP_CORE[23], MAP_CORE[24] = 23, 24, 25, 27
for r, h in zip(range(25, 28), range(28, 31)):
    MAP_CORE[r] = h                      # P3b
for r, h in zip(range(28, 34), range(32, 38)):
    MAP_CORE[r] = h                      # P1b
MAP_CORE[34], MAP_CORE[35] = 38, 39      # P1.1b
for r, h in zip(range(41, 46), range(62, 67)):
    MAP_CORE[r] = h                      # J4/2 (catalytic C42 -> C63)
for r, h in zip(range(46, 52), range(67, 73)):
    MAP_CORE[r] = h                      # P2b

MAP_EXT = dict(MAP_CORE)
for r, h in zip(range(36, 40), range(40, 44)):
    MAP_EXT[r] = h                       # the P4-replacing linker

RNA = {"A", "C", "G", "U"}


def c1_positions(cif):
    """{ribozyme_nt: C1' gemmi.Position} for the longest RNA chain (resnum = 100 + nt)."""
    st = gemmi.read_structure(cif)
    st.setup_entities()
    best, nbest = None, 0
    for ch in st[0]:
        n = sum(1 for r in ch if r.name.strip() in RNA)
        if n > nbest:
            best, nbest = ch, n
    out = {}
    for r in best:
        if r.name.strip() not in RNA:
            continue
        a = r.find_atom("C1'", "*")
        if a:
            out[r.seqid.num - 100] = a.pos
    return out


def write_template_csv(out_csv, cifs, mapping):
    """One slot per CIF; blank coordinates wherever the map has no correspondence."""
    slots = [c1_positions(c) for c in cifs]
    cols = ["ID", "resname", "resid"]
    for n in range(1, len(slots) + 1):
        cols += [f"x_{n}", f"y_{n}", f"z_{n}"]
    covered = []
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for i, base in enumerate(SEQ, start=1):
            row = {"ID": f"q_{i}", "resname": base, "resid": i}
            for n, s in enumerate(slots, 1):
                p = s.get(mapping.get(i, -999))
                row[f"x_{n}"] = f"{p.x:.3f}" if p else ""
                row[f"y_{n}"] = f"{p.y:.3f}" if p else ""
                row[f"z_{n}"] = f"{p.z:.3f}" if p else ""
            w.writerow(row)
        covered = [sum(1 for i in range(1, 52) if s.get(mapping.get(i, -999))) for s in slots]
    print(f"  {os.path.basename(out_csv)}: {len(slots)} slot(s), coverage {covered}/51")


def stage_msa(src, dst):
    """Canonicalise the rMSA: T->U, uppercase, drop insert columns, query first."""
    names, seqs, cur = [], [], None
    for line in open(src):
        line = line.rstrip("\n")
        if line.startswith(">"):
            names.append(line[1:])
            seqs.append("")
            cur = len(seqs) - 1
        elif cur is not None:
            seqs[cur] += line.strip()
    seqs = [s.upper().replace("T", "U") for s in seqs]
    width = len(seqs[0])
    assert all(len(s) == width for s in seqs), \
        f"non-uniform MSA widths: {sorted({len(s) for s in seqs})}"
    keep = [k for k, c in enumerate(seqs[0]) if c != "-"]          # drop insert columns
    seqs = ["".join(s[k] for k in keep) for s in seqs]
    assert seqs[0].replace("-", "") == SEQ, "ungapped query != target sequence"
    with open(dst, "w") as f:
        f.write(f">query\n{seqs[0]}\n")
        for n, s in zip(names[1:], seqs[1:]):
            f.write(f">{n}\n{s}\n")
    print(f"  {os.path.basename(dst)}: depth {len(seqs)}, width {len(seqs[0])}")
    return len(seqs)


def main():
    fin = os.path.join(PROJ, "fleet_inputs", TARGET)
    tpl = os.path.join(PROJ, "templates")
    cif = os.path.join(tpl, "cif")
    os.makedirs(fin, exist_ok=True)

    print("[1] bare_input.json")
    obj = [{
        "name": TARGET,
        "sequences": [{"rnaSequence": {"sequence": SEQ, "count": 1}}],
    }]
    bare = os.path.join(fin, "bare_input.json")
    with open(bare, "w") as f:
        json.dump(obj, f, indent=2)
    print(f"  {bare}: 1 RNA chain, {len(SEQ)} nt")

    print("[2] MSA")
    a3m = os.path.join(PROJ, "MSA", f"{TARGET}_A.a3m")
    stage_msa(os.path.join(PROJ, f"{TARGET}_A.MSA.fasta"), a3m)
    link = os.path.join(fin, "A.a3m")
    if os.path.islink(link) or os.path.exists(link):
        os.remove(link)
    os.symlink(os.path.relpath(a3m, fin), link)

    print("[3] templates (structure-guided map)")
    family = [os.path.join(cif, f"{p}.cif") for p in ("1DRZ", "1CX0", "1VC7", "4PRF")]
    write_template_csv(os.path.join(tpl, "multi_core.templates.csv"), family, MAP_CORE)
    write_template_csv(os.path.join(tpl, "multi_ext.templates.csv"), family, MAP_EXT)
    for p in ("1DRZ", "1CX0", "1VC7", "4PRF", "1SJ3"):
        write_template_csv(os.path.join(tpl, f"single_{p}.templates.csv"),
                           [os.path.join(cif, f"{p}.cif")], MAP_CORE)
    write_template_csv(os.path.join(tpl, "single_1DRZ_ext.templates.csv"),
                       [os.path.join(cif, "1DRZ.cif")], MAP_EXT)

    # the primary template the fleet reads
    prim = os.path.join(fin, "A.templates.csv")
    if os.path.islink(prim) or os.path.exists(prim):
        os.remove(prim)
    os.symlink(os.path.relpath(os.path.join(tpl, "multi_core.templates.csv"), fin), prim)
    print(f"  primary A.templates.csv -> multi_core.templates.csv")


if __name__ == "__main__":
    main()
