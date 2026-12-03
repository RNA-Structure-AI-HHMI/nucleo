#!/usr/bin/env python3
"""Build a 2-slot C1' template CSV for A2445 (SAMURI-in-group-IIC-scaffold, 456 nt).

A2445 is a chimera: a rigid O.i. group IIC intron scaffold (identical to the 9C6I
cryo-EM scaffold) with the SAMURI ribozyme (identical to the 9FN2 crystal) grafted
at the Domain-III insertion locus. The two local folds are near-perfectly templated;
the 44-nt DIII connector (A2445 276-319) + short 3' linker are LEFT UNTEMPLATED on
purpose -- that connector is the flexibility hinge that generates the cryo-EM
conformational ensemble (SAMURI wobbling on the scaffold).

Rather than trust a global aligner across the 105-nt guest indel, we map each
template ARM-WISE with a local aligner anchored on the verified segment boundaries,
then extract C1' coords. Two slots:
  slot 1 = 9C6I  -> A2445 scaffold positions (1-275 and 3' arm)
  slot 2 = 9FN2  -> A2445 SAMURI core positions (320-376)

Output columns match the fleet A.templates.csv schema:
  ID, resname, resid, x_1,y_1,z_1, x_2,y_2,z_2
Blank coords where a slot does not cover a query position (the featurizer masks
by coords-mask, so untemplated positions -- incl. the connector -- are free).

Usage: build_partitioned_template.py <OUT_CSV>
"""
import sys, csv, os
import gemmi
from Bio import Align

RNA = {"A", "C", "G", "U"}

A2445 = ("GUUAUGUGUGCCCGGCAUGGGUGCAGUCUAUAGGGUGAGAGUCCCGAACUGUGAAGGCAGAAGUAACAGUUAGCCUAA"
         "CGCAAGGGUGUCCGUGGCGACAUGGAAUCUGAAGGAAGCGGACGGCAAACCUUCGGUCUGAGGAACACGAACUUCAUAU"
         "GAGGCUAGGUAUCAAUGGAUGAGUUUGCAUAACAAAACAAAGUCCUUUCUGCCAAAGUUGGUACAGAGUAAAUGAAGCA"
         "GAUUGAUGAAGGGAAAGACUGCAUUCUUACCCGGGGAGGUCUGAGCUUUCGAGCUCAGAAGUCAGCAGAAGUCAUAGUA"
         "CCCGGAGUCAUGGCUCAGGGCUGUUCGCAGCCGCUGCAGUCAGUCGAAAGACUGAGACUCCGGGGAAGGACGGAACAAG"
         "UAUGGCGUUCGCGCCAUGCUUGAACCACCGUAUACCGAACGGUACGUACGGUGGUGUGGAUC")
assert len(A2445) == 456, len(A2445)

HERE = os.path.dirname(os.path.abspath(__file__))
CIF = os.path.join(HERE, "..", "templates", "cif")

# Verified segment mapping (1-based, inclusive) A2445 -> template.
# Scaffold arms go to 9C6I; SAMURI core to 9FN2. Connector 276-319 + linker 377-380
# deliberately UNTEMPLATED.
SEGMENTS = [
    # (a2445_start, a2445_end, template_cif, slot)
    (1,   275, "9c6i.cif", 1),   # scaffold 5' arm (identical to 9C6I 1-275)
    (381, 456, "9c6i.cif", 1),   # scaffold 3' arm (maps into 9C6I 3' region)
    (320, 376, "9fn2.cif", 2),   # SAMURI ribozyme core (identical to 9FN2 RNA)
]


def rna_residues(cif):
    st = gemmi.read_structure(os.path.join(CIF, cif))
    # take the first chain that is majority-RNA
    best = None
    for ch in st[0]:
        res = [r for r in ch if r.name.strip() in RNA]
        if len(res) > (0 if best is None else len(best)):
            best = res
    return best


def c1_map_for_segment(a_start, a_end, cif):
    """Align A2445[a_start:a_end] to the template RNA, return {query_1based: gemmi.Position(C1')}."""
    qseq = A2445[a_start - 1:a_end]
    res = rna_residues(cif)
    tseq = "".join(r.name.strip() for r in res)
    a = Align.PairwiseAligner()
    a.mode = "local"
    a.match_score = 2; a.mismatch_score = -1
    a.open_gap_score = -6; a.extend_gap_score = -2   # stiff gaps: near-exact arms
    aln = a.align(tseq, qseq)[0]
    out, n_ident = {}, 0
    for (ts, te), (qs, qe) in zip(aln.aligned[0], aln.aligned[1]):
        for k in range(te - ts):
            qpos = a_start + (qs + k)            # 1-based query position
            c1 = res[ts + k].find_atom("C1'", "*")
            if c1:
                out[qpos] = c1.pos
                if tseq[ts + k] == qseq[qs + k]:
                    n_ident += 1
    cov = len(out); span = a_end - a_start + 1
    print(f"  seg A2445[{a_start}-{a_end}] vs {cif}: covered {cov}/{span}, identical {n_ident}")
    return out


def main():
    out_csv = sys.argv[1]
    slots = {1: {}, 2: {}}
    for a_s, a_e, cif, slot in SEGMENTS:
        m = c1_map_for_segment(a_s, a_e, cif)
        slots[slot].update(m)
    n_slots = 2
    cols = ["ID", "resname", "resid"]
    for n in range(1, n_slots + 1):
        cols += [f"x_{n}", f"y_{n}", f"z_{n}"]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for i, b in enumerate(A2445):
            resid = i + 1
            row = {"ID": f"q_{resid}", "resname": b, "resid": resid}
            for n in range(1, n_slots + 1):
                p = slots[n].get(resid)
                row[f"x_{n}"] = f"{p.x:.3f}" if p else ""
                row[f"y_{n}"] = f"{p.y:.3f}" if p else ""
                row[f"z_{n}"] = f"{p.z:.3f}" if p else ""
            w.writerow(row)
    s1 = sum(1 for i in range(1, 457) if i in slots[1])
    s2 = sum(1 for i in range(1, 457) if i in slots[2])
    untempl = sum(1 for i in range(1, 457) if i not in slots[1] and i not in slots[2])
    print(f"\nWROTE {out_csv}")
    print(f"  slot1 (9C6I scaffold): {s1} positions")
    print(f"  slot2 (9FN2 SAMURI):   {s2} positions")
    print(f"  UNTEMPLATED (connector 276-319 + linker + termini): {untempl} positions")


if __name__ == "__main__":
    main()
