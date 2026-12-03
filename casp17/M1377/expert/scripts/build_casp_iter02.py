"""Build the iter02 M1377 AI_HHMI CASP submission (rank3 = crosslink candA).

Identical to build_casp_template_exact.py EXCEPT model 3 is the crosslink-guided
candA (cond_b_msa 101/0), replacing the redundant epitope_b sibling. Models 1,2,4,5
are byte-for-byte the same sources as the CASP-accepted iter01 bundle, so only the
model-3 block changes. Output: chains A (VEGF-A) + B (VEGF-B) + 0 (RNA), OP3/OXT
injected, elements derived from atom name, full TER records, pLDDT in B-factor.
"""
from __future__ import annotations
import os, sys, collections

ROOT = "$NUCLEO_REPO/projects/CAMPAIGN"
TEMPLATE = "<CASP M1377 template PDB>"  # redacted in this record copy; the original path was a local paste cache that no longer exists
AUTHOR = "<registration code withheld>"  # redacted in this record copy
METHOD = f"{ROOT}/strategy_posehedge/method.txt"
STOICH = sys.argv[1] if len(sys.argv) > 1 else "a2r1"
OUT = f"{ROOT}/strategy_posehedge/iter02/M1377_DASLAB_AI_HHMI_posehedge_iter02.pdb"

PH = f"{ROOT}/strategy_posehedge"
# iter02: slot 3 = candA (crosslink cond_b_msa 101/0); slots 1,2,4,5 unchanged from the accepted bundle
RELAX = {1: f"{PH}/steered/rank_01_steered.pdb", 2: f"{PH}/openmm/rank_02_raw.openmm.pdb",
         3: f"{PH}/iter02/openmm/rank_03_raw.openmm.pdb", 4: f"{PH}/openmm/rank_04_raw.openmm.pdb",
         5: f"{PH}/openmm2/rank_05_raw.openmm.pdb"}
RAW = {1: f"{PH}/staging/rank_01_raw.pdb", 2: f"{PH}/staging/rank_02_raw.pdb",
       3: f"{PH}/iter02/staging/rank_03_raw.pdb", 4: f"{PH}/staging/rank_04_raw.pdb",
       5: f"{PH}/staging2/rank_05_raw.pdb"}
SUBCHAINS = ([("A", "A", "A"), ("B", "B", "A"), ("0", "C", "0")] if STOICH == "a2r1"
             else [("A", "A", "A"), ("0", "C", "0")])


def parse_model(pdb):
    d = {}
    for ln in open(pdb):
        if not ln.startswith(("ATOM", "HETATM")):
            continue
        ch = ln[21]; rn = int(ln[22:26]); an = ln[12:16].strip()
        x, y, z = float(ln[30:38]), float(ln[38:46]), float(ln[46:54])
        b = float(ln[60:66]) if ln[60:66].strip() else 0.0
        d[(ch, rn, an)] = (x, y, z, b)
    return d


def template_specs():
    raw_lines = {"A": [], "0": []}
    rn2name = {}
    for ln in open(TEMPLATE):
        if not ln.startswith("ATOM"):
            continue
        ch = ln[21]; rn = int(ln[22:26]); an = ln[12:16].strip()
        raw_lines[ch].append((rn, an))
        rn2name[(ch, rn)] = ln[17:20].strip()
    specs = {}
    for ch, atoms in raw_lines.items():
        seq = []
        is_rna = (ch == "0")
        for rn, an in atoms:
            if is_rna and rn == 1 and an == "P":
                seq.append((1, "OP3"))
            seq.append((rn, an))
        if not is_rna:
            rmax = seq[-1][0]
            seq.append((rmax, "OXT"))
        specs[ch] = seq
    return specs, rn2name


def atom_line(serial, name, resname, chain, resseq, x, y, z, b):
    nm = name if len(name) >= 4 else " " + name.ljust(3)
    elem = name.lstrip("0123456789")[0]
    return ("ATOM  " + f"{serial:>5d}" + " " + nm + " " + f"{resname:>3s}" + " "
            + chain + f"{resseq:>4d}" + "    "
            + f"{x:8.3f}{y:8.3f}{z:8.3f}" + f"{1.00:6.2f}{b:6.2f}"
            + " " * 10 + f"{elem:>2s}")


def ter_line(serial, resname, chain, resseq):
    return "TER   " + f"{serial:>5d}" + "      " + f"{resname:>3s}" + " " + chain + f"{resseq:>4d}"


def main():
    specs, rn2name = template_specs()
    method = [l.rstrip() for l in open(METHOD) if l.strip()]
    out = ["PFRMAT TS", "TARGET M1377", f"AUTHOR {AUTHOR}"] + [f"METHOD {m}" for m in method]
    missing = 0
    for rk in range(1, 6):
        relax = parse_model(RELAX[rk]); raw = parse_model(RAW[rk])
        out += [f"MODEL {rk}", "PARENT N/A"]
        serial = 0
        for sub_ch, mdl_ch, tpl_ch in SUBCHAINS:
            last = None
            for rn, an in specs[tpl_ch]:
                key = (mdl_ch, rn, an)
                src = relax.get(key) or raw.get(key)
                if src is None:
                    missing += 1
                    continue
                x, y, z, _ = src
                b = raw.get(key, (0, 0, 0, 0))[3]
                serial += 1
                resname = rn2name[(tpl_ch, rn)]
                out.append(atom_line(serial, an, resname, sub_ch, rn, x, y, z, b))
                last = (resname, rn)
            serial += 1
            out.append(ter_line(serial, last[0], sub_ch, last[1]))
        out.append("ENDMDL")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write("\n".join(out) + "\nEND\n")
    print(f"wrote {OUT}  (missing atoms across all models: {missing})")

    c = collections.Counter(); inmodel = False; blank_elem = 0
    for ln in open(OUT):
        if ln.startswith("MODEL 1"): inmodel = True
        elif ln.startswith("ENDMDL") and inmodel: break
        elif inmodel and ln.startswith("ATOM"):
            c[ln[21]] += 1
            if not ln[76:78].strip(): blank_elem += 1
    txt = open(OUT).read()
    print(f"model-1 atoms per chain: A={c['A']} B={c['B']} 0={c['0']}  (passing: A=1492 B=1492 0=5866)")
    print(f"OP3 lines: {txt.count(' OP3 ')}   OXT lines: {txt.count(' OXT ')}   (a2r1 expect OP3=5, OXT=10)")
    print(f"blank-element protein atoms in model 1: {blank_elem}  (want 0)")
    print(f"full TER records: {sum(1 for l in txt.splitlines() if l.startswith('TER   '))}")
    print(f"MODEL records: {txt.count(chr(10)+'MODEL ')+txt.startswith('MODEL ')}  ENDMDL: {txt.count('ENDMDL')}")


if __name__ == "__main__":
    main()
