"""Build a CASP TS submission for M1439 (protein-RNA M-target) from a relaxed 5-model bundle.
Chain rule (M-target): protein -> ALPHABETIC 'A', RNA -> NUMERIC '0' (our preds are RNA=chain A, protein=chain B).
Order: protein A first, then RNA 0 (matches accepted M1377). Keeps all heavy atoms incl. RNA 5'-OP3 + protein
OXT, element col, per-atom pLDDT in B-factor. Header PFRMAT TS/TARGET/AUTHOR/METHOD; per model MODEL/PARENT N/A/
ATOM/TER-per-chain/ENDMDL; END footer. Usage: build_casp_m1439.py <relaxed_dir> <author> <method.txt> <out.pdb>
"""
import sys, os

# (submission_chain, our_model_chain)  -- protein first, then RNA
CHAIN_MAP = [("A", "B"), ("0", "A")]

def parse_model(pdb):
    """our_chain -> ordered list of (resnum, resname, atomname, x, y, z, b, elem)."""
    chains = {}
    for ln in open(pdb):
        if not ln.startswith(("ATOM", "HETATM")): continue
        if (ln[76:78].strip() or ln[12:16].strip()[0]) == "H": continue   # drop any H
        ch = ln[21]
        chains.setdefault(ch, []).append((
            int(ln[22:26]), ln[17:20].strip(), ln[12:16].strip(),
            float(ln[30:38]), float(ln[38:46]), float(ln[46:54]),
            float(ln[60:66]) if ln[60:66].strip() else 0.0,
            ln[76:78].strip() or ln[12:16].strip().lstrip("0123456789")[0]))
    return chains

def atom_line(serial, name, resname, chain, resseq, x, y, z, b, elem):
    nm = name if len(name) >= 4 else " " + name.ljust(3)      # cols 13-16
    ln = ("ATOM  " + f"{serial:>5d}" + " " + nm + " " + f"{resname:>3s}" + " " + chain
          + f"{resseq:>4d}" + "    " + f"{x:8.3f}{y:8.3f}{z:8.3f}" + f"{1.00:6.2f}{b:6.2f}"
          + " " * 10 + f"{elem:>2s}")
    assert len(ln) <= 80, f"line {len(ln)}>80: {ln}"
    return ln

def ter_line(serial, resname, chain, resseq):
    return "TER   " + f"{serial:>5d}" + "      " + f"{resname:>3s}" + " " + chain + f"{resseq:>4d}"

def main():
    relaxed_dir, author, method_file, out = sys.argv[1:5]
    method = [l.rstrip() for l in open(method_file) if l.strip()]
    for m in method: assert len(f"METHOD {m}") <= 80, f"METHOD line >80: {m}"
    header = ["PFRMAT TS", "TARGET M1439", f"AUTHOR {author}"] + [f"METHOD {m}" for m in method]
    body = []
    for rk in range(1, 6):
        pdb = f"{relaxed_dir}/rank_{rk:02d}.pdb"
        ch = parse_model(pdb)
        body += [f"MODEL {rk}", "PARENT N/A"]
        serial = 0
        for sub_ch, our_ch in CHAIN_MAP:
            atoms = ch[our_ch]
            last = None
            for (rn, rname, an, x, y, z, b, elem) in atoms:
                serial += 1
                body.append(atom_line(serial, an, rname, sub_ch, rn, x, y, z, b, elem))
                last = (rname, rn)
            serial += 1
            body.append(ter_line(serial, last[0], sub_ch, last[1]))
        body.append("ENDMDL")
    open(out, "w").write("\n".join(header + body) + "\nEND\n")
    # summary
    m1 = parse_model(f"{relaxed_dir}/rank_01.pdb")
    print(f"wrote {out}")
    print(f"  models 5 | model-1 atoms: protein(A)={len(m1['B'])} RNA(0)={len(m1['A'])}")
    txt = open(out).read()
    print(f"  MODEL={txt.count(chr(10)+'MODEL ')+txt.startswith('MODEL ')} PARENT={txt.count('PARENT N/A')} "
          f"TER={sum(1 for l in txt.splitlines() if l.startswith('TER   '))} ENDMDL={txt.count('ENDMDL')} END={txt.rstrip().endswith('END')}")
    print(f"  OP3 lines={txt.count(' OP3 ')} (want 5) | OXT lines={txt.count(' OXT ')} (want 5)")

if __name__ == "__main__":
    main()
