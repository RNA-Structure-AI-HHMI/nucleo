"""Build a CASP TS submission for M1435 (protein-RNA M-target) from a relaxed 5-model bundle.

M-target chain rule: protein -> ALPHABETIC 'A', RNA strands -> NUMERIC '0','1'
(matches the official template: chain A = 562-aa protein, 0 = 18-nt RNA, 1 = 42-nt RNA).
Our preds are chain A = protein, B = RNA18, C = RNA42 -> map A->A, B->0, C->1, protein first.

Coordinates come from the RELAXED (OpenMM) picks (clean clashscore). OpenMM zeroes B-factors and
strips the 5'-phosphate, AND it moves the sugar, so we do two restorations from the RAW pick:
  1. pLDDT back into the B-factor column, keyed by (chain, resnum, atomname).
  2. The 5'-phosphate P/OP1/OP2 at RNA res 1 -- REBUILT, not copied. Copying the raw coordinates
     onto the relaxed model breaks the P-O5' bond / C5'-O5'-P angle (OST stereochem flags it, and it
     clashed a docked sidechain -- verified on M1435). Instead phosphate_geom.rebuild_phosphate takes
     the RAW phosphate's internal geometry (bond/angle/dihedral off the raw C4'-C5'-O5' frame) and
     places it via NeRF onto the RELAXED C4'-C5'-O5' frame, then rotates the rigid {P,OP1,OP2} about
     the O5'-C5' axis (free beta torsion, preserves all bonds/angles) to the least-clashing rotamer.
     B-factors for these three atoms still come from the raw pick.
🚨 The CASP verification server REJECTS a model missing P/OP1/OP2 of RNA res 1 ("atom present in the
template not found in the model") -- they ARE in the official template. Only the terminal OP3 (which
the template omits) is optional, so we restore P/OP1/OP2 and drop OP3.

Header PFRMAT TS/TARGET/AUTHOR/METHOD; per model MODEL/PARENT N/A/ATOM/TER-per-chain/ENDMDL; END.
Usage: build_casp_m1435.py <relaxed_dir> <raw_dir> <author> <method.txt> <out.pdb>
"""
import os, sys
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phosphate_geom import rebuild_phosphate

# (submission_chain, our_model_chain) -- protein first, then the two RNA strands
CHAIN_MAP = [("A", "A"), ("0", "B"), ("1", "C")]


def parse_model(pdb):
    """our_chain -> ordered list of (resnum, resname, atomname, x, y, z, elem)."""
    chains = {}
    for ln in open(pdb):
        if not ln.startswith(("ATOM", "HETATM")):
            continue
        if (ln[76:78].strip() or ln[12:16].strip()[0]) == "H":
            continue
        ch = ln[21]
        chains.setdefault(ch, []).append((
            int(ln[22:26]), ln[17:20].strip(), ln[12:16].strip(),
            float(ln[30:38]), float(ln[38:46]), float(ln[46:54]),
            ln[76:78].strip() or ln[12:16].strip().lstrip("0123456789")[0]))
    return chains


def plddt_lookup(raw_pdb):
    """(chain,resnum,atomname) -> pLDDT (B-factor), + per-(chain,resnum) mean fallback,
    + the raw 5'-phosphate atoms (P/OP1/OP2 of res 1) per RNA chain and the raw res-1 sugar
    frame (O5'/C5'/C4') so the phosphate can be rebuilt consistently with the RELAXED sugar."""
    exact = {}
    per_res = defaultdict(list)
    phos = defaultdict(list)          # our_chain -> [(name, x, y, z, b, elem), ...] P/OP1/OP2 of res 1
    frame = defaultdict(dict)         # our_chain -> {O5'/C5'/C4': (x,y,z)} of res 1 (raw)
    for ln in open(raw_pdb):
        if not ln.startswith(("ATOM", "HETATM")):
            continue
        if (ln[76:78].strip() or ln[12:16].strip()[0]) == "H":
            continue
        ch = ln[21]; rn = int(ln[22:26]); an = ln[12:16].strip()
        b = float(ln[60:66]) if ln[60:66].strip() else 0.0
        exact[(ch, rn, an)] = b
        per_res[(ch, rn)].append(b)
        xyz = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
        if rn == 1 and an in ("P", "OP1", "OP2"):   # 5'-phosphate (drop OP3, template omits it)
            elem = ln[76:78].strip() or ("P" if an == "P" else "O")
            phos[ch].append((an, xyz[0], xyz[1], xyz[2], b, elem))
        if rn == 1 and an in ("O5'", "C5'", "C4'"):
            frame[ch][an] = xyz
    res_mean = {k: sum(v) / len(v) for k, v in per_res.items()}
    order = {"P": 0, "OP1": 1, "OP2": 2}
    for ch in phos:
        phos[ch].sort(key=lambda a: order[a[0]])
    return exact, res_mean, phos, frame


def atom_line(serial, name, resname, chain, resseq, x, y, z, b, elem):
    nm = name if len(name) >= 4 else " " + name.ljust(3)
    ln = ("ATOM  " + f"{serial:>5d}" + " " + nm + " " + f"{resname:>3s}" + " " + chain
          + f"{resseq:>4d}" + "    " + f"{x:8.3f}{y:8.3f}{z:8.3f}" + f"{1.00:6.2f}{b:6.2f}"
          + " " * 10 + f"{elem:>2s}")
    assert len(ln) <= 80, f"line {len(ln)}>80: {ln}"
    return ln


def ter_line(serial, resname, chain, resseq):
    return "TER   " + f"{serial:>5d}" + "      " + f"{resname:>3s}" + " " + chain + f"{resseq:>4d}"


def main():
    relaxed_dir, raw_dir, author, method_file, out = sys.argv[1:6]
    method = [l.rstrip() for l in open(method_file) if l.strip()]
    for m in method:
        assert len(f"METHOD {m}") <= 80, f"METHOD line >80: {m}"
    header = ["PFRMAT TS", "TARGET M1435", f"AUTHOR {author}"] + [f"METHOD {m}" for m in method]
    body = []
    n_fallback = 0
    for rk in range(1, 6):
        ch = parse_model(f"{relaxed_dir}/rank_{rk:02d}.pdb")
        exact, res_mean, phos, raw_frame = plddt_lookup(f"{raw_dir}/rank_{rk:02d}.pdb")
        body += [f"MODEL {rk}", "PARENT N/A"]
        serial = 0
        for sub_ch, our_ch in CHAIN_MAP:
            atoms = list(ch[our_ch])
            # Rebuild + re-inject the 5'-phosphate (P/OP1/OP2) at res 1 for RNA chains. OpenMM
            # strips it AND moves the sugar; copying raw coords breaks the P-O5' bond/angle (OST
            # stereochem flag) and can clash a docked sidechain. Instead reconstruct the phosphate
            # from the RAW pick's internal geometry (bonds/angles, all clean) placed onto the
            # RELAXED O5'/C5'/C4' frame, then rotate about O5'-C5' to the least-clashing rotamer.
            if (our_ch in phos and phos[our_ch] and our_ch in raw_frame
                    and all(a in raw_frame[our_ch] for a in ("O5'", "C5'", "C4'"))):
                rel_frame = {a: (x, y, z) for (rn, rname, a, x, y, z, elem) in atoms
                             if rn == 1 and a in ("O5'", "C5'", "C4'")}
                raw_phos_xyz = {an: (x, y, z) for (an, x, y, z, b, elem) in phos[our_ch]}
                # clash targets = everything EXCEPT P's covalent 1-2/1-3 neighbours (O5', C5' of
                # res 1); the res-1 sugar ring + nucleobase ARE real clash targets (else the sweep
                # can rotate the phosphate into its own base).
                other_heavy = [(x, y, z) for c2 in ch for (rn, rname, a, x, y, z, elem) in ch[c2]
                               if not (c2 == our_ch and rn == 1 and a in ("O5'", "C5'"))]
                rebuilt = rebuild_phosphate(raw_frame[our_ch], raw_phos_xyz, rel_frame, other_heavy)
                rname1 = next(a[1] for a in atoms if a[0] == 1)
                bmap = {an: b for (an, x, y, z, b, elem) in phos[our_ch]}
                emap = {an: elem for (an, x, y, z, b, elem) in phos[our_ch]}
                inject = [(1, rname1, an, rebuilt[an][0], rebuilt[an][1], rebuilt[an][2], emap[an])
                          for an in ("P", "OP1", "OP2")]
                for an in ("P", "OP1", "OP2"):
                    exact[(our_ch, 1, an)] = bmap[an]
                atoms = inject + atoms
            last = None
            for (rn, rname, an, x, y, z, elem) in atoms:
                serial += 1
                if (our_ch, rn, an) in exact:
                    b = exact[(our_ch, rn, an)]
                else:
                    b = res_mean.get((our_ch, rn), 50.0)
                    n_fallback += 1
                body.append(atom_line(serial, an, rname, sub_ch, rn, x, y, z, b, elem))
                last = (rname, rn)
            serial += 1
            body.append(ter_line(serial, last[0], sub_ch, last[1]))
        body.append("ENDMDL")
    open(out, "w").write("\n".join(header + body) + "\nEND\n")

    m1 = parse_model(f"{relaxed_dir}/rank_01.pdb")
    txt = open(out).read()
    print(f"wrote {out}")
    print(f"  model-1 atoms: protein(A)={len(m1['A'])} RNA(0)={len(m1['B'])} RNA(1)={len(m1['C'])}")
    print(f"  MODEL={txt.count(chr(10)+'MODEL ')+txt.startswith('MODEL ')} PARENT={txt.count('PARENT N/A')} "
          f"TER={sum(1 for l in txt.splitlines() if l.startswith('TER   '))} ENDMDL={txt.count('ENDMDL')} "
          f"END={txt.rstrip().endswith('END')}")
    bvals = [float(l[60:66]) for l in txt.splitlines() if l.startswith("ATOM")]
    print(f"  B-factor(pLDDT) range {min(bvals):.1f}..{max(bvals):.1f} (must NOT be uniform 0) | "
          f"pLDDT fallbacks: {n_fallback}")


if __name__ == "__main__":
    main()
