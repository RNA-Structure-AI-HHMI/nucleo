#!/usr/bin/env python3
"""Build the M2415 complex input JSON (U1 snRNP + 5'SS substrate + splicing-modulator ligand).
12 subunits: 2 RNA (U1 snRNA + 5'SS) + 10 protein (U1-70K, U1-A, U1-C, 7x Sm) + 1 ligand (SMILES).
--reduced emits the RNA-focused core (U1 snRNA + 5'SS + the 3 U1-specific proteins + ligand) for a
memory-tractable first pass."""
import json, argparse, os

# (identity, kind, sequence). Order = CASP subunit order 1..12.
SUBUNITS = [
    ("U1_snRNA",  "rna", "GGAUACUUACCUGGCAGGGGAGAUACCAUGAUCACGAAGGUGGUUUUCCCAGGGCGAGGCUUAUCCAUUGCACUCCGGAUGUGCUGACCCCUGCGAUUUCCCCAAAUGUGGGAAACUCGACUGCAUAAUUUGUGGUAGUGGGGGACUGCGUUCGCGCUUUCCCCUG"),
    ("5pSS_substrate", "rna", "AGAGUAAGUC"),
    ("U1_70K",    "prot", "GSMTQFLPPNLLALFAPRDPIPYLPPLEKLPHEKHHNQPYCGIAPYIREFEDPRDAPPPTRAETREERMERKRREKIERRQQEVETELKMWDPHNDPNAQGDAFKTLFVARVNYDTTESKLRREFEVYGPIKRIHMVYSKRSGKPRGYAFIEYEHERDMHSAYKHADGKKIDGRRVLVDVERGRTVKGWRPRRLGGGLGGTRRGGADVNIRHSGRDDT"),
    ("U1_A",      "prot", "GHMAVPETRPNHTIYINNLNEKIKKDELKKSLYAIFSQFGQILDILVSRSLKMRGQAFVIFKEVSSATNALRSMQGFPFYDKPMRIQYAKTDSDIIAKMKGTFVERDRKREKR"),
    ("U1_C",      "prot", "GSMPKFYCDYCDTYLTHDSPSVRKTHCSGRKHKENVKDYYQKWMEEQAQSLIDKTTAAFQQGK"),
    ("Sm_D3",     "prot", "GSMKLVRFLMKLSHETVTIELKNGTQVHGTITGVDVSMNTHLKAVKMTLKNREPVQLETLSIRGNNIRYFILPDSLPLDTLLVDV"),
    ("Sm_B",      "prot", "MTPEELQKREEEEFNTGPLSVLTQSVKNNTQVLINCRNNKKLLGRVKAFDRHCNMVLENVKEMWTEVPKSGKGKKKSKPVNKDRYISKMFLRGDSVIVVLRNPLIAGK"),
    ("Sm_D1",     "prot", "GSMTVGKSSKMLQHIDYRMRCILQDGRIFIGTFKAFDKHMNLILCDCDEFRKIKPKNSKQAEREEKRVLGLVLLRGENLVSMTVEGPPPKDTGIARV"),
    ("Sm_D2",     "prot", "MSIGVPIKVLHEAEGHIVTCETNTGEVYRGKLIEAEDNMNCQMSNITVTYRDGRVAQLEQVYIRGSKIRFLILPDMLKNAPMLKSMKNKNQGSGAGRGKAAILKAQVAARGRGRGMGRGNIFQKRR"),
    ("Sm_E",      "prot", "GSMAYRGQGQKVQKVMVQPINLIFRYLQNRSRIQVWLYEQVNMRIEGCIIGFDEYMNLVLDDAEEIHSKTKSRKQLGRIMLKGDNITLLQSVSN"),
    ("Sm_F",      "prot", "MSLPLNPKPFLNGLTGKPVMVKLKWGMEYKGYLVSVDGYMNMQLANTEEYIDGALSGHLGEVLIRCNNVLYIRGV"),
    ("Sm_G",      "prot", "MSKAHPPELKKFMDKKLSLKLNGGRHVQGILRGFDPFMNLVIDECVEMATSGQQNNIGMVVIRGNSIIMLEALERV"),
]
LIGAND = "CN(C1CC(C)(C)NC(C)(C)C1)c1ncc(nn1)-c1ccc(cc1O)-n1nccn1"
# RNA-focused reduced core: U1 snRNA directly binds U1-70K (SLI), U1-A (SLII), U1-C (5'SS duplex helix).
REDUCED = {"U1_snRNA", "5pSS_substrate", "U1_70K", "U1_A", "U1_C"}

def build(reduced=False):
    seqs = []
    for name, kind, seq in SUBUNITS:
        if reduced and name not in REDUCED:
            continue
        if kind == "rna":
            seqs.append({"rnaSequence": {"sequence": seq, "count": 1}})
        else:
            seqs.append({"proteinChain": {"sequence": seq, "count": 1}})
    seqs.append({"ligand": {"ligand": LIGAND, "count": 1}})
    return [{"name": "M2415", "sequences": seqs}]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reduced", action="store_true", help="RNA-focused core only (U1 snRNA + 5'SS + U1-70K/A/C + ligand)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    obj = build(a.reduced)
    n_res = sum(len(s.get("rnaSequence", s.get("proteinChain", {})).get("sequence", "")) for e in obj for s in e["sequences"] if "ligand" not in s)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(obj, open(a.out, "w"), indent=1)
    print(f"wrote {a.out}: {len(obj[0]['sequences'])} entries, {n_res} polymer residues"
          f"{' (REDUCED core)' if a.reduced else ' (FULL 12-subunit)'}")
