"""Build the slot-5 (4-SL) contact-map input JSON for R2341.
Full-molecule 4-SL 2D = tRNA + insert base pairs of a clean 5-SL prediction (slot 1),
with the SLIII/SLIV region (R2341 58-112) swapped to the combined SL III/IV hairpin.
Emits conditioning.contact_pairs (1-based [i,j]) + saves the 4-SL dbn for obedience."""
import json, subprocess, tempfile, os
from pathlib import Path

EXP = Path("$NUCLEO_REPO/projects/CAMPAIGN")
DSSR = "x3dna-dssr"
R2341 = ("GCCCGGAUAGCUCAGUCGGUAGAGCAGCGGAGGAAGCACUAUCAAUGGAUAGUGCAACAGCAGAACAAUU"
         "UGCUGAGGGCUAUUGAGGCGCAACAACAUCUGUUGCAACUCACAGUCUGGGGCAUCAAGCAGCUCCAGGC"
         "AAGAAUCCUCCGCGGGUCCAGGGUUCAAGUCCCUGUUCGGGCGCCA")
SL34 = (58, 112)   # R2341 1-based SLIII+linker+SLIV span

def parse_pairs(db):
    pairs, st = [], {}
    op = "([{<"; cl = ")]}>"; m = {c: o for o, c in zip(op, cl)}
    for i, ch in enumerate(db):
        if ch in op: st.setdefault(ch, []).append(i)
        elif ch in cl and st.get(m[ch]): pairs.append((st[m[ch]].pop() + 1, i + 1))
    return pairs

# 1. DSSR slot-1 (clean 5-SL) -> full 186-nt base pairs (tRNA + 5-SL insert)
tmp = tempfile.mkdtemp()
subprocess.run([DSSR, f"-i={EXP/'openmm/full/slot_1_pdb.openmm.full.pdb'}", "--output=o.txt"],
               cwd=tmp, capture_output=True, text=True)
dbn = [l.strip() for l in open(os.path.join(tmp, "dssr-2ndstrs.dbn")) if l.strip() and not l.startswith(">")][1]
slot1_pairs = parse_pairs(dbn)
print(f"slot1 full 2D: {len(dbn)} nt, {len(slot1_pairs)} pairs")

# 2. combined SL III/IV on R2341[57:112]
def comp(x, y): return (x + y) in ("AU", "UA", "GC", "CG", "GU", "UG")
def combined(s):
    L = len(s); d = ["."] * L; i, j = 0, L - 1
    while i < j - 3:
        if comp(s[i], s[j]): d[i] = "("; d[j] = ")"; i += 1; j -= 1
        elif comp(s[i + 1], s[j]): i += 1
        elif comp(s[i], s[j - 1]): j -= 1
        else: i += 1; j -= 1
    return d
sub = R2341[SL34[0] - 1:SL34[1]]
cdb = combined(sub)
comb_pairs = [(SL34[0] + a, SL34[0] + b) for a, b in parse_pairs("".join(cdb))]

# 3. final 4-SL pairs = slot1 pairs outside SLIII/SLIV region + combined region pairs
inreg = lambda x: SL34[0] <= x <= SL34[1]
keep = [(a, b) for a, b in slot1_pairs if not (inreg(a) or inreg(b))]
pairs4sl = sorted(keep + comb_pairs)
print(f"4-SL contact_pairs: {len(pairs4sl)} (kept {len(keep)} non-SLIII/IV + {len(comb_pairs)} combined)")

# 4. build a 4-SL dbn string for obedience reference (nested only)
db4 = ["."] * len(R2341); added = []
for a, b in pairs4sl:
    if not any((a < c < b < d) or (c < a < d < b) for c, d in added):
        db4[a - 1] = "("; db4[b - 1] = ")"; added.append((a, b))
db4 = "".join(db4)
(EXP / "fleet_inputs").mkdir(exist_ok=True)
(EXP / "fleet_inputs" / "R2341_4SL.dbn").write_text(f">R2341_4SL\n{R2341}\n{db4}\n")

# 5. input JSON
doc = [{"name": "R2341", "sequences": [{"rnaSequence": {"sequence": R2341, "count": 1}}],
        "conditioning": {"contact_pairs": [[a, b] for a, b in pairs4sl]}}]
(EXP / "fleet_inputs" / "input_contacts_4SL.json").write_text(json.dumps(doc, indent=2))
print(f"wrote fleet_inputs/input_contacts_4SL.json + R2341_4SL.dbn")
print(f"4-SL dbn (nested): {db4}")
