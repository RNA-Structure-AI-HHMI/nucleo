#!/usr/bin/env python3
"""Build the base-verified ITT motif supervision for R2352 (IC3 TLR variant) from the 9K9G reference.

Mirror of the R2351 ITT builder (projects/CAMPAIGN/20260608_R2351_itt). Each target ROI
residue t gets the reference atoms of RMAP[t] (base-verified target->reference residue map), renumbered to t.
All 27 canonical heavy atoms are written, so the diffusion loss enforces the full docked-TLR geometry incl.
the receptor docking REGISTER. Non-ROI residues are omitted -> coordinate_mask=0 -> unsupervised (the model
regenerates the scaffold).

R2352 specifics (vs R2350/R2351): the reference is an EXPERIMENTAL cryo-EM structure, 9K9G (Anabaena tRNA(Leu)
precursor, apo; Zhang 2026 Nat Chem Biol) which natively carries the group-IC3 tetraloop-receptor docked in
context. R2352 is a docking-REGISTER-shift case (not a single bulged U): the model docks the GNRA loop native-
like but the receptor-correct register is ~5 A off. ITT moves the whole memorized register onto 9K9G.

Base-verified map (target -> 9K9G, all identities checked below):
  GNRA loop      129-132 -> 56-59    (GAAA -> GAAA)  <- the loop DOCKED into this receptor (4.1 A min C1'),
                                                        NOT the distal GAAA@89-92 (35 A away). Chosen by
                                                        spatial proximity to the receptor, verified geometrically.
  receptor str-1 201-207 -> 206-212  (CCCUAAC -> CCCUAAC)
  receptor str-2 227-231 -> 221-225  (GAGGG -> GAGGG)
Outputs data/R2352/{seq.csv, coords_motif.csv}.
"""
import os, json, numpy as np
import biotite.structure.io.pdbx as pdbx

HERE = "$NUCLEO_REPO/projects/CAMPAIGN/20260608_R2352_itt"
CIF  = "$NUCLEO_REPO/projects/CAMPAIGN/atom_template/9K9G_motif.cif"  # cropped IC3 TLR ROI (source numbering)
SEQ_JSON = "$NUCLEO_REPO/projects/CAMPAIGN/fleet_inputs/R2352/bare_input.json"
OUT = os.path.join(HERE, "data/R2352"); os.makedirs(OUT, exist_ok=True)

ATOM_NAMES = ["P","OP1","OP2","O5'","O3'","C1'","C2'","O2'","C3'","C4'","O4'","C5'",
              "N1","C2","O2","N3","C4","N4","C5","C6","O4","N9","N7","C8","N6","N2","O6"]

# target -> 9K9G residue map (loop -> the DOCKED GAAA@56-59; strand1 +5; strand2 -6)
RMAP = {**{129+i: 56+i  for i in range(4)},   # loop   GAAA   129-132 -> 56-59 (docked tetraloop)
        **{201+i: 206+i for i in range(7)},   # str-1  CCCUAAC 201-207 -> 206-212
        **{227+i: 221+i for i in range(5)}}   # str-2  GAGGG  227-231 -> 221-225
MOTIF = sorted(RMAP)                          # 16 ROI residues
LOOP  = [129,130,131,132]
REC   = [201,202,203,204,205,206,207, 227,228,229,230,231]

SEQ = json.load(open(SEQ_JSON))[0]["sequences"][0]["rnaSequence"]["sequence"]

# reference heavy atoms indexed by (resid, atom_name)
c = pdbx.get_structure(pdbx.CIFFile.read(CIF), model=1); c = c[c.element != "H"]
ch = sorted(set(c.chain_id))[0]; c = c[c.chain_id == ch]
ref = {}; rbase = {}
for r, n, x, rn in zip(c.res_id, c.atom_name, c.coord, c.res_name):
    ref[(int(r), n)] = x; rbase[int(r)] = str(rn).strip()[-1]

# seq.csv (full target sequence)
with open(os.path.join(OUT, "seq.csv"), "w") as f:
    f.write("target_id,sequence,temporal_cutoff,description,source,pdb_id\n")
    f.write(f"R2352,{SEQ},2026-06-08,9K9G IC3 receptor-register motif overfit R2352,overfit,R2352\n")

# coords_motif.csv (ROI residues, reference coords, target-numbered)
hdr = ["ID","resname","resid"] + [f"{nm}_{ax}_1" for nm in ATOM_NAMES for ax in ("x","y","z")]
print(f"{'tgt':>4} {'qbase':>5} {'ref':>4} {'rbase':>5}  match  n_atoms")
bad = 0
with open(os.path.join(OUT, "coords_motif.csv"), "w") as f:
    f.write(",".join(hdr) + "\n")
    for t in MOTIF:
        rr = RMAP[t]; qb = SEQ[t-1]; rb = rbase[rr]
        match = qb == rb; bad += (not match)
        row = [f"R2352_{t}", qb, str(t)]; na = 0
        for nm in ATOM_NAMES:
            if (rr, nm) in ref:
                x, y, z = ref[(rr, nm)]; row += [f"{x:.3f}", f"{y:.3f}", f"{z:.3f}"]; na += 1
            else:
                row += ["", "", ""]
        f.write(",".join(row) + "\n")
        print(f"{t:>4} {qb:>5} {rr:>4} {rb:>5}  {'OK' if match else 'MISMATCH':>5}  {na}")
print(f"\nbase-identity mismatches: {bad} (must be 0); motif residues: {len(MOTIF)}")

# ---- geometry sanity: docked TLR register ----
def cc(t, nm): return ref[(RMAP[t], nm)]
L = np.array([cc(t, "C1'") for t in LOOP]); R = np.array([cc(t, "C1'") for t in REC])
print(f"\ngeometry: loop<->receptor min C1' = {np.linalg.norm(L[:,None]-R[None],axis=-1).min():.1f} A (docked)")
print(f"wrote {OUT}/seq.csv + coords_motif.csv")
