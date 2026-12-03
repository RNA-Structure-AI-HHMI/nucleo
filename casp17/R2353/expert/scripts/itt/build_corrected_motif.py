#!/usr/bin/env python3
"""Build the base-verified ITT motif supervision for R2353 (Vc2 TLR variant) from the 3MXH reference.

Mirror of the R2352 ITT builder. Each target ROI residue t gets the reference atoms of RMAP[t] (base-verified
target->reference residue map), renumbered to t. All 27 canonical heavy atoms are written so the diffusion loss
enforces the full docked-TLR geometry (the receptor docking REGISTER). Non-ROI residues are omitted ->
coordinate_mask=0 -> unsupervised (the model regenerates the scaffold).

R2353 specifics (vs R2352): construct is the L-16 variant = R2352 body + **5 prepended 5' nt (GGUUU)** ->
all body residues shift +5; AND the receptor is the Vc2 variant (differs from IC3 at 4 positions). Reference =
3MXH (crystal of the V. cholerae c-di-GMP riboswitch Vc2; chain R is the RNA, chain P a crystallization protein),
which natively carries the Vc2 GNRA tetraloop-receptor. The cognate docked tetraloop GAAA@32-35 was verified
GEOMETRICALLY (closing pair C31:G36 2.7 A; A-minor A34<->U60, A35<->C59/G79, A33<->A62; loop<->receptor ~3 A) --
3MXH has only ONE GNRA TLR, no multi-TLR ambiguity.

Base-verified map (target -> 3MXH chain R), all identities checked below:
  GNRA loop      134-137 -> 32-35   (GAAA -> GAAA)
  receptor str-1 206-212 -> 58-64   (CCUAAAC -> CCUAAAC)
  receptor str-2 232-236 -> 76-80   (GUAGG -> GUAGG)
Outputs data/R2353/{seq.csv, coords_motif.csv}.
"""
import os, json, numpy as np
import biotite.structure.io.pdbx as pdbx

HERE = "$NUCLEO_REPO/projects/CAMPAIGN/20260608_R2353_itt"
CIF  = "$NUCLEO_REPO/projects/CAMPAIGN/atom_template/3MXH_motif.cif"  # cropped Vc2 TLR ROI
SEQ_JSON = "$NUCLEO_REPO/projects/CAMPAIGN/fleet_inputs/R2353/bare_input.json"
OUT = os.path.join(HERE, "data/R2353"); os.makedirs(OUT, exist_ok=True)

ATOM_NAMES = ["P","OP1","OP2","O5'","O3'","C1'","C2'","O2'","C3'","C4'","O4'","C5'",
              "N1","C2","O2","N3","C4","N4","C5","C6","O4","N9","N7","C8","N6","N2","O6"]

# target -> 3MXH chain R residue map
RMAP = {**{134+i: 32+i for i in range(4)},   # loop   GAAA    134-137 -> 32-35
        **{206+i: 58+i for i in range(7)},   # str-1  CCUAAAC 206-212 -> 58-64
        **{232+i: 76+i for i in range(5)}}   # str-2  GUAGG   232-236 -> 76-80
MOTIF = sorted(RMAP)                         # 16 ROI residues
LOOP  = [134,135,136,137]
REC   = [206,207,208,209,210,211,212, 232,233,234,235,236]

SEQ = json.load(open(SEQ_JSON))[0]["sequences"][0]["rnaSequence"]["sequence"]

# reference heavy atoms (chain A, relabeled from R, RNA only) indexed by (resid, atom_name)
c = pdbx.get_structure(pdbx.CIFFile.read(CIF), model=1); c = c[c.element != "H"]
c = c[c.chain_id == "A"]
c = c[[str(x).strip() in ("A", "U", "G", "C") for x in c.res_name]]
ref = {}; rbase = {}
for r, n, x, rn in zip(c.res_id, c.atom_name, c.coord, c.res_name):
    ref[(int(r), n)] = x; rbase[int(r)] = str(rn).strip()[-1]

# seq.csv (full target sequence)
with open(os.path.join(OUT, "seq.csv"), "w") as f:
    f.write("target_id,sequence,temporal_cutoff,description,source,pdb_id\n")
    f.write(f"R2353,{SEQ},2026-06-08,3MXH Vc2 receptor-register motif overfit R2353,overfit,R2353\n")

# coords_motif.csv (ROI residues, reference coords, target-numbered)
hdr = ["ID","resname","resid"] + [f"{nm}_{ax}_1" for nm in ATOM_NAMES for ax in ("x","y","z")]
print(f"{'tgt':>4} {'qbase':>5} {'ref':>4} {'rbase':>5}  match  n_atoms")
bad = 0
with open(os.path.join(OUT, "coords_motif.csv"), "w") as f:
    f.write(",".join(hdr) + "\n")
    for t in MOTIF:
        rr = RMAP[t]; qb = SEQ[t-1]; rb = rbase.get(rr, "?")
        match = qb == rb; bad += (not match)
        row = [f"R2353_{t}", qb, str(t)]; na = 0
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
