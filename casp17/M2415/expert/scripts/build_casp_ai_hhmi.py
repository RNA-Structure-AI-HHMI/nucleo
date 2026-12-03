#!/usr/bin/env python3
"""Build the DASLAB_AI_HHMI CASP submission for M2415 from the iter02 expert-selected 5 picks
(m1,m2,m4,m5,m6 -- m3 dropped: its in-bulged N4-flip is sterically frustrated).

Format is byte-structure-identical to the iter01 AI_HHMI_SRV submission (same CASP chain scheme,
atom order, residue numbering, atom names, TER/MODEL/ENDMDL layout); only the coordinates + B-factors
(the iter02 holo-relaxed models), the AUTHOR code, and the METHOD text change.

CASP M-target chain scheme (from iter01): RNA numeric 0=U1 snRNA, 1=5'SS; ligand chain 2 (HETATM l01,
generic prime-free names C1/N1/.../O1/...N8); 10 proteins alphabetic A-J.
bio->CASP: U->0 S->1 K->A A->B C->C 1->D 2->E B->F 3->G E->H F->I G->J L->2.

The iter02 review models are 5'-OH (holo relax stripped the 5'-phosphate); res 1 of both RNA chains gets
its P/OP1/OP2/OP3 rebuilt from the RAW pick's internal geometry onto the relaxed sugar (NeRF), per
scripts/rebuild_5p_phosphate.py.
"""
import sys, numpy as np
sys.path.insert(0, "scripts")
import rebuild_5p_phosphate as r5p

EXP = "projects/CAMPAIGN/iterations"
IT1 = f"{EXP}/iter01_ahs_srv_basis/M2415_DASLAB_AI_HHMI_SRV.pdb"
RP  = f"{EXP}/iter02_feedback_hedges/review_package/models"
POOL= "projects/CAMPAIGN/fleet_outputs_grid"
OUT = f"{EXP}/iter02_feedback_hedges/submission_5/M2415_DASLAB_AI_HHMI.pdb"
AUTHOR = "<AUTHOR code withheld>"   # DASLAB AI_HHMI (skill: AUTHOR codes stable)

# submission order (MODEL 1..5) and the raw pick that carries the res1 phosphate geometry
MODELS = [
  ("m1_primary_engaged",     f"{POOL}/6QX9_Zn/M2415/seed_330/predictions/M2415_seed_330_sample_12.pdb"),
  ("m2_clean_engaged",       f"{POOL}/6QX9_Zn/M2415/seed_331/predictions/M2415_seed_331_sample_10.pdb"),
  ("m4_hedgeB_extrahelical", f"{POOL}/freeA/M2415/seed_771/predictions/M2415_seed_771_sample_12.pdb"),
  ("m5_hedgeAB_combined",    f"{POOL}/freeA_N4in/M2415/seed_772/predictions/M2415_seed_772_sample_1.pdb"),
  ("m6_isolated",            f"{POOL}/4PJO/M2415/seed_105/predictions/M2415_seed_105_sample_3.pdb"),
]
CASP2BIO = {'0':'U','1':'S','A':'K','B':'A','C':'C','D':'1','E':'2','F':'B','G':'3','H':'E','I':'F','J':'G','2':'L'}
PHOS_CHAINS = {'0','1'}   # CASP RNA chains that need a rebuilt 5'-phosphate on res 1
PHOS_ATOMS = ("P","OP1","OP2","OP3")

METHOD = [
 "Nucleo (AlphaFold3/Protenix-style) joint prediction of the U1 snRNP holo",
 "complex: U1 snRNA, the 5' splice-site substrate RNA, U1-70K, U1-A, U1-C,",
 "the seven Sm proteins, and the branaplam-class splicing modulator (12",
 "subunits plus ligand). AI_HHMI expert-curated arm. The base pool was",
 "produced by an inference-time-conditioned specialist: an inference-time-",
 "trained checkpoint steered by (1) a per-residue C1'/token-3D scaffold",
 "template of the invariant U1 snRNP core from crystal structures 6QX9",
 "(spliceosome-engaged) and 4PJO (isolated particle); (2) an atom-level",
 "template of the drug pocket (the 5' splice-site:U1 minus-1-A-bulge duplex",
 "plus shared ligand moieties) from the branaplam:duplex crystal 8R63; and",
 "(3) coarse contact restraints for the three pharmacophore anchors (R1",
 "phenol to minus-1-A N6, R2 triazine wedge between U1 C10/C11, R3 piperidine",
 "to U1 C11 phosphate). Protein and RNA chains were modeled from single",
 "sequence. The five models were selected by expert review to span the two",
 "principal structural uncertainties: the minus-1-A bulge state (in-bulged in",
 "models 1, 2 and 5; extrahelical in models 3 and 4) and the triazine core",
 "orientation (N3-inward, with the N4-inward flip in model 4), across the",
 "engaged (6QX9; models 1-4) and isolated (4PJO; model 5) particle",
 "arrangements. Each model was declashed by a full-complex holo-restrained",
 "OpenMM minimization (amber14 with a GAFF ligand) that relieves ligand-RNA",
 "over-insertion while restraining the backbone and the pharmacophore anchors.",
 "Per-atom pLDDT is in the B-factor column.",
]

def parse_model1_template(path):
    """ordered lines (ATOM/HETATM/TER) of iter01 MODEL 1."""
    lines=[]; inm=False
    for ln in open(path):
        if ln.startswith("MODEL"):
            if inm: break
            inm=True; continue
        if inm and ln[:6].strip() in ("ATOM","HETATM","TER"):
            lines.append(ln.rstrip("\n"))
    return lines

def load_bio(path):
    """(biochain,resnum,name)->(x,y,z,b); also res1 sugar frames + per-res1 mean B for U,S."""
    d={}; frames={}; res1b={'U':[], 'S':[]}
    for ln in open(path):
        if ln[:6].strip() not in ("ATOM","HETATM") or len(ln)<66: continue
        el=(ln[76:78].strip() or ln[12:16].strip()[0])
        if el=='H': continue
        ch=ln[21]; rn=int(ln[22:26]); nm=ln[12:16].strip()
        xyz=(float(ln[30:38]),float(ln[38:46]),float(ln[46:54])); b=float(ln[60:66])
        d[(ch,rn,nm)]=(xyz,b)
        if ch in ('U','S') and rn==1:
            res1b[ch].append(b)
            if nm in ("O5'","C5'","C4'"): frames.setdefault(ch,{})[nm]=xyz
    return d, frames, {c:(np.mean(v) if v else 50.0) for c,v in res1b.items()}

def raw_res1_phos(path):
    """pred chain A(U1)->bio U, B(5'SS)->bio S : res1 sugar frame + P/OP1/OP2/OP3."""
    fr={'U':{}, 'S':{}}; ph={'U':{}, 'S':{}}
    predmap={'A':'U','B':'S'}
    for ln in open(path):
        if ln[:6].strip() not in ("ATOM","HETATM"): continue
        ch=ln[21]
        if ch not in predmap or int(ln[22:26])!=1: continue
        bc=predmap[ch]; nm=ln[12:16].strip(); xyz=(float(ln[30:38]),float(ln[38:46]),float(ln[46:54]))
        if nm in ("O5'","C5'","C4'"): fr[bc][nm]=xyz
        if nm in PHOS_ATOMS: ph[bc][nm]=xyz
    return fr, ph

def rebuild_phos4(raw_frame, raw_phos, relaxed_frame, other_heavy):
    """P/OP1/OP2/OP3 on the relaxed sugar from the raw internal geometry (NeRF), declashed."""
    rC4,rC5,rO5 = raw_frame["C4'"],raw_frame["C5'"],raw_frame["O5'"]
    P=raw_phos["P"]
    ic={a:(r5p._bond(raw_phos[a], (rO5 if a=="P" else P)),
           r5p._angle(raw_phos[a],(rO5 if a=="P" else P),(rC5 if a=="P" else rO5)),
           r5p._dihedral(raw_phos[a],(rO5 if a=="P" else P),(rC5 if a=="P" else rO5),(rC4 if a=="P" else rC5)))
        for a in PHOS_ATOMS}
    xC4,xC5,xO5 = relaxed_frame["C4'"],relaxed_frame["C5'"],relaxed_frame["O5'"]
    Pn=r5p._nerf(xC4,xC5,xO5,*ic["P"])
    grp=[Pn]+[r5p._nerf(xC5,xO5,Pn,*ic[a]) for a in ("OP1","OP2","OP3")]
    oh=np.array(other_heavy) if len(other_heavy) else np.zeros((0,3))
    def md(pts): return 99.0 if not len(oh) else float(min(np.linalg.norm(oh-np.array(p),axis=1).min() for p in pts))
    axis=np.array(xC5)-np.array(xO5)
    if md(grp)<2.5:
        best=(md(grp),grp)
        for deg in range(5,360,5):
            rot=r5p._rotate_about_axis(grp,xO5,axis,deg); m=md(rot)
            if m>best[0]: best=(m,rot)
        grp=best[1]
    return {a:tuple(grp[i]) for i,a in enumerate(PHOS_ATOMS)}

def fmt(line, serial, xyz, b):
    return f"{line[:6]}{serial:5d}{line[11:30]}{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{line[54:60]}{b:6.2f}{line[66:]}"

tmpl = parse_model1_template(IT1)
out=["PFRMAT TS", "TARGET M2415", f"AUTHOR {AUTHOR}"] + [f"METHOD {m}" for m in METHOD]

for mi,(name, rawp) in enumerate(MODELS, 1):
    d, frames, res1b = load_bio(f"{RP}/{name}.pdb")
    rfr, rph = raw_res1_phos(rawp)
    allheavy=[v[0] for v in d.values()]
    phos={}
    for bc in ('U','S'):
        phos[bc]=rebuild_phos4(rfr[bc], rph[bc], frames[bc], allheavy)
    out += [f"MODEL     {mi}", "PARENT N/A"]
    serial=0
    for ln in tmpl:
        if ln.startswith("TER"):
            out.append("TER"); continue
        ch=ln[21]; rn=int(ln[22:26]); nm=ln[12:16].strip(); serial+=1
        if ch in PHOS_CHAINS and rn==1 and nm in PHOS_ATOMS:
            bc=CASP2BIO[ch]; xyz=phos[bc][nm]; b=res1b[bc]
        else:
            bc=CASP2BIO[ch]
            key=(bc,rn,nm)
            if key not in d: raise SystemExit(f"model {name}: missing {ch}/{bc} {rn} {nm}")
            xyz,b=d[key]
        out.append(fmt(ln, serial, xyz, b))
    out.append("ENDMDL")
out.append("END")
open(OUT,"w").write("\n".join(out)+"\n")
print(f"wrote {OUT}: {len(MODELS)} models")
