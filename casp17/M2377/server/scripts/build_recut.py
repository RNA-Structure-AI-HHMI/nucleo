"""Build the diverse-cover re-cut AI_HHMI bundles (NO-DUP version) from the EXACT uploaded
coordinates. Extract each MODEL block verbatim (no relaxation, no regeneration) and re-arrange:
  new v1 = [v1-m1, v1-m3, v2-m1, v2-m5, v1-m5]   (ordered by confidence; anchor v1-m1)
  new v2 = [v1-m4, v1-m2, v2-m2, v2-m3, v2-m4]   (ordered by confidence; anchor v1-m4)
All 10 distinct models used exactly once; nothing duplicated, nothing dropped.
The two most-confident natives (v1-m1 gpde 0.94 / v1-m4 gpde 0.92) are split across the
bundles so each carries a top-tier native anchor. Writes to recut_diversecover/ (separate
folder; uploaded files untouched).
"""
import os, hashlib
P = "$NUCLEO_REPO/projects/CAMPAIGN"
OUT = f"{P}/recut_diversecover"
SRC = {"v1": f"{P}/submissions/v1/M2377v1_DASLAB_AI_HHMI.pdb",
       "v2": f"{P}/submissions/v2/M2377v2_DASLAB_AI_HHMI.pdb"}
AUTHOR = "<registration code withheld>"  # redacted in this record copy
METHOD = [
 "RNAnix (AF3/Protenix-based) prediction for the VEGF165 dimer + bivalent pegaptanib-display RNA",
 "origami (A2R1, C2). Generation: ITT checkpoint, VEGF RBD pinned by a 2VPF atom-template and the",
 "HBD by a 1VGH token-template; the aptamer-HBD interface sampled under multiple register hypotheses.",
 "The RNA is present in two conformational states; the two bundles (v1, v2) each span the resolved",
 "conformational diversity of the RNA scaffold arm arrangement (native paranemic-crossover and",
 "deviated global folds) and of the aptamer-binding-domain engagement (extended and compact HBD",
 "spacing), each anchored by a high-confidence engaged model. Within each bundle the 5 models were",
 "ranked by an affinity-aware basic-patch interface score among threading-free, C2-symmetric",
 "predictions. OpenMM amber14-all minimization; 5'-terminal phosphate and per-residue pLDDT restored.",
]

def parse_blocks(pdb):
    blocks={}; cur=None; num=None
    for ln in open(pdb):
        s=ln.rstrip("\n")
        if s.startswith("MODEL"): num=int(s.split()[1]); cur=[]
        elif s.startswith("ENDMDL"): blocks[num]=cur; cur=None
        elif cur is not None: cur.append(s)
    return blocks

BL={k:parse_blocks(v) for k,v in SRC.items()}
for k,b in BL.items():
    assert sorted(b)==[1,2,3,4,5], f"{k} models {sorted(b)}"

# (source_bundle, model_num) in new-bundle order (MODEL 1..5), ordered most-confident first
NEW = {
 "v1": [("v1",1),("v1",3),("v2",1),("v2",5),("v1",5)],   # v1m1 v1m3 v2m1 v2m5 v1m5
 "v2": [("v1",4),("v1",2),("v2",2),("v2",3),("v2",4)],   # v1m4 v1m2 v2m2 v2m3 v2m4
}
# integrity: exactly the 10 original models, each used once, none duplicated
used=[p for picks in NEW.values() for p in picks]
assert len(used)==10 and len(set(used))==10, f"not a clean 10-distinct partition: {used}"
assert set(used)=={("v1",i) for i in range(1,6)}|{("v2",i) for i in range(1,6)}, "not exactly the original 10"

def write_bundle(tgt_suffix, picks):
    target=f"M2377{tgt_suffix}"
    lines=["PFRMAT TS", f"TARGET {target}", f"AUTHOR {AUTHOR}"]+[f"METHOD {m}" for m in METHOD]
    for k,(src,mnum) in enumerate(picks,1):
        lines.append(f"MODEL {k}"); lines += BL[src][mnum]; lines.append("ENDMDL")
    lines.append("END")
    d=f"{OUT}/submissions/{tgt_suffix}"; os.makedirs(d,exist_ok=True)
    op=f"{d}/{target}_DASLAB_AI_HHMI.pdb"; open(op,"w").write("\n".join(lines)+"\n")
    return op

report=[]
for suf,picks in NEW.items():
    op=write_bundle(suf,picks)
    for k,(src,mnum) in enumerate(picks,1):
        h=hashlib.md5("\n".join(BL[src][mnum]).encode()).hexdigest()[:8]
        report.append((suf,k,src,mnum,h))
    print(f"wrote {op}  ({len(picks)} models)")

print("\n== emitted-block provenance (md5 of verbatim block) ==")
for suf,k,src,mnum,h in report:
    print(f"  new {suf} MODEL {k}  <=  {src}-m{mnum}   block-md5 {h}")
allhash=[h for *_,h in report]
print(f"\n  all 10 emitted blocks distinct: {len(set(allhash))==10}")
print("DONE")
