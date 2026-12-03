"""Simulate the EXACT CASP16 two-state workflow to verify the proposed re-arrangement.

S(m,V) proxy = RNA-fold TM-score (chain-0 of a submitted model vs a reference RNA);
captures global fold + arm arrangement in one number. Belief over unknown (V1,V2) =
all distinct pairs drawn from the 106-model pool (the conformational space our model
sampled). For each partition, run the workflow per ref-pair and average S*.

Workflow (verbatim): 4 maxes {maxA vs Vi, maxA vs Vj, maxB vs Vi, maxB vs Vj};
the SET holding the single largest is assigned to that ref, other set to the other ref;
S* = best-in-(V1 set) vs V1 + best-in-(V2 set) vs V2.
"""
import os, subprocess, itertools, csv, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor

ROOT="$NUCLEO_REPO"; P=f"{ROOT}/projects/CAMPAIGN"
SCR="/tmp/scratch"
USALIGN="$MAMBA_ROOT_PREFIX/envs/nucleo/bin/USalign"
POOL=[f"{SCR}/foldchains/m{i:03d}.pdb" for i in range(106)]
assert all(os.path.exists(p) for p in POOL), "pool RNA chains missing"

# 1. extract chain-0 RNA of the 10 submitted models -> subR/*.pdb
os.makedirs(f"{SCR}/subR", exist_ok=True)
LAB=[f"v1-m{k}" for k in range(1,6)]+[f"v2-m{k}" for k in range(1,6)]
subpaths=[]
for bi,bundle in enumerate(("v1","v2")):
    src=f"{P}/submissions/{bundle}/M2377{bundle}_DASLAB_AI_HHMI.pdb"
    models=[]; cur=None
    for ln in open(src):
        if ln.startswith("MODEL"): cur=[]
        elif ln.startswith("ENDMDL"): models.append(cur); cur=None
        elif cur is not None and ln.startswith("ATOM") and ln[21]=="0": cur.append(ln)
    for k,mm in enumerate(models,1):
        op=f"{SCR}/subR/{bundle}_m{k}.pdb"
        with open(op,"w") as f:
            # rename chain 0 -> A so parsers are happy; keep coords/res exactly
            for ln in mm: f.write(ln[:21]+"A"+ln[22:])
            f.write("END\n")
        subpaths.append(op)
assert len(subpaths)==10

# 2. TM matrix 10 submitted x 106 pool
def tm(args):
    a,b=args
    r=subprocess.run([USALIGN,a,b,"-mol","RNA"],capture_output=True,text=True)
    ts=[float(l.split("=")[1].split("(")[0]) for l in r.stdout.splitlines()
        if l.startswith("TM-score=") and "normalized" in l]
    return sum(ts)/len(ts) if ts else float("nan")
jobs=[(subpaths[m],POOL[r]) for m in range(10) for r in range(106)]
T=np.zeros((10,106))
with ProcessPoolExecutor(max_workers=20) as ex:
    for k,v in enumerate(ex.map(tm,jobs,chunksize=16)):
        T[k//106,k%106]=v
print("TM matrix done; submitted-vs-pool TM range", round(np.nanmin(T),2),"-",round(np.nanmax(T),2))

# pool metadata for scenario slices
prows=list(csv.DictReader(open(f"{P}/results/pool_tm8btz.tsv"),delimiter="\t"))
cl=np.array([r["cluster"] for r in prows]); tm8=np.array([float(r["tm8btz"]) for r in prows])
nat=np.where(cl=="native")[0]; dev=np.where(cl=="deviated")[0]

# 3. partitions (indices into LAB: 0..4=v1m1..m5, 5..9=v2m1..m5)
CUR_A=[0,1,2,3,4]; CUR_B=[5,6,7,8,9]
PROP_A=[0,3,4,5,9]; PROP_B=[0,1,2,6,7]          # v1m1 in both; v2m4(idx8) dropped
SWAP_A=[0,3,4,5,9]; SWAP_B=[1,2,6,7,8]          # all 10, no dup/drop (split natives)

# interface-aware score: down-weight poorly-engaged (E_biv) / clashy models, since the
# complex Sigma4 interface block (~41%) rewards a well-formed engaged interface, which the
# fold-only TM proxy ignores. q(m) in [~0.4,1]; S_iface(m,V) = TM(m,V) * (0.6 + 0.4*q(m)).
EBIV=np.array([9.0,8.2,8.4,6.8,6.8,10.3,7.7,8.9,3.3,6.7])
CLASH=np.array([0.82,1.10,2.19,0.89,0.48,1.30,0.41,1.30,1.44,3.84])
q=np.clip(EBIV/8.0,0.35,1.0)*np.clip(1-CLASH/15.0,0.7,1.0)
Tif=T*(0.6+0.4*q)[:,None]
print("interface quality q per model:", {LAB[i]:round(float(q[i]),2) for i in range(10)})

TT=T  # active matrix (swapped below)
def Sstar_all(A,B):
    """vectorized S* over all unordered pool ref-pairs; returns per-pair S* array + pair idx."""
    maxA=TT[A,:].max(0); maxB=TT[B,:].max(0)          # 106-vectors
    iu=np.triu_indices(106,1); i,j=iu
    ai,aj,bi,bj=maxA[i],maxA[j],maxB[i],maxB[j]
    X=ai+bj; Y=aj+bi
    pickX=np.maximum(ai,bj)>=np.maximum(aj,bi)
    S=np.where(pickX,X,Y)
    return S,i,j

def mean_scen(A,B):
    S,i,j=Sstar_all(A,B)
    def slc(mask): return S[mask].mean()
    ni=np.isin(i,nat); nj=np.isin(j,nat); di=np.isin(i,dev); dj=np.isin(j,dev)
    return {"all":S.mean(),
            "both_native":slc(ni&nj),
            "both_deviated":slc(di&dj),
            "diverse":slc((ni&dj)|(di&nj))}, S

# REC = clean no-dup all-10 split: each bundle confident natives + span deviated/compact
REC_A=[0,4,2,5,9]   # v1m1(nat-ext,floor) v1m5(nat-compact) v1m3(nat-semi) v2m1(dev-compact,E10.3) v2m5(dev-ext)
REC_B=[3,1,6,7,8]   # v1m4(nat-ext,conf) v1m2(nat-ext) v2m2(dev-compact) v2m3(dev-compact) v2m4(dev-ext)

def decisiveness(A,B):
    maxA=TT[A,:].max(0); maxB=TT[B,:].max(0)
    argA=np.array(A)[TT[A,:].argmax(0)]; argB=np.array(B)[TT[B,:].argmax(0)]
    iu=np.triu_indices(106,1); i,j=iu
    ai,aj,bi,bj=maxA[i],maxA[j],maxB[i],maxB[j]
    pickX=np.maximum(ai,bj)>=np.maximum(aj,bi)
    winners=np.zeros(10)
    for m in range(10):
        winners[m]=np.sum(pickX & ((argA[i]==m)|(argB[j]==m)))+np.sum(~pickX & ((argA[j]==m)|(argB[i]==m)))
    tot=winners.sum(); return {LAB[m]:100*winners[m]/tot for m in range(10)}

allidx=list(range(10)); parts=[]
for A in itertools.combinations(allidx,5):
    B=tuple(i for i in allidx if i not in A)
    if A[0]!=0: continue
    parts.append((list(A),list(B)))

for PROXY,MAT in [("FOLD-ONLY TM",T),("INTERFACE-AWARE",Tif)]:
    TT=MAT
    print(f"\n########## PROXY = {PROXY} ##########")
    res={}
    for name,(A,B) in [("CURRENT",(CUR_A,CUR_B)),("PROPOSED(dup+drop v2m4)",(PROP_A,PROP_B)),
                       ("ALT-swap(all10)",(SWAP_A,SWAP_B)),("REC(clean no-dup)",(REC_A,REC_B))]:
        m,S=mean_scen(A,B); res[name]=(m,S)
        print(f"  {name:24} all {m['all']:.3f} | both-nat {m['both_native']:.3f} | both-dev {m['both_deviated']:.3f} | diverse {m['diverse']:.3f}")
    Sp=res["PROPOSED(dup+drop v2m4)"][1]; Sc=res["CURRENT"][1]
    print(f"  PROPOSED vs CURRENT: wins {100*np.mean(Sp>Sc):.0f}% / ties {100*np.mean(np.abs(Sp-Sc)<1e-9):.0f}% / loses {100*np.mean(Sp<Sc):.0f}% ; delta {(Sp-Sc).mean():+.4f}")
    d=decisiveness(REC_A,REC_B)
    print(f"  decisiveness (REC): "+"  ".join(f"{k} {d[k]:.0f}%" for k in sorted(d,key=lambda k:-d[k])[:5]))
    print(f"     -> weak v2-m4 {d.get('v2-m4',0):.1f}%  clashy v2-m5 {d.get('v2-m5',0):.1f}%")
    means=np.array([Sstar_all(A,B)[0].mean() for A,B in parts]); order=np.argsort(-means)
    cur_mean=res["CURRENT"][0]["all"]
    print(f"  brute-force 126 no-dup: BEST {means[order[0]]:.3f} | CURRENT {cur_mean:.3f} (rank {1+int(np.sum(means>cur_mean))}/126) | PROPOSED {res['PROPOSED(dup+drop v2m4)'][0]['all']:.3f}")
    for rk in range(2):
        A,B=parts[order[rk]]; print(f"     #{rk+1} S*={means[order[rk]]:.3f}  A={[LAB[i] for i in A]}  B={[LAB[i] for i in B]}")
print("\nDONE")
