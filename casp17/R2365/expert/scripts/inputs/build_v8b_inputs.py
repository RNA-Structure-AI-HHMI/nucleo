#!/usr/bin/env python3
"""v8 (final recipe) inputs: per-C atom-template (anchors the WC pair, v5-style) + engulfment
contacts pulling loop nucleotides toward the GTP. Diverse: 1 data-driven config (residues that
formed real two-sided platforms) + many stochastic configs (random loop subsets) per cytosine.
Run on the base ITT_contact ckpt; screen the pool for two-sided DSSR sandwiches."""
import json, os, random
PROJ="$NUCLEO_REPO/projects/CAMPAIGN"
CORE=["N9","C4","C5"]; SCAF=[(i,61-i) for i in range(1,8)]+[(25,36),(26,35),(27,34),(28,33)]
LOOP=list(range(8,25))+list(range(37,54))
ORIENT={42:'GC',46:'GC',43:'CG',19:'GC',17:'CG',13:'GC',14:'GC'}
N_STOCH=15
def contacts(targets):
    p=[{"chain_i":"A","res_i":i,"chain_j":"A","res_j":j} for i,j in SCAF]
    for x in targets:
        for a in CORE: p.append({"chain_i":"B","res_i":1,"atom_i":a,"chain_j":"A","res_j":int(x),"weight":1.0})
    return p
def write(c,tag,targets):
    d=json.load(open(f"{PROJ}/fleet_inputs/atomtpl_br_C{c}_{ORIENT[c]}.json"))
    d[0]["conditioning"]["contact_pairs"]=contacts(targets); d[0]["name"]=f"R2365_v8_C{c}_{tag}"
    os.makedirs(f"{PROJ}/fleet_inputs/v8b",exist_ok=True)
    json.dump(d,open(f"{PROJ}/fleet_inputs/v8b/C{c}_{tag}.json","w"),indent=1)
dd={int(k):v for k,v in json.load(open(f"{PROJ}/analysis/v8_datadriven_targets.json")).items()}
rng=random.Random(8888); n=0
for c in [13,14,17,19,42,43,46]:
    if c in dd: write(c,"dd",[x for x in dd[c] if x!=c]); n+=1
    for k in range(N_STOCH):
        write(c,f"r{k:02d}",sorted(rng.sample([x for x in LOOP if x!=c],rng.randint(6,14)))); n+=1
print(f"wrote {n} v8b inputs -> fleet_inputs/v8b")
