#!/usr/bin/env python3
"""AI_HHMI_SRV deterministic pre-selection over the specialist pool.
Phases: (1) validity gates (ligand-clash + conditioning-took), (2) pharmacophore gate calibrated to
8R63 (R1 O1->A3 N6 <4, R2 C12 wedge C10/C11 <4, R3 N2->C11 phosphate <5), (3) rank by gpde then
R3-tightness to the 3.5A reference, (4) binding-region (ligand-pose) cluster after pocket superposition
so twins collapse, (5) hedge >=1 isolated (4PJO) + rest engaged (6QX9). Emits a shortlist (picks + alternates)
for the adversarial-verify workflow. Global folds are templated (near-degenerate) so diversity = LIGAND pose."""
import gemmi, numpy as np, csv, glob, json, os
PROJ = "projects/CAMPAIGN"
ARR = {'6QX9':'engaged','6QX9_Zn':'engaged','4PJO':'isolated','4PJO_Zn':'isolated','off':'memorized','off_Zn':'memorized'}
POCKET = [('A',9),('A',10),('A',11),('A',12),('B',2),('B',3),('B',4),('B',5),('B',6)]  # pocket nts for superposition
R3_REF = 3.5  # reference salt-bridge distance (8R63)

def load(pdb):
    m = gemmi.read_structure(pdb)[0]; at = {}
    for c in m:
        for r in c:
            for a in r:
                if a.element.name != 'H':
                    at.setdefault((c.name, r.seqid.num), {})[a.name] = np.array([a.pos.x, a.pos.y, a.pos.z])
    return at
def dmin(L, tgt):
    return float(min(np.linalg.norm(L-t) for t in tgt)) if (L is not None and tgt) else 99.0
def pharm(at):
    lig = at.get(('M',1), {})
    def base(ch, ri, names):
        d = at.get((ch,ri), {}); return [d[n] for n in names if n in d]
    r1 = dmin(lig.get('O1'), base('B',3,['N6']))
    r2 = min(dmin(lig.get('C12'), base('A',10,['N3','C4','C5','C6','N4','O2'])),
             dmin(lig.get('C12'), base('A',11,['N3','C4','C5','C6','N4','O2'])))
    r3 = dmin(lig.get('N2'), base('A',11,['P','OP1','OP2']))
    return round(r1,2), round(r2,2), round(r3,2)

# ---- collect gated candidates ----
cands = []
for cell, arr in ARR.items():
    for row in csv.DictReader(open(f"{PROJ}/scores/{cell}.csv")):
        g = lambda k: float(row[k])
        if g('min_lig_dist') < 1.5 or g('pocket_rmsd') > 2.0: continue          # validity gates
        if arr != 'memorized' and g('scaffold_rmsd') > 3.0: continue
        p = glob.glob(f"{PROJ}/fleet_outputs_grid/{cell}/**/predictions/{row['sample']}", recursive=True)
        if not p: continue
        at = load(p[0]); r1, r2, r3 = pharm(at)
        if not (r1 < 4.0 and r2 < 4.0 and r3 < 5.0): continue                    # pharmacophore gate
        lig = at.get(('M',1), {})
        cands.append(dict(cell=cell, arr=arr, sample=row['sample'], pdb=p[0],
                          gpde=g('gpde'), plddt=g('plddt'), min_lig_dist=g('min_lig_dist'),
                          r1=r1, r2=r2, r3=r3, r3_off=abs(r3-R3_REF),
                          lig=np.array([lig[k] for k in sorted(lig)]),
                          pock={k: at[k]["C1'"] for k in POCKET if "C1'" in at.get(k,{})}))
print(f"gated + pharmacophore-passing candidates: {len(cands)}  "
      f"({sum(c['arr']=='engaged' for c in cands)} eng / {sum(c['arr']=='isolated' for c in cands)} iso / {sum(c['arr']=='memorized' for c in cands)} mem)")

# ---- rank: gpde primary, R3-tightness secondary ----
cands.sort(key=lambda c: (c['gpde'], c['r3_off']))

# ---- binding-region (ligand-pose) RMSD after pocket superposition onto the best candidate ----
ref = cands[0]; refkeys = sorted(ref['pock'])
def lig_in_ref_frame(c):
    keys = [k for k in refkeys if k in c['pock']]
    if len(keys) < 4: return c['lig']
    sup = gemmi.superpose_positions([gemmi.Position(*ref['pock'][k]) for k in keys],
                                    [gemmi.Position(*c['pock'][k]) for k in keys])
    T = sup.transform   # superpose_positions(target, moving).transform maps moving->target (ref frame)
    out = np.empty((len(c['lig']), 3))
    for j, x in enumerate(c['lig']):
        p = T.apply(gemmi.Position(*x)); out[j] = [p.x, p.y, p.z]
    return out
for c in cands: c['ligR'] = lig_in_ref_frame(c)
def ligrmsd(a, b):
    n = min(len(a['ligR']), len(b['ligR']))
    return float(np.sqrt(((a['ligR'][:n]-b['ligR'][:n])**2).sum(1).mean()))

# ---- greedy pick: distinct ligand poses (>=2A), hedge >=1 isolated ----
CLUST = 2.0
picks = []
for c in cands:
    if len(picks) >= 8: break
    if all(ligrmsd(c, p) >= CLUST for p in picks): picks.append(c)
# enforce >=1 isolated in the top-5
top5 = picks[:5]
if not any(p['arr']=='isolated' for p in top5):
    iso = next((c for c in picks[5:] + cands if c['arr']=='isolated' and all(ligrmsd(c,p)>=CLUST for p in top5[:4])), None)
    if iso: top5 = top5[:4] + [iso]

print("\nAHS_SRV shortlist (deterministic; adversarial-verify next):")
print(f"  {'rank':5}{'arr':10}{'cell':9}{'gpde':>7}{'pLDDT':>7}{'R1':>6}{'R2':>6}{'R3':>6}{'R3off':>7}")
for i, c in enumerate(top5, 1):
    print(f"  {i:<5}{c['arr']:10}{c['cell']:9}{c['gpde']:7.3f}{c['plddt']:7.0f}{c['r1']:6.1f}{c['r2']:6.1f}{c['r3']:6.1f}{c['r3_off']:7.2f}")
print("  alternates:", [(c['cell'], round(c['gpde'],3)) for c in picks[5:8]])
json.dump([{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in c.items() if k not in ('lig','pock','ligR')}
           for c in top5 + picks[5:8]], open(f"{PROJ}/ahs_shortlist.json","w"), indent=1)
print(f"\nwrote {PROJ}/ahs_shortlist.json ({len(top5)} picks + {len(picks[5:8])} alternates)")
