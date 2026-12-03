#!/usr/bin/env python3
"""M1439 v2 selection (blind, no GT). Protein token-3D-pinned in ALL preds of BOTH arms.

Shared FREE pool (protein-pin, RNA rMSA-driven) feeds both arms. Arm-specific TPL pools add an RNA
template (baseline=JohnTBM fixed, expert=curated group-I).
  BASELINE: base-policy top-5 pLDDT over (free + base-tpl).
  EXPERT  : 3 free-RNA confidence + 2 group-I-obedience picks.
MANIFEST reports protein TM + RMSD + CA-lDDT (vs 1P8K Z, query frame) and within-bundle RNA TM-diversity.
"""
import json, glob, os, shutil, sys, subprocess, tempfile, re
REPO = "$NUCLEO_REPO"
sys.path.insert(0, f"{REPO}/projects/CAMPAIGN/skill/lib"); import selection as S
sys.path.insert(0, f"{REPO}/projects/CAMPAIGN/scripts")
from score_protein_full import tm_rmsd, ca_lddt, extract_chain
P = f"{REPO}/projects/CAMPAIGN"
USALIGN = "$MAMBA_ROOT_PREFIX/envs/nucleo/bin/USalign"

def cell(p): return p.split("/pool/")[1].split("/")[0]
def plddt(p):
    j = p.replace("_sample_", "_summary_confidence_sample_").replace(".pdb", ".json")
    try: return float(json.load(open(j)).get("plddt", -1) or -1)
    except: return -1.0
def rows(pool, tag):
    return [{"pdb_path": p, "member": f"{tag}:{cell(p)}", "plddt": plddt(p)}
            for p in glob.glob(f"{pool}/**/predictions/*sample_*.pdb", recursive=True)
            if not cell(p).startswith("_") and cell(p) != "M1439"]
def rna_tm(a, b):
    ca, cb = extract_chain(a, "A"), extract_chain(b, "A")
    r = subprocess.run([USALIGN, ca, cb, "-atom", " C1'", "-mol", "RNA"], capture_output=True, text=True, timeout=180)
    os.remove(ca); os.remove(cb)
    v = re.findall(r"TM-score=\s*([0-9.]+)", r.stdout); return min(float(x) for x in v[:2]) if len(v) >= 2 else None

def diverse_pick(cands, n, already=None, thresh=0.85):
    """Greedy: highest pLDDT first, skip a candidate whose RNA-chain C1' TM >= thresh to any
    already-accepted pick (diversity on the RNA fold, the dominant variable since protein is pinned)."""
    picked = list(already or [])
    out = []
    for c in sorted(cands, key=lambda r: r["plddt"], reverse=True):
        if any((rna_tm(c["pdb_path"], p["pdb_path"]) or 0) >= thresh for p in picked + out):
            continue
        out.append(c)
        if len(out) >= n: break
    return out

def write_bundle(arm, picks, obed=None):
    bd = f"{P}/bundles/{arm}/bundle"; os.makedirs(bd, exist_ok=True)
    with open(f"{bd}/MANIFEST.tsv", "w") as f:
        f.write("rank\tcell\tplddt\tprot_TM\tprot_RMSD\tprot_lDDT\tgroupI_obed\tsrc\n")
        for i, pk in enumerate(picks, 1):
            shutil.copyfile(pk["pdb_path"], f"{bd}/rank_{i:02d}.pdb")
            cp = extract_chain(pk["pdb_path"], "B"); tm, rmsd = tm_rmsd(cp); os.remove(cp)
            ld = ca_lddt(pk["pdb_path"], "B"); ob = obed.get(pk["pdb_path"], "") if obed else ""
            f.write(f"{i}\t{pk['member']}\t{plddt(pk['pdb_path']):.2f}\t{tm:.3f}\t{rmsd:.2f}\t{ld:.3f}\t{'' if ob=='' else round(ob,3)}\t{pk['pdb_path']}\n")
            print(f"  rank_{i:02d}: {pk['member']:28} plddt {plddt(pk['pdb_path']):.1f} | prot TM {tm:.3f} RMSD {rmsd:.2f} lDDT {ld:.3f}" + (f" | groupI {ob:.3f}" if ob != '' else ""))
    ps = [f"{bd}/rank_{i:02d}.pdb" for i in range(1, len(picks) + 1)]
    tms = [t for i in range(len(ps)) for j in range(i + 1, len(ps)) if (t := rna_tm(ps[i], ps[j]))]
    if tms: print(f"  RNA within-bundle TM: min {min(tms):.2f} max {max(tms):.2f} mean {sum(tms)/len(tms):.2f} (lower=more diverse)")

free = rows(f"{P}/fleet_outputs/expert2/free/pool", "free")

print("=== EXPERT v2 (3 free-RNA conf + 2 group-I obedience; protein-pinned; RNA-diverse) ===")
etpl = rows(f"{P}/fleet_outputs/expert2/tpl/pool", "tpl")
free3 = diverse_pick(free, 3)
tpl2  = diverse_pick(etpl, 2, already=free3)
s1 = S.slot1_template_pdb(f"{P}/fleet_inputs/M1439_expert/A.templates.csv"); obed = {}
if s1:
    for pk in tpl2:
        ca = extract_chain(pk["pdb_path"], "A"); obed[pk["pdb_path"]] = S.obedience_tm(ca, s1); os.remove(ca)
    os.remove(s1)
write_bundle("expert_v2", free3 + tpl2, obed)

print("\n=== BASELINE v2 (top-5 pLDDT; JohnTBM RNA + protein pin; RNA-diverse) ===")
btpl = rows(f"{P}/fleet_outputs/base2/tpl/pool", "tpl")
base = diverse_pick(free + btpl, 5)
if len(base) < 5:  # relax the gate if diversity starved the bundle
    base = base + [r for r in S.base_policy_top5(free + btpl, rank_by="plddt", max_per_ckpt=3, top_n=5)
                   if r["pdb_path"] not in {b["pdb_path"] for b in base}][:5 - len(base)]
write_bundle("base_v2", base)
