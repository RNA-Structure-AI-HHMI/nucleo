#!/usr/bin/env python3
"""AHS selection: pool BASE+AHS complex+GTP predictions, DSSR-gate to the
correct non-quadruplex 2D (closing stem + UUCG hairpin, ZERO G-tetrads), then
pick 5 structurally-DIVERSE folds (USalign max-min on the RNA chain) preferring
low gPDE. R2365 = aptamer 10-10; the tertiary GTP pocket is unknowable, so we
maximize best-of-5 coverage of pocket conformations.
"""
import glob, json, os, re, subprocess, tempfile, itertools
import numpy as np

PROJ = "$NUCLEO_REPO/projects/CAMPAIGN"
DSSR = "x3dna-dssr"
# AHS pools ONLY (seeds 404/505/606): MSA-off + MSA-on/51-seq. BASE pool
# (seeds 101/202/303) is EXCLUDED so AHS is a clean, distinct arm.
# A "model" = (ckpt, msa_state); cap top-5 at max 1 per model (MSA-on/off = 2 models).
ROOTS = {
    f"{PROJ}/fleet_outputs_ahs/R2365": "off",
    f"{PROJ}/fleet_outputs_ahs_msaon/R2365": "on",
}
STEM = {(i, 61 - i) for i in range(1, 8)}
HAIRPIN = {(25, 36), (26, 35), (27, 34), (28, 33)}
TOPK = 30          # USalign only among the best-gPDE gated preds
NSEL = 5


def gpde_of(pdb):
    d = os.path.dirname(pdb); b = os.path.basename(pdb)
    samp = b.split("_sample_")[-1].split(".")[0]
    seedtag = b.split("_sample_")[0]
    j = os.path.join(d, f"{seedtag}_summary_confidence_sample_{samp}.json")
    if os.path.exists(j):
        c = json.load(open(j))
        return c.get("gpde"), c.get("plddt"), c.get("has_clash")
    return None, None, None


def dssr(pdb):
    with tempfile.TemporaryDirectory() as td:
        o = os.path.join(td, "o.txt")
        subprocess.run([DSSR, f"-i={pdb}", f"-o={o}"], cwd=td, capture_output=True, timeout=120)
        txt = open(o).read() if os.path.exists(o) else ""
    n_tet = len(re.findall(r"nts=4\s+\w+\s+[\w.,]+", txt[re.search(r"List of \d+ G-tetrads", txt).end():])) if re.search(r"List of \d+ G-tetrads", txt) else 0
    pairs = set()
    m = re.search(r"List of \d+ base pair", txt)
    if m:
        for line in txt[m.end():].splitlines():
            idx = re.findall(r"[A-Za-z]\.[ACGU](\d+)", line)
            if len(idx) >= 2:
                a, b = int(idx[0]), int(idx[1]); pairs.add((min(a, b), max(a, b)))
            elif line.startswith(("List", "*")) and pairs:
                break
    return len(pairs & STEM), len(pairs & HAIRPIN), n_tet


def usalign_tm(a, b):
    r = subprocess.run(["USalign", "-mol", "RNA", a, b, "-outfmt", "2"],
                       capture_output=True, text=True, timeout=300)
    rows = [l for l in r.stdout.splitlines() if l and not l.startswith("#")]
    f = rows[-1].split("\t")
    return 0.5 * (float(f[2]) + float(f[3]))


# 1. gather + gpde + model-id (ckpt x msa_state)
preds = []
for root, msa in ROOTS.items():
    for pdb in glob.glob(f"{root}/A*/R2365/seed_*/predictions/*_sample_*.pdb"):
        g, p, clash = gpde_of(pdb)
        if g is None:
            continue
        ckpt = re.search(r"/(A[0-9][A-Za-z0-9_]*)/R2365/seed_", pdb).group(1)
        tag = "BASE" if "fleet_outputs_base" in pdb else ("AHSon" if msa == "on" else "AHS")
        preds.append({"pdb": pdb, "gpde": g, "plddt": p, "clash": clash,
                      "ckpt": ckpt, "msa": msa, "model": f"{ckpt}|msa={msa}", "tag": tag})
print(f"pooled {len(preds)} predictions "
      f"(MSA-off {sum(1 for x in preds if x['msa']=='off')}, MSA-on {sum(1 for x in preds if x['msa']=='on')})")

# 2. DSSR gate
gated = []
for x in preds:
    s, h, t = dssr(x["pdb"])
    x.update(stem=s, hairpin=h, tetrads=t)
    if s >= 5 and h >= 3 and t == 0:
        gated.append(x)
print(f"gated (stem>=5, hairpin>=3, 0 tetrads): {len(gated)} / {len(preds)}  "
      f"(quadruplex among pool: {sum(1 for x in preds if x['tetrads']>0)})")
from collections import defaultdict
# 3. candidate set = top-3-by-gpde from EACH model, so every (ckpt x msa) model
#    is represented (then diversity + max-1-per-model cap picks the final 5).
by_model = defaultdict(list)
for x in sorted(gated, key=lambda x: x["gpde"]):
    by_model[x["model"]].append(x)
cand = []
for m, lst in sorted(by_model.items()):
    cand.extend(lst[:3])
print(f"candidate set: {len(cand)} (top-3 gpde from each of {len(by_model)} models)")
n = len(cand)
tm = np.eye(n)
for i, j in itertools.combinations(range(n), 2):
    try:
        v = usalign_tm(cand[i]["pdb"], cand[j]["pdb"])
    except Exception:
        v = 0.0
    tm[i, j] = tm[j, i] = v

# 4. greedy max-min diversity, seeded by best gpde, MAX 1 PER MODEL (ckpt x msa).
order = sorted(range(n), key=lambda j: cand[j]["gpde"])
sel = [order[0]]
used = {cand[order[0]]["model"]}
while len(sel) < NSEL:
    best, bj = -1e9, None
    for j in range(n):
        if j in sel or cand[j]["model"] in used:
            continue
        d = min(1 - tm[j, k] for k in sel)        # diversity from selected
        score = d - 0.05 * cand[j]["gpde"]        # tie-break to lower gpde
        if score > best:
            best, bj = score, j
    if bj is None:
        break
    sel.append(bj); used.add(cand[bj]["model"])

print(f"\n=== SELECTED {len(sel)} diverse non-quadruplex folds (max 1 per ckpt x MSA-state) ===")
print(f"{'rank':>4} {'model':>26} {'gpde':>6} {'plddt':>6} {'stem':>4} {'hp':>3} {'tet':>3}  pdb")
out = []
for rank, idx in enumerate(sel, 1):
    x = cand[idx]
    print(f"{rank:>4} {x['model']:>26} {x['gpde']:.3f} {x['plddt']:.1f} {x['stem']:>4} {x['hairpin']:>3} {x['tetrads']:>3}  {os.path.relpath(x['pdb'],PROJ)}")
    out.append({"rank": rank, **{k: x[k] for k in ("pdb", "gpde", "plddt", "tag", "model", "ckpt", "msa", "stem", "hairpin", "tetrads")}})
print("\npairwise TM among selected:",
      [round(tm[sel[i], sel[j]], 2) for i, j in itertools.combinations(range(len(sel)), 2)])
json.dump(out, open(f"{PROJ}/clash/ahs_selected.json", "w"), indent=2)
print(f"wrote {PROJ}/clash/ahs_selected.json")
