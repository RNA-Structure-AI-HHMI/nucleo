"""Merge per-structure Phenix clashscore + DSSR fold + confidence metrics into one
row-per-structure master table for R2341 candidate selection.
  - clash:      clash/phenix_pools.tsv
  - fold:       sequence_analysis/dssr_pools.tsv  (dot-bracket -> n_bp, n_pk)
  - confidence: Nvidia all_confidence_summary.tsv (join) + prior per-sample JSONs
Output: master_table.tsv (keyed on the unique relpath used by both runs)."""
import json, os, re, glob, csv
from pathlib import Path

RNAROOT = Path("$NUCLEO_REPO")
EXP = RNAROOT / "projects/CAMPAIGN"
OUT = EXP / "master_table.tsv"

# ---- clash + dssr keyed by relpath ------------------------------------------
clash = {}
for r in csv.DictReader(open(EXP / "clash/phenix_pools.tsv"), delimiter="\t"):
    clash[r["file"]] = (r["clashscore"], r["num_clashes"], r["status"])
dssr = {}
for r in csv.DictReader(open(EXP / "sequence_analysis/dssr_pools.tsv"), delimiter="\t"):
    db = r["dotbracket"]
    n_bp = (len(db) - db.count(".")) // 2 if db else -1
    n_pk = db.count("[") if db else -1
    dssr[r["file"]] = (r["n_nt"], n_bp, n_pk, db)

# ---- Nvidia confidence summary: index by (ckpt,isc,tpl,seed,sample) ----------
nv = {}
for r in csv.DictReader(open(EXP / "predictions/Nucleo_Nvidia_bundle/all_confidence_summary.tsv"), delimiter="\t"):
    k = (r["checkpoint_step"], r["infer_isc"], r["template"], r["seed"], r["sample"])
    nv[k] = r

def conf_for(src, relpath):
    """Return dict with plddt/gpde/ptm/iptm/ranking_score/has_clash/disorder + identity."""
    full = RNAROOT / relpath
    name = full.name
    if src == "nvidia_top75":
        m = re.search(r"plddt([\d.]+)__tpl([0-9A-Za-z]+)__ckpt(\d+)__isc(\d)__seed(\d+)__sample(\d+)", name)
        plddt, tpl, ckpt, isc, seed, samp = m.groups()
        row = nv.get((ckpt, isc, tpl, seed, samp), {})
        return dict(variant=f"nv_ckpt{ckpt}", template=tpl, seed=seed, sample=samp,
                    plddt=row.get("plddt", plddt), gpde="", ptm=row.get("ptm", ""),
                    iptm=row.get("iptm", ""), ranking_score=row.get("ranking_score", ""),
                    has_clash="", disorder="")
    # prior pools: sibling JSON in same dir
    m = re.search(r"seed_(\d+)_sample_(\d+)", name)
    seed, samp = (m.group(1), m.group(2)) if m else ("", "")
    variant = ""
    parts = relpath.split("/")
    for i, p in enumerate(parts):
        if p == "R2341" and i + 1 < len(parts) and parts[i + 1].startswith("seed_"):
            variant = parts[i - 1]; break
    tpl = "8UO6" if src == "prior_fleet0424" else "4fresh(9C2K/9E7G/9E7D/9E7E)"
    j = full.parent / f"R2341_seed_{seed}_summary_confidence_sample_{samp}.json"
    d = json.load(open(j)) if j.exists() else {}
    return dict(variant=variant, template=tpl, seed=seed, sample=samp,
                plddt=d.get("plddt", ""), gpde=d.get("gpde", ""), ptm=d.get("ptm", ""),
                iptm=d.get("iptm", ""), ranking_score=d.get("ranking_score", ""),
                has_clash=d.get("has_clash", ""), disorder=d.get("disorder", ""))

# ---- assemble ----------------------------------------------------------------
COLS = ["source", "variant", "template", "seed", "sample", "plddt", "gpde", "ptm", "iptm",
        "ranking_score", "has_clash", "disorder", "clashscore", "num_clashes",
        "n_nt", "n_bp", "n_pk", "file", "dotbracket"]
rows = []
for r in csv.DictReader(open(EXP / "clash/phenix_pools.tsv"), delimiter="\t"):
    f = r["file"]; src = r["source"]
    c = conf_for(src, f)
    cs, nc, _ = clash.get(f, ("", "", ""))
    n_nt, n_bp, n_pk, db = dssr.get(f, ("", "", "", ""))
    fp = lambda x: (f"{float(x):.3f}" if x not in ("", None) else "")
    rows.append({"source": src, "variant": c["variant"], "template": c["template"],
                 "seed": c["seed"], "sample": c["sample"],
                 "plddt": fp(c["plddt"]), "gpde": fp(c["gpde"]), "ptm": fp(c["ptm"]),
                 "iptm": fp(c["iptm"]), "ranking_score": fp(c["ranking_score"]),
                 "has_clash": c["has_clash"], "disorder": fp(c["disorder"]) if c["disorder"] != "" else "",
                 "clashscore": cs, "num_clashes": nc,
                 "n_nt": n_nt, "n_bp": n_bp, "n_pk": n_pk, "file": f, "dotbracket": db})

with OUT.open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=COLS, delimiter="\t"); w.writeheader()
    for r in rows: w.writerow(r)

# ---- sanity summary ----------------------------------------------------------
print(f"wrote {OUT}  ({len(rows)} structures)")
miss_conf = sum(1 for r in rows if r["plddt"] == "")
miss_clash = sum(1 for r in rows if r["clashscore"] in ("", "nan"))
miss_db = sum(1 for r in rows if not r["dotbracket"])
print(f"missing plddt={miss_conf}  missing clash={miss_clash}  missing dotbracket={miss_db}")
import statistics as st
for src in sorted(set(r["source"] for r in rows)):
    sub = [r for r in rows if r["source"] == src and r["plddt"]]
    pl = [float(r["plddt"]) for r in sub]
    gp = [float(r["gpde"]) for r in sub if r["gpde"]]
    print(f"{src:<18} n={len(sub):<4} plddt median={st.median(pl):.1f} range[{min(pl):.1f},{max(pl):.1f}]"
          + (f"  gpde median={st.median(gp):.3f}" if gp else "  gpde=n/a"))
