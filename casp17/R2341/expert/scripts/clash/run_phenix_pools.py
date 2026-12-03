"""Phenix clashscore over the two candidate prediction pools for R2341:
  - Nvidia bundle (top-75 physically present)
  - prior campaign fleet pools (fleet0424 msa_both + 4fresh)
Requires phenix.clashscore on PATH (source the phenix_env.sh first).
Writes clash/phenix_pools.tsv + prints a per-source summary."""
from __future__ import annotations
import json, subprocess, tempfile, glob, os, statistics as st
from pathlib import Path

EXP = Path("$NUCLEO_REPO/projects/CAMPAIGN")
PRIOR = Path("$NUCLEO_REPO/projects/CAMPAIGN")
OUT = EXP / "clash" / "phenix_pools.tsv"

SOURCES = {
    "nvidia_top75": sorted(glob.glob(str(EXP / "predictions/Nucleo_Nvidia_bundle/top75_structures_by_plddt/*.cif"))),
    "prior_fleet0424": sorted(glob.glob(str(PRIOR / "fleet_outputs_0424_msa_both/R2341/**/*sample*.cif"), recursive=True)),
    "prior_4fresh": sorted(glob.glob(str(PRIOR / "output_4fresh_tpl/**/*sample*.cif"), recursive=True)),
}

def run_phenix(pdb, timeout=240):
    tmp = tempfile.mkdtemp(prefix="phx_")
    cmd = ["phenix.clashscore", f"model={pdb}", "json=True", "verbose=False",
           "keep_hydrogens=False", "do_flips=False"]
    try:
        res = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return float("nan"), -1, "timeout"
    if res.returncode != 0:
        return float("nan"), -1, f"rc={res.returncode}"
    s = res.stdout; a = s.find("{")
    if a == -1: return float("nan"), -1, "no_json"
    depth = 0; end = -1; ins = False; esc = False
    for i in range(a, len(s)):
        c = s[i]
        if esc: esc = False; continue
        if c == "\\": esc = True; continue
        if c == '"': ins = not ins; continue
        if ins: continue
        if c == "{": depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0: end = i + 1; break
    if end == -1: return float("nan"), -1, "json_unbalanced"
    obj = json.loads(s[a:end]); sr = obj.get("summary_results", {})
    inner = next(iter(sr.values()), {}) if sr else {}
    return inner.get("clashscore", float("nan")), inner.get("num_clashes", -1), "ok"

rows = []
for src, files in SOURCES.items():
    print(f"\n### {src}: {len(files)} structures", flush=True)
    for i, f in enumerate(files):
        cs, nc, status = run_phenix(os.path.realpath(f))
        key = os.path.relpath(os.path.realpath(f), "$NUCLEO_REPO")
        rows.append((src, key, cs, nc, status))
        if i % 20 == 0:
            print(f"  [{i+1}/{len(files)}] {os.path.basename(f)[:50]} cs={cs} nc={nc} {status}", flush=True)

OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w") as fh:
    fh.write("source\tfile\tclashscore\tnum_clashes\tstatus\n")
    for src, key, cs, nc, status in rows:
        fh.write(f"{src}\t{key}\t{cs}\t{nc}\t{status}\n")

print("\n========== SUMMARY ==========")
print(f"{'source':<18}{'n':>5}{'median':>9}{'p90':>8}{'max':>8}{'>30':>6}{'>50':>6}{'>100':>6}")
for src in SOURCES:
    vals = [cs for (s, n, cs, nc, stt) in rows if s == src and stt == "ok" and cs == cs]
    if not vals:
        print(f"{src:<18}{0:>5}  (no ok results)"); continue
    vals_sorted = sorted(vals)
    p90 = vals_sorted[int(0.9 * (len(vals_sorted) - 1))]
    print(f"{src:<18}{len(vals):>5}{st.median(vals):>9.1f}{p90:>8.1f}{max(vals):>8.1f}"
          f"{sum(v>30 for v in vals):>6}{sum(v>50 for v in vals):>6}{sum(v>100 for v in vals):>6}")
print(f"\n[OK] wrote {OUT}")
