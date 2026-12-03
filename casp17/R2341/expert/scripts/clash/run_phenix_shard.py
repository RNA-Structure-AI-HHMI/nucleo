"""One shard of the Phenix clashscore fan-out. Builds the full deterministic
file list across both pools, processes indices where idx % NSHARDS == SHARD,
writes clash/shards/phenix.<SHARD>of<NSHARDS>.tsv. Merge with merge_phenix.py.
Requires phenix.clashscore on PATH. Env: SHARD, NSHARDS."""
from __future__ import annotations
import json, subprocess, tempfile, glob, os
from pathlib import Path

EXP = Path("$NUCLEO_REPO/projects/CAMPAIGN")
PRIOR = Path("$NUCLEO_REPO/projects/CAMPAIGN")
RNAROOT = "$NUCLEO_REPO"
SHARD = int(os.environ.get("SHARD", "0"))
NSHARDS = int(os.environ.get("NSHARDS", "1"))

SOURCES = {
    "nvidia_top75": sorted(glob.glob(str(EXP / "predictions/Nucleo_Nvidia_bundle/top75_structures_by_plddt/*.cif"))),
    "prior_fleet0424": sorted(glob.glob(str(PRIOR / "fleet_outputs_0424_msa_both/R2341/**/*sample*.cif"), recursive=True)),
    "prior_4fresh": sorted(glob.glob(str(PRIOR / "output_4fresh_tpl/**/*sample*.cif"), recursive=True)),
}
# flatten to a single deterministic list of (source, path)
ALL = [(src, f) for src in SOURCES for f in SOURCES[src]]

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

mine = [(i, src, f) for i, (src, f) in enumerate(ALL) if i % NSHARDS == SHARD]
out = EXP / "clash" / "shards" / f"phenix.{SHARD}of{NSHARDS}.tsv"
out.parent.mkdir(parents=True, exist_ok=True)
print(f"shard {SHARD}/{NSHARDS}: {len(mine)} of {len(ALL)} structures", flush=True)
with out.open("w") as fh:
    fh.write("source\tfile\tclashscore\tnum_clashes\tstatus\n")
    for n, (idx, src, f) in enumerate(mine):
        cs, nc, status = run_phenix(os.path.realpath(f))
        key = os.path.relpath(os.path.realpath(f), RNAROOT)
        fh.write(f"{src}\t{key}\t{cs}\t{nc}\t{status}\n"); fh.flush()
        if n % 5 == 0:
            print(f"  [{n+1}/{len(mine)}] cs={cs} nc={nc} {status}", flush=True)
print(f"[OK] shard {SHARD} -> {out}", flush=True)
