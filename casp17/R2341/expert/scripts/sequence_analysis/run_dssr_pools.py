"""DSSR secondary structure over the two candidate prediction pools for R2341
(same file sets as the Phenix run). For each structure records the DSSR
dot-bracket + #bp + #hairpins + #stems, for downstream 5-SL/4-SL classification.
Writes sequence_analysis/dssr_pools.tsv."""
from __future__ import annotations
import subprocess, tempfile, glob, os, re
from pathlib import Path

DSSR = "x3dna-dssr"
EXP = Path("$NUCLEO_REPO/projects/CAMPAIGN")
PRIOR = Path("$NUCLEO_REPO/projects/CAMPAIGN")
OUT = EXP / "sequence_analysis" / "dssr_pools.tsv"

SOURCES = {
    "nvidia_top75": sorted(glob.glob(str(EXP / "predictions/Nucleo_Nvidia_bundle/top75_structures_by_plddt/*.cif"))),
    "prior_fleet0424": sorted(glob.glob(str(PRIOR / "fleet_outputs_0424_msa_both/R2341/**/*sample*.cif"), recursive=True)),
    "prior_4fresh": sorted(glob.glob(str(PRIOR / "output_4fresh_tpl/**/*sample*.cif"), recursive=True)),
}

def run_dssr(cif):
    tmp = tempfile.mkdtemp(prefix="dssr_")
    try:
        res = subprocess.run([DSSR, f"-i={cif}", "--output=out.txt"], cwd=tmp,
                             capture_output=True, text=True, timeout=120)
        dbn = os.path.join(tmp, "dssr-2ndstrs.dbn")
        seq = db = ""
        if os.path.exists(dbn):
            lines = [l.rstrip("\n") for l in open(dbn)]
            body = [l for l in lines if l and not l.startswith(">")]
            if len(body) >= 2:
                seq, db = body[0], body[1]
        out = res.stdout + open(os.path.join(tmp, "out.txt")).read() if os.path.exists(os.path.join(tmp, "out.txt")) else res.stdout
        def grab(pat):
            m = re.search(pat, out)
            return int(m.group(1)) if m else -1
        nbp = grab(r"total number of base pairs:\s*(\d+)")
        nhair = grab(r"total number of hairpin loops:\s*(\d+)")
        nstem = grab(r"total number of stems:\s*(\d+)")
        njunc = grab(r"total number of junctions:\s*(\d+)")
        status = "ok" if db else "no_dbn"
        return seq, db, nbp, nhair, nstem, njunc, status
    except subprocess.TimeoutExpired:
        return "", "", -1, -1, -1, -1, "timeout"
    except Exception as e:
        return "", "", -1, -1, -1, -1, f"err:{type(e).__name__}"

rows = []
for src, files in SOURCES.items():
    print(f"\n### {src}: {len(files)} structures", flush=True)
    for i, f in enumerate(files):
        seq, db, nbp, nhair, nstem, njunc, status = run_dssr(os.path.realpath(f))
        key = os.path.relpath(os.path.realpath(f), "$NUCLEO_REPO")
        rows.append((src, key, len(db), nbp, nhair, nstem, njunc, status, db))
        if i % 25 == 0:
            print(f"  [{i+1}/{len(files)}] nbp={nbp} hairpins={nhair} stems={nstem} {status}", flush=True)

OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w") as fh:
    fh.write("source\tfile\tn_nt\tn_bp\tn_hairpin\tn_stem\tn_junction\tstatus\tdotbracket\n")
    for r in rows:
        fh.write("\t".join(str(x) for x in r) + "\n")

print("\n========== SUMMARY ==========")
for src in SOURCES:
    ok = [r for r in rows if r[0] == src and r[7] == "ok"]
    if not ok:
        print(f"{src}: no ok results"); continue
    import statistics as stt
    print(f"{src}: n={len(ok)}  median hairpins={stt.median([r[4] for r in ok])} "
          f"median stems={stt.median([r[5] for r in ok])} median bp={stt.median([r[3] for r in ok])}")
print(f"\n[OK] wrote {OUT}")
