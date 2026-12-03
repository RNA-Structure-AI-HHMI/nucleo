"""Merge Phenix clashscore shard TSVs -> clash/phenix_pools.tsv + summary."""
import glob, os, statistics as st
from pathlib import Path
EXP = Path("$NUCLEO_REPO/projects/CAMPAIGN")
shards = sorted(glob.glob(str(EXP / "clash/shards/phenix.*of*.tsv")))
rows = []
for sh in shards:
    with open(sh) as f:
        next(f)
        for ln in f:
            rows.append(ln.rstrip("\n").split("\t"))
out = EXP / "clash" / "phenix_pools.tsv"
with out.open("w") as f:
    f.write("source\tfile\tclashscore\tnum_clashes\tstatus\n")
    for r in rows: f.write("\t".join(r) + "\n")
print(f"merged {len(shards)} shards, {len(rows)} structures -> {out}\n")
print(f"{'source':<18}{'n':>5}{'median':>9}{'p90':>8}{'max':>8}{'>30':>6}{'>50':>6}{'>100':>6}")
srcs = sorted(set(r[0] for r in rows))
for src in srcs:
    vals = sorted(float(r[2]) for r in rows if r[0] == src and r[4] == "ok" and r[2] not in ("nan", ""))
    if not vals:
        print(f"{src:<18}{0:>5}  (no ok)"); continue
    p90 = vals[int(0.9 * (len(vals) - 1))]
    print(f"{src:<18}{len(vals):>5}{st.median(vals):>9.1f}{p90:>8.1f}{max(vals):>8.1f}"
          f"{sum(v>30 for v in vals):>6}{sum(v>50 for v in vals):>6}{sum(v>100 for v in vals):>6}")
