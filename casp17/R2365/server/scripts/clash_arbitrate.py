#!/usr/bin/env python3
"""Per-rank raw-vs-OpenMM clashscore arbitration for the R2365 BASE + AHS bundles.

Runs phenix.clashscore on the raw prediction and the OpenMM-relaxed-and-restored
prediction for every rank, then ships whichever has the lower clashscore. A rank
with no OpenMM output (NaN failure) ships raw. Writes clash/phenix_arbitration.tsv
and clash/shipped_paths.tsv (rank -> chosen pdb per server). Run in phenix env.
"""
import json
import subprocess
import tempfile
from pathlib import Path

PROJ = Path("$NUCLEO_REPO/projects/CAMPAIGN")
SERVERS = {  # server -> (raw_dir, openmm_full_dir)
    "base": (PROJ / "openmm/base/rna_only_inputs", PROJ / "openmm/base_full"),
    "ahs":  (PROJ / "openmm/ahs/rna_only_inputs",  PROJ / "openmm/ahs_full"),
}
RANKS = ["01", "02", "03", "04", "05"]


def clashscore(pdb: Path):
    if not pdb.exists():
        return None
    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run(["phenix.clashscore", str(pdb), "json=True"],
                           cwd=tmp, capture_output=True, text=True, timeout=300)
    s = r.stdout.find("{")
    if s < 0:
        return None
    depth = 0
    for i in range(s, len(r.stdout)):
        depth += {"{": 1, "}": -1}.get(r.stdout[i], 0)
        if depth == 0:
            e = i + 1
            break
    sr = json.loads(r.stdout[s:e]).get("summary_results", {})
    inner = next(iter(sr.values()), {})
    return inner.get("clashscore")


def main():
    arb_rows, ship_rows = [], []
    for srv, (rawd, ommd) in SERVERS.items():
        if not ommd.exists():
            print(f"  {srv}: skip (no OpenMM dir {ommd})")
            continue
        for rk in RANKS:
            raw = rawd / f"rank_{rk}_pdb.pdb"
            omm = ommd / f"rank_{rk}_pdb.openmm.pdb"
            cr, co = clashscore(raw), clashscore(omm)
            if co is None:
                pick, pickpath, note = "raw", raw, "openmm-NaN-fallback"
            elif cr is None:
                pick, pickpath, note = "openmm", omm, "raw-missing"
            else:
                pick = "openmm" if co <= cr else "raw"
                pickpath = omm if pick == "openmm" else raw
                note = "" if pick == "openmm" else "RAW-FALLBACK(lower-clash)"
            arb_rows.append((srv, rk, cr, co, pick, note))
            ship_rows.append((srv, rk, str(pickpath)))
            print(f"  {srv:4s} rank_{rk}: raw={cr}  openmm={co}  -> {pick} {note}")
    (PROJ / "clash").mkdir(exist_ok=True)
    with open(PROJ / "clash/phenix_arbitration.tsv", "w") as fh:
        fh.write("server\trank\traw_clashscore\topenmm_clashscore\tpick\tnote\n")
        for r in arb_rows:
            fh.write("\t".join("" if x is None else str(x) for x in r) + "\n")
    with open(PROJ / "clash/shipped_paths.tsv", "w") as fh:
        fh.write("server\trank\tpdb\n")
        for r in ship_rows:
            fh.write("\t".join(r) + "\n")
    print(f"\n-> clash/phenix_arbitration.tsv, clash/shipped_paths.tsv")


if __name__ == "__main__":
    main()
