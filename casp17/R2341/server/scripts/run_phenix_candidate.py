"""Phenix clashscore on the candidate-top5 4-fresh-swap bundle.

Scores each of the 5 ranks in two states:
  - raw      (submissions/candidate_top5_4fresh_swap/openmm_bundle/rank_NN_pdb.pdb)
  - openmm   (submissions/candidate_top5_4fresh_swap/openmm/rank_NN_pdb.openmm.full.pdb)

Writes per-rank clashscore TSV. Used as input for the per-rank OpenMM-vs-raw
arbitration policy.
"""
from __future__ import annotations
import json, subprocess, tempfile
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
ROOT = PROJ / "submissions" / "candidate_top5_4fresh_swap"

BUNDLES = {
    "CANDIDATE_raw":    (ROOT / "openmm_bundle", "rank_{r:02d}_pdb.pdb"),
    "CANDIDATE_openmm": (ROOT / "openmm",        "rank_{r:02d}_pdb.openmm.full.pdb"),
}
OUT_TSV = PROJ / "clash" / "phenix_candidate.tsv"
OUT_TSV.parent.mkdir(parents=True, exist_ok=True)


def run_phenix(pdb: Path, timeout: int = 300) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="phenix_"))
    cmd = ["phenix.clashscore", f"model={pdb}", "json=True", "verbose=False",
           "keep_hydrogens=False", "do_flips=False"]
    try:
        res = subprocess.run(cmd, cwd=str(tmp), capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"clashscore": float("nan"), "num_clashes": -1, "status": "timeout"}
    if res.returncode != 0:
        return {"clashscore": float("nan"), "num_clashes": -1, "status": f"rc={res.returncode}"}
    start = res.stdout.find("{")
    if start == -1:
        return {"clashscore": float("nan"), "num_clashes": -1, "status": "no_json"}
    depth = 0; end = -1; in_str = False; esc = False
    for i in range(start, len(res.stdout)):
        c = res.stdout[i]
        if esc: esc = False; continue
        if c == "\\": esc = True; continue
        if c == '"': in_str = not in_str; continue
        if in_str: continue
        if c == "{": depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0: end = i + 1; break
    if end == -1:
        return {"clashscore": float("nan"), "num_clashes": -1, "status": "json_unbalanced"}
    obj = json.loads(res.stdout[start:end])
    sr = obj.get("summary_results", {})
    inner = next(iter(sr.values()), {}) if sr else {}
    return {"clashscore": inner.get("clashscore", float("nan")),
            "num_clashes": inner.get("num_clashes", inner.get("clashes", -1)),
            "status": "ok"}


def main():
    rows = []
    print(f"{'submission':<20} {'rank':<5} {'pdb':<45} {'clashscore':>12} {'num_clashes':>12} {'status':<10}")
    for sub, (bundle, fname_tpl) in BUNDLES.items():
        for r in range(1, 6):
            pdb = bundle / fname_tpl.format(r=r)
            if not pdb.exists():
                print(f"{sub:<20} {r:<5} {pdb.name:<45} {'(missing)':>12} {'-':>12} {'skip':<10}")
                continue
            pdb = pdb.resolve()
            result = run_phenix(pdb)
            rows.append((sub, r, pdb.name, result))
            print(f"{sub:<20} {r:<5} {pdb.name:<45} {result['clashscore']:>12.2f} {result['num_clashes']:>12d} {result['status']:<10}")
    with OUT_TSV.open("w") as f:
        f.write("submission\trank\tpdb\tclashscore\tnum_clashes\tstatus\n")
        for sub, r, name, res in rows:
            f.write(f"{sub}\t{r}\t{name}\t{res['clashscore']}\t{res['num_clashes']}\t{res['status']}\n")
    print(f"\n[OK] wrote {OUT_TSV}")


if __name__ == "__main__":
    main()
