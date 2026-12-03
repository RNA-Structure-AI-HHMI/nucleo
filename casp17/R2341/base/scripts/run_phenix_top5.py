"""Phenix clashscore on top-5 ranks for both R2341 bundles.

Two bundles:
  - DASLAB_HHMI_BASE       (submissions/fleet0424/strategy_1_one_per_ckpt_plddt/R2341)
  - DASLAB_AI_HHMI_SRV     (submissions/fleet0424_msa_both/strategy_S1cap_combined_plddt/R2341)

For each rank in each bundle, score:
  - <bundle>/rank_NN_pdb.pdb                       (raw)
  - <bundle>/openmm/rank_NN_pdb.openmm.full.pdb    (OpenMM-relaxed + 5'-PO3 + pLDDT restored) if present
"""
from __future__ import annotations
import json, subprocess, tempfile
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
SUBMISSIONS = PROJ / "submissions"

BUNDLES = {
    "DASLAB_HHMI_BASE_raw":
        (SUBMISSIONS / "fleet0424" / "strategy_1_one_per_ckpt_plddt" / "R2341",
         "rank_{r:02d}_pdb.pdb"),
    "DASLAB_HHMI_BASE_openmm":
        (SUBMISSIONS / "fleet0424" / "strategy_1_one_per_ckpt_plddt" / "R2341" / "openmm",
         "rank_{r:02d}_pdb.openmm.full.pdb"),
    "DASLAB_AI_HHMI_SRV_raw":
        (SUBMISSIONS / "fleet0424_msa_both" / "strategy_S1cap_combined_plddt" / "R2341",
         "rank_{r:02d}_pdb.pdb"),
    "DASLAB_AI_HHMI_SRV_openmm":
        (SUBMISSIONS / "fleet0424_msa_both" / "strategy_S1cap_combined_plddt" / "R2341" / "openmm",
         "rank_{r:02d}_pdb.openmm.full.pdb"),
}
OUT_TSV = PROJ / "clash" / "phenix_submissions.tsv"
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
    print(f"{'submission':<32} {'rank':<5} {'pdb':<40} {'clashscore':>12} {'num_clashes':>12} {'status':<10}")
    for sub, (bundle, fname_tpl) in BUNDLES.items():
        for r in range(1, 6):
            pdb = bundle / fname_tpl.format(r=r)
            if not pdb.exists():
                print(f"{sub:<32} {r:<5} {pdb.name:<40} {'(missing)':>12} {'-':>12} {'skip':<10}")
                continue
            # Resolve symlink so phenix sees the real file
            pdb = pdb.resolve()
            result = run_phenix(pdb)
            rows.append((sub, r, pdb.name, result))
            print(f"{sub:<32} {r:<5} {pdb.name:<40} {result['clashscore']:>12.2f} {result['num_clashes']:>12d} {result['status']:<10}")
    with OUT_TSV.open("w") as f:
        f.write("submission\trank\tpdb\tclashscore\tnum_clashes\tstatus\n")
        for sub, r, name, res in rows:
            f.write(f"{sub}\t{r}\t{name}\t{res['clashscore']}\t{res['num_clashes']}\t{res['status']}\n")
    print(f"\n[OK] wrote {OUT_TSV}")


if __name__ == "__main__":
    main()
