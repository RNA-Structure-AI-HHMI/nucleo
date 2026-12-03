#!/usr/bin/env python3
"""OpenMM relax the M1435 top-5 — RNP-safe (bypasses _strip_to_rna).

The standard `runner.postprocess.postprocess()` / `runner/postprocess.py recipe=openmm`
path calls `_strip_to_rna()` first, which filters to a hard-coded RNA-residue
allowlist and drops any chain with no surviving residues. For M1435 that would
SILENTLY DELETE the entire 562-aa METTL16 chain and "relax" a bare 60-nt RNA.
(First hit on an earlier CASP17 target.)

So import `runner.postprocess._run_openmm` directly and hand it the unfiltered
multi-chain PDB. The underlying worker uses amber14-all.xml + implicit/gbn2.xml,
which handles RNA + protein in one pass; its only chain-1 mutation (5'-PO3 strip)
is a no-op on protein.

Relax runs on EVERY shipped bundle regardless of whether we submit: it lifts
OST stereochem-LDDT by +0.03-0.06 at ~zero TM cost, and raw predicted RNA clashes
hard (clashscore ~35-40 raw vs ~2 relaxed). The CASP submission mechanics
(5'-phosphate re-injection, chain-ID format, AUTHOR/METHOD) are NOT done here --
this deliverable stops at the relaxed picks.

Usage:
  python3 relax_picks.py --picks picks/expert --out picks/expert_relaxed [--max-iter 100]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from runner.postprocess import _run_openmm  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--picks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-iter", type=int, default=100,
                    help="100 for a 622-residue complex; the <=50nt iter=20 rule is for small RNA")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    report = []
    for raw in sorted(args.picks.glob("rank_*.pdb")):
        out = args.out / raw.name
        print(f"relaxing {raw.name} ...", flush=True)
        ok, err = _run_openmm(raw, out, model_family="v1", k_rest=0.0,
                              max_iter=args.max_iter, timeout=3600)
        # Verify the protein SURVIVED -- this is the whole point of the bypass.
        n_before = n_after = -1
        try:
            import gemmi
            a = gemmi.read_structure(str(raw)); a.setup_entities()
            n_before = sum(len(c) for c in a[0])
            if ok and out.exists():
                b = gemmi.read_structure(str(out)); b.setup_entities()
                n_after = sum(len(c) for c in b[0])
        except Exception as e:
            err = f"{err or ''} | verify failed: {e}"
        rec = {"file": raw.name, "ok": bool(ok), "err": str(err) if err else None,
               "res_before": n_before, "res_after": n_after}
        if ok and n_after >= 0 and n_after < 0.9 * n_before:
            rec["ok"] = False
            rec["err"] = (f"CHAIN LOSS: {n_before} -> {n_after} residues. "
                          "This is the _strip_to_rna failure mode -- do not ship.")
        report.append(rec)
        print(f"   ok={rec['ok']} residues {n_before} -> {n_after}"
              + (f"  ERR: {rec['err']}" if rec["err"] else ""))

    (args.out / "relax_report.json").write_text(json.dumps(report, indent=2) + "\n")
    n_ok = sum(r["ok"] for r in report)
    print(f"\n{n_ok}/{len(report)} relaxed successfully -> {args.out}")
    if n_ok < len(report):
        print("!! ship RAW for any rank that failed; record it in RESULT.md")
    return 0 if n_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
