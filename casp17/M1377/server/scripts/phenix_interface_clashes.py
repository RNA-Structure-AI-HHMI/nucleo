#!/usr/bin/env python3
"""Count protein<->RNA INTERFACE clashes using Phenix (MolProbity definition).

Runs phenix.clashscore (json=True verbose=True), parses flat_results (every bad
clash, >=0.4 A vdW overlap, with H added by reduce), and counts the unique clash
pairs that span a PROTEIN chain (A/B) and the RNA chain (C). This is the Phenix
analogue of the earlier ad hoc <2.5 A heavy-atom proxy.

Run in the phenix env (source .../phenix_env.sh first). Usage:
  python3 phenix_interface_clashes.py <pdb> [<pdb> ...]
Prints: file, total_clashes, interface_clashes (protein-RNA).
"""
import json, os, subprocess, sys, tempfile

PROTEIN = {"A", "B"}
RNA = {"C"}


def clashes(pdb):
    pdb = os.path.abspath(pdb)
    with tempfile.TemporaryDirectory() as td:
        r = subprocess.run(["phenix.clashscore", f"model={pdb}", "json=True", "verbose=True"],
                           cwd=td, capture_output=True, text=True, timeout=600)
    t = r.stdout; s = t.find("{")
    if s < 0:
        return None, None, None
    d = json.loads(t[s:t.rfind("}") + 1])
    flat = d.get("flat_results") or []
    score = None
    sr = d.get("summary_results", {})
    inner = next(iter(sr.values()), {}) if isinstance(sr, dict) else {}
    score = inner.get("clashscore")
    seen, iface = set(), set()
    for c in flat:
        sc = (c.get("chain_id") or "").strip()
        tc = (c.get("target_chain_id") or "").strip()
        a = (sc, (c.get("resseq") or "").strip(), (c.get("name") or "").strip())
        b = (tc, (c.get("target_resseq") or "").strip(), (c.get("target_name") or "").strip())
        key = frozenset((a, b))
        if key in seen:
            continue
        seen.add(key)
        if ({sc, tc} & PROTEIN) and ({sc, tc} & RNA):
            iface.add(key)
    return score, len(seen), len(iface)


def main():
    print(f"{'file':46s} {'clashscore':>10s} {'total_clash':>11s} {'iface(P-RNA)':>12s}")
    for pdb in sys.argv[1:]:
        sc, tot, ifc = clashes(pdb)
        name = pdb.split("/")[-1]
        if sc is None:
            print(f"{name:46s} {'NA':>10s}")
        else:
            print(f"{name:46s} {sc:10.1f} {tot:11d} {ifc:12d}")


if __name__ == "__main__":
    main()
