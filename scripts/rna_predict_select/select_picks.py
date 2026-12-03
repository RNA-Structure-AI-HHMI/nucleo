#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Stanford University and Howard Hughes Medical Institute. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""select_picks: turn a score_pool.py scored TSV into the EXPERT top-5 (and optionally reproduce
the frozen BASE top-5), with a manifest + per-pick rationale.

EXPERT (default) = selection.open_top5 (the open policy: 3 any-member pLDDT + 2 template-obedience).
`--expert interface-pde` is the protein-RNA ranker (SEL-06: per member the lowest chain_pair_gpde[protein][rna],
members in open-policy order). The
composite funnel (selection.expert_top5: gate_pass -> composite rank -> pLDDT, then valid as tiebreaks ->
USalign-TM diversity hedge) is an older policy the skills do not use: `--expert composite` serves gate diagnostics
only.
Writes:
  <out>/expert/manifest.tsv          rank, pred_id, member, msa, composite, plddt, gate_pass, clauses
  <out>/expert/rank_0N.pdb           the picked PDBs (copied, so the bundle is self-contained)
  <out>/expert/rationale.md          why each was picked (clause values + diversity decisions)

BASE reproduction (optional, --reproduce-base): selection.base_policy_top5 over the rMSA('on') subset
(one slot per fleet member by pLDDT) -> <out>/base/. When fleet_predict.py's fleet_top_5_by_plddt exists it is
the same baseline; this is for a pool built from scratch.

Usage:
  python select_picks.py --scored scored.tsv --out picks/ [--reproduce-base] [--diversity-tm 0.85]
"""

from __future__ import annotations
import argparse, csv, os, shutil, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import selection as S


def _rows(path):
    return list(csv.DictReader(open(path), delimiter="\t"))


def _typed(rows):
    for r in rows:
        r["valid"] = bool(int(r.get("valid", 1)))
        r["gate_pass"] = bool(int(r.get("gate_pass", 1)))
        r["composite"] = float(r.get("composite", 0) or 0)
        r["plddt"] = float(r.get("plddt", 0) or 0)
    return rows


def _write_bundle(picks, scored_rows, out_dir, clause_names, label):
    os.makedirs(out_dir, exist_ok=True)
    by_path = {r["pdb_path"]: r for r in scored_rows}
    man = os.path.join(out_dir, "manifest.tsv")
    cols = (
        ["rank", "pred_id", "member", "msa", "composite", "plddt", "gate_pass"]
        + [f"cl_{n}" for n in clause_names]
        + ["src_pdb_path"]
    )
    with open(man, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for i, p in enumerate(picks, 1):
            src = by_path.get(p["pdb_path"], {})
            row = {
                "rank": i,
                "pred_id": src.get("pred_id", ""),
                "member": p.get("member"),
                "msa": p.get("msa"),
                "composite": p.get("composite"),
                "plddt": p.get("plddt"),
                "gate_pass": int(bool(p.get("gate_pass", True))),
                "src_pdb_path": p["pdb_path"],
            }
            for n in clause_names:
                row[f"cl_{n}"] = src.get(f"cl_{n}", "")
            w.writerow(row)
            dst = os.path.join(out_dir, f"rank_{i:02d}.pdb")
            shutil.copyfile(p["pdb_path"], dst)
    return man


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", required=True, help="scored TSV from score_pool.py")
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--reproduce-base",
        action="store_true",
        help="also emit a reproduced BASE top-5 (one-per-member pLDDT, rMSA subset)",
    )
    ap.add_argument(
        "--expert",
        choices=["open", "interface-pde", "composite"],
        default="open",
        help="EXPERT selection authority. open (default, DEPLOYABLE): one pick per member by "
        "pLDDT from ANY member, top 3, + 2 template-obedience picks. interface-pde = protein-RNA complexes: per "
        "member the lowest chain_pair_gpde[protein][rna] (needs --protein-chains, --rna-chains). "
        "composite = an older motif-rank+diversity funnel the skills do not use; for GATE diagnostics.",
    )
    ap.add_argument(
        "--gate",
        choices=["TRUST", "SUSPECT"],
        default="SUSPECT",
        help="Template trust verdict. TRUST + --template-csv uses the obedience arm.",
    )
    ap.add_argument(
        "--template-csv",
        action="append",
        default=[],
        help="Fed templates obedience is measured against, one per TRUST-gated templated chain: "
        "CHAIN=path (repeat per chain), or a bare path for chain A.",
    )
    ap.add_argument(
        "--protein-chains",
        default="",
        help="interface-pde: comma-separated protein chain letters of the input (e.g. A).",
    )
    ap.add_argument(
        "--rna-chains", default="", help="interface-pde: comma-separated RNA chain letters of the input (e.g. B)."
    )
    ap.add_argument(
        "--reserve-conditioned",
        type=int,
        default=0,
        help="De novo contact arm: reserve N top-5 slots for the gpde-best ITT_contact "
        "(RNet-PK contact-conditioned) preds. Pool must include ITT_contact rows. Use 1. This "
        "replaces the open policy: the other slots are the global pLDDT top, with no per-member cap and no "
        "obedience picks. Without it, ITT_contact rows are dropped (and counted).",
    )
    ap.add_argument(
        "--top-n",
        type=int,
        default=5,
        help="Deploy bundle size. A CASP bundle must have 5 models; a shorter selection is padded to --top-n.",
    )
    ap.add_argument("--diversity-tm", type=float, default=S.DIVERSITY_TM)
    ap.add_argument(
        "--no-diversity",
        action="store_true",
        help="(composite only) skip USalign TM-diversity (faster; pure gate+composite+pLDDT)",
    )
    args = ap.parse_args()

    rows = _rows(args.scored)
    alias = sorted({r["member"] for r in rows if r.get("member") and S.canonical_member(r["member"]) != r["member"]})
    if alias:
        print(
            f"WARNING member ids {', '.join(alias)} read as {', '.join(map(S.canonical_member, alias))} "
            "(the selector's spelling; build_pool.py writes it)",
            file=sys.stderr,
        )
        for r in rows:
            if r.get("member"):
                r["member"] = S.canonical_member(r["member"])
    # Fail on a ranker field that neither the summary JSON nor the table carries, instead of ranking by -1.
    need = [("plddt", rows)]
    cond = [r for r in rows if S._cell_of(r) in S.CONDITIONED_CELLS]
    if args.reserve_conditioned > 0:
        need.append(("gpde", cond))
    if args.expert == "interface-pde":
        prot = [c for c in args.protein_chains.split(",") if c]
        rna = [c for c in args.rna_chains.split(",") if c]
        if not prot or not rna:
            sys.exit("ERROR --expert interface-pde needs --protein-chains and --rna-chains")
        try:
            [S.chain_index(c) for c in prot + rna]
        except ValueError as e:
            sys.exit(f"ERROR {e}")
        need.append(("chain_pair_gpde", rows))
    for fld, rs in need:
        miss = S.missing_conf(rs, fld)
        if miss:
            sys.exit(
                f"ERROR {len(miss)} rows have no {fld!r} in their summary JSON or the table "
                f"(first: {miss[0]['pdb_path']})"
            )
    rows = _typed(rows)
    notes = []
    if args.reserve_conditioned <= 0 and cond:
        rows = [r for r in rows if S._cell_of(r) not in S.CONDITIONED_CELLS]
        notes.append(f"dropped {len(cond)} ITT_contact rows (no --reserve-conditioned)")
    # recover clause names from header
    with open(args.scored) as f:
        header = f.readline().rstrip("\n").split("\t")
    clause_names = [h[3:] for h in header if h.startswith("cl_") and not h.endswith("_d")]

    if args.reserve_conditioned > 0:
        # De novo contact arm: global-confidence normal + gpde-best contact-conditioned reserved slot(s).
        picks, meta = S.denovo_reserve_top5(rows, reserve=args.reserve_conditioned)
        if meta["reserved"] < args.reserve_conditioned:
            sys.exit(
                f"ERROR reserved {meta['reserved']} of {args.reserve_conditioned} ITT_contact slots "
                f"({meta['n_conditioned_scored']} ITT_contact rows with a gpde)"
            )
        notes.append(
            "reserve rule, not the open policy: the other slots are the global pLDDT top over every member, with no "
            "per-member cap and no obedience picks"
        )
    elif args.expert == "open":
        chain_tpl = dict(t.split("=", 1) if "=" in t else ("A", t) for t in args.template_csv)
        picks, meta = S.open_top5(rows, chain_templates=chain_tpl if args.gate == "TRUST" else None)
        meta["gate"] = args.gate
    elif args.expert == "interface-pde":
        picks, meta = S.interface_top5(rows, prot, rna, top_n=args.top_n)
        notes.append("interface PDE per pick: " + ", ".join(f"{p['interface_pde']:.3f}" for p in meta["picks"]))
        if meta["no_interface_pde"]:
            notes.append(f"{meta['no_interface_pde']} structures had no interface PDE and were left out")
    else:
        div = 2.0 if args.no_diversity else args.diversity_tm  # tm>=2 never triggers -> diversity off
        picks, meta = S.expert_top5(rows, diversity_tm=div)
    if len(picks) < args.top_n:  # a CASP bundle needs top_n models; pad a short bundle to top_n
        # The open policy and interface-pde rank every member by pLDDT; the others by each cell's own RANKBY field.
        rb = "plddt" if args.expert in ("open", "interface-pde") and args.reserve_conditioned <= 0 else None
        n0 = len(picks)
        # Reserved ITT_contact slots are already in the picks; the backfill never adds more.
        bf_rows = [r for r in rows if S._cell_of(r) not in S.CONDITIONED_CELLS]
        picks, n_gated = S.backfill_to_n(picks, bf_rows, args.top_n, rank_by=rb)
        meta["mode"] = meta.get("mode", "") + f" +{len(picks) - n0} backfill({rb or 'cell RANKBY'}) to {len(picks)}"
        if n_gated:
            notes.append(f"backfill: assembly gate removed {n_gated} candidates")
    if "assembly_gate" in meta and meta["assembly_gate"]["dropped"]:
        notes.append(f"assembly gate dropped {meta['assembly_gate']['dropped']} structures")
    man = _write_bundle(picks, rows, os.path.join(args.out, "expert"), clause_names, "expert")

    # rationale
    rat = os.path.join(args.out, "expert", "rationale.md")
    with open(rat, "w") as f:
        f.write("# EXPERT top-5 rationale\n\n")
        f.write(f"- authority: {args.expert} | gate: {meta.get('gate', args.gate)} | mode: {meta.get('mode', '')}\n")
        for n in notes:
            f.write(f"- {n}\n")
        if args.expert == "composite":
            f.write(
                f"- pool in: {meta['n_in']}  valid: {meta['n_valid']}  "
                f"diversity: {'off' if args.no_diversity else f'min-TM < {args.diversity_tm}'}\n"
            )
        f.write("\n| rank | member | msa | composite | plddt | gate | clauses |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        by_path = {r["pdb_path"]: r for r in rows}
        for i, p in enumerate(picks, 1):
            src = by_path.get(p["pdb_path"], {})
            cl = " ".join(f"{n}={src.get(f'cl_{n}', '')}" for n in clause_names)
            f.write(
                f"| {i} | {src.get('member', p.get('member'))} | {src.get('msa', p.get('msa'))} | "
                f"{src.get('composite', '')} | {src.get('plddt', '')} | "
                f"{src.get('gate_pass', '')} | {cl} |\n"
            )
    print(f"EXPERT picks ({args.expert}) -> {man}")
    print(f"  gate: {meta.get('gate', args.gate)}, mode: {meta.get('mode', '')}, {len(picks)} picks")
    for n in notes:
        print(f"  {n}")

    if args.reproduce_base:
        on = [r for r in rows if r.get("msa") == "on"]
        base = S.base_policy_top5(on or rows, rank_by="plddt", want_max=True)
        bman = _write_bundle(base, rows, os.path.join(args.out, "base"), clause_names, "base")
        print(f"BASE (reproduced) -> {bman}")


if __name__ == "__main__":
    main()
