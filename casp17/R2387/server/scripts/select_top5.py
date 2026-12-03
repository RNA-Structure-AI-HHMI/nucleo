#!/usr/bin/env python3
"""Select BASE and AHS top-5 for R2387 from the pooled fleet predictions.

Reads analysis/mechanism_score.tsv (produced by mechanism_score.py over the whole
pool; columns include pdb, valid, mech, pk_formed, plddt_rna, holo) and:

  BASE: from fleet_outputs_base only -> one-per-ckpt by pLDDT (the frozen rule).
  AHS : from the AHS + specialist pools -> validity gate -> rank by mechanism
        (mech desc, plddt tiebreak) -> basin-diverse (>=1 PK-formed pk>=3 AND
        >=1 canonical/non-PK pk<=1, when both exist) with max 1 per (ckpt x pool).

Writes picks/{base,ahs}/rank_0N_pdb.pdb (copies) + picks/{base,ahs}_picks.tsv.

The selection is INTENTIONALLY not pure-pLDDT for AHS (INV-40: the near-native 8HBA
template inflates pLDDT on the template-on ckpts); mechanism is the primary axis,
pLDDT only the tiebreak.
"""
from __future__ import annotations
import argparse, csv, re, shutil, subprocess
from pathlib import Path

PROJ = Path("$NUCLEO_REPO/projects/CAMPAIGN")
PATH_RE = re.compile(r"/(fleet_outputs_[A-Za-z0-9_]+)/R2387/([^/]+)/R2387/seed_(\d+)/")


def tm_min(a, b):
    """min(TM1,TM2) between two RNA PDBs via USalign -mol RNA -outfmt 2 (~symmetric)."""
    try:
        out = subprocess.run(["USalign", "-mol", "RNA", "-outfmt", "2", a, b],
                             capture_output=True, text=True, timeout=120).stdout
        for ln in out.splitlines():
            if ln and not ln.startswith("#"):
                f = ln.split()
                return min(float(f[2]), float(f[3]))
    except Exception:
        pass
    return 1.0   # on failure, treat as redundant (conservative: don't pick)


def meta(pdb):
    m = PATH_RE.search(pdb)
    if not m:
        return None
    pool, ckpt, seed = m.group(1), m.group(2), m.group(3)
    return {"pool": pool, "ckpt": ckpt, "seed": seed,
            "cell": f"{pool}|{ckpt}"}   # one pick per (pool,ckpt)


def _norm(p):
    return p.split("fleet_outputs_", 1)[1] if "fleet_outputs_" in p else p


def load_quartet(tsv):
    """{normalized_path -> (dssr_quartet:int, coplan:float, hb:int)} from quartet_pool.tsv."""
    q = {}
    p = Path(tsv)
    if not p.exists():
        print(f"[warn] quartet TSV missing ({tsv}); quartet gate DISABLED")
        return q
    with open(p) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            try:
                q[_norm(r["id"])] = (int(r["dssr_quartet"]),
                                     float(r["coplan_rmsd"]) if r["coplan_rmsd"] else 9.0,
                                     int(r["n_interbase_hb"]))
            except (KeyError, ValueError):
                continue
    return q


def load(tsv, quartet_tsv=None):
    qmap = load_quartet(quartet_tsv) if quartet_tsv else {}
    rows = []
    with open(tsv) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            mt = meta(r["pdb"])
            if not mt:
                continue
            r.update(mt)
            for k in ("valid", "pk_formed", "holo"):
                r[k] = int(float(r[k]))
            for k in ("mech", "plddt_rna"):
                r[k] = float(r[k])
            qd = qmap.get(_norm(r["pdb"]), (None, 9.0, 0))
            r["quartet"], r["coplan"], r["q_hb"] = qd
            rows.append(r)
    return rows


def write_picks(picks, outdir, label):
    outdir.mkdir(parents=True, exist_ok=True)
    cols = ["rank", "ckpt", "pool", "holo", "valid", "quartet", "coplan", "q_hb",
            "mech", "pk_formed", "plddt_rna", "pdb"]
    with open(outdir.parent / f"{label}_picks.tsv", "w") as f:
        f.write("\t".join(cols) + "\n")
        for i, r in enumerate(picks, 1):
            r["rank"] = i
            f.write("\t".join(str(r.get(c, "")) for c in cols) + "\n")
            shutil.copy(r["pdb"], outdir / f"rank_{i:02d}_pdb.pdb")
    print(f"[{label}] {len(picks)} picks -> {outdir}")
    for i, r in enumerate(picks, 1):
        print(f"  rank{i}: {r['ckpt']:32s} pool={r['pool'][14:]:14s} holo={r['holo']} "
              f"quartet={r.get('quartet')} coplan={r.get('coplan')} "
              f"mech={r['mech']:.2f} pk={r['pk_formed']} plddt={r['plddt_rna']:.1f}")


def select_base(rows):
    base = [r for r in rows if r["pool"] == "fleet_outputs_base"]
    by_ckpt = {}
    for r in base:
        c = r["ckpt"]
        if c not in by_ckpt or r["plddt_rna"] > by_ckpt[c]["plddt_rna"]:
            by_ckpt[c] = r
    picks = sorted(by_ckpt.values(), key=lambda r: -r["plddt_rna"])[:5]
    return picks


def select_ahs(rows, tm_thresh=0.85, quartet_gate=True):
    """Mechanism-ranked, TM-diverse, QUARTET-GATED (v2): greedily take the highest-mech
    valid candidate that ALSO forms the expert-flagged core quartet (U8.G15.A19.A38,
    dssr_quartet==1) and is structurally distinct (min-TM <= tm_thresh) from every
    already-picked model, max 1 per (pool,ckpt) cell. Mechanism stays primary (INV-40);
    holo tiebreak keeps NAD coverage. If <5 distinct quartet-formers exist, fill from
    the remaining quartet-formers (redundancy noted)."""
    cand = [r for r in rows if r["pool"] != "fleet_outputs_base" and r["valid"] == 1]
    if quartet_gate:
        cand = [r for r in cand if r["quartet"] == 1]
    cand.sort(key=lambda r: (-r["mech"], -r["holo"], -r["plddt_rna"]))
    picks, used = [], set()
    # pass 1: TM-diverse greedy
    for r in cand:
        if len(picks) == 5:
            break
        if r["cell"] in used:
            continue
        if all(tm_min(r["pdb"], p["pdb"]) <= tm_thresh for p in picks):
            picks.append(r); used.add(r["cell"])
            print(f"  [ahs] picked {r['ckpt']} (mech {r['mech']:.2f}, pk {r['pk_formed']}) "
                  f"-- distinct (TM<= {tm_thresh})")
    # pass 2: fill remaining by mechanism (allow redundancy), distinct cells
    if len(picks) < 5:
        for r in cand:
            if len(picks) == 5:
                break
            if r["cell"] in used:
                continue
            picks.append(r); used.add(r["cell"])
            print(f"  [ahs] filled {r['ckpt']} (mech {r['mech']:.2f}) -- redundancy allowed")
    picks.sort(key=lambda r: (-r["mech"], -r["holo"], -r["plddt_rna"]))
    return picks[:5]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", default=str(PROJ / "analysis" / "mechanism_score.tsv"))
    ap.add_argument("--quartet_tsv", default=str(PROJ / "analysis" / "quartet_pool.tsv"))
    ap.add_argument("--outdir", default=str(PROJ / "picks"))
    ap.add_argument("--ahs-only", action="store_true",
                    help="re-pick AHS only (BASE is frozen; leave it untouched)")
    ap.add_argument("--no-quartet-gate", action="store_true")
    args = ap.parse_args()
    rows = load(args.tsv, args.quartet_tsv)
    nq = sum(1 for r in rows if r.get("quartet") == 1)
    print(f"loaded {len(rows)} scored predictions ({nq} form the core quartet)")
    out = Path(args.outdir)
    if not args.ahs_only:
        base = select_base(rows)
        if base:
            write_picks(base, out / "base", "base")
        else:
            print("[base] NO base predictions found (check fleet_outputs_base)")
    else:
        print("[base] FROZEN -- skipped (re-pick AHS only)")
    ahs = select_ahs(rows, quartet_gate=not args.no_quartet_gate)
    if ahs:
        write_picks(ahs, out / "ahs", "ahs")
    else:
        print("[ahs] NO valid quartet-forming AHS predictions found")


if __name__ == "__main__":
    main()
