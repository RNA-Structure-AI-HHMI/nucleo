#!/usr/bin/env python3
"""Score every prediction in the R2453/R2454 pool with exact G4 geometry + confidence.

Emits one row per prediction:
  target, spec, arm, cell, seed, sample, file
  plddt, gpde, ptm, ranking_score                       (confidence channels)
  n_tetrads, tetrads, hoogsteen_total, register_*       (exact DSSR G4 metrics)
  tetrad_planarity/area, rise, n_syn, n_inverted_ribose
  obedience-relevant: which register hypothesis it matches

Register hypotheses (1-based residue numbers):
  R2454   single register     : (1,8,13,20) (2,9,14,21) (3,10,15,22)
  R2453 A : tract3 = 13,14,15 : (1,8,13,20) (2,9,14,21) (3,10,15,22)
  R2453 B : tract3 = 14,15,16 : (1,8,14,20) (2,9,15,21) (3,10,16,22)

DISCIPLINE: a DSSR failure RAISES and is recorded as detector_error, never as
"no tetrad". Rows with detector_error are excluded from formation-rate denominators
and reported separately.
"""
from __future__ import annotations
import argparse, csv, json, os, re, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(HERE))
from g4_metrics import g4_report, DetectorError          # noqa: E402

REGISTERS = {
    # clean registers
    "R2454_A": [(1, 8, 13, 20), (2, 9, 14, 21), (3, 10, 15, 22)],
    "R2453_A": [(1, 8, 13, 20), (2, 9, 14, 21), (3, 10, 15, 22)],
    "R2453_B": [(1, 8, 14, 20), (2, 9, 15, 21), (3, 10, 16, 22)],
    # bulged registers: tract 3 draws 3 of the 4 guanines G13-G16, everting one.
    # Observed spontaneously in the register-B template arm, and the structural
    # setting the dissertation's "one syn G + multiple C2'-endo + unconventional
    # central tetrad" would require.
    "R2453_C_bulge15": [(1, 8, 13, 20), (2, 9, 14, 21), (3, 10, 16, 22)],   # G15 everted
    "R2453_C_bulge14": [(1, 8, 13, 20), (2, 9, 15, 21), (3, 10, 16, 22)],   # G14 everted
}
# alternative registers worth detecting even though we do not template them
EXTRA_REGISTERS = {
    # the deposited-sibling register, which our 11A substitution should forbid
    "sibling_9_11": [(1, 9, 13, 20), (2, 10, 14, 21), (3, 11, 15, 22)],
}


def parse_path(p: Path):
    """Two layouts:
      fleet_predict : pool/<spec>__<arm>/<cell>/<target>/seed_<S>/predictions/<f>.cif
      predict_rna   : pool/atomtpl__<arm>/<name>/seed_<S>/predictions/<f>.cif
    """
    parts = p.parts
    try:
        i = parts.index("pool")
    except ValueError:
        return None
    spec, arm = parts[i + 1].split("__", 1)
    if parts[i + 3].startswith("seed_"):        # predict_rna layout: no cell level
        cell, target = spec, parts[i + 2]
    else:
        cell, target = parts[i + 2], parts[i + 3]
    # normalise the run name back to the CASP target id (R2454_atomtpl_regA -> R2454)
    m0 = re.match(r"(R24\d\d)", target)
    if m0:
        target = m0.group(1)
    m = re.search(r"seed_(\d+)_sample_(\d+)", p.name)
    if not m:
        return None
    vm = re.search(r"\.relax(\d+)\.pdb$", p.name)
    return dict(target=target, spec=spec, arm=arm, cell=cell,
                seed=int(m.group(1)), sample=int(m.group(2)),
                variant=("relax" + vm.group(1)) if vm else "raw")


def confidence_for(cif: Path):
    name = re.sub(r"\.relax\d+\.pdb$", ".cif", cif.name).replace(".pdb", ".cif")
    m = re.search(r"(.+)_seed_(\d+)_sample_(\d+)\.cif$", name)
    if not m:
        return {}
    cif = cif.parent / name
    j = cif.parent / f"{m.group(1)}_seed_{m.group(2)}_summary_confidence_sample_{m.group(3)}.json"
    if not j.exists():
        return {}
    try:
        d = json.loads(j.read_text())
    except Exception:
        return {}
    out = {k: d.get(k) for k in ("plddt", "gpde", "ptm", "has_clash", "ranking_score")}
    if out.get("ranking_score") is None and out.get("ptm") is not None:
        hc = d.get("has_clash") or 0
        try:
            hc = float(hc)
        except Exception:
            hc = 0.0
        out["ranking_score"] = float(out["ptm"]) - 100.0 * hc
    return out


def score_one(cif_str):
    cif = Path(cif_str)
    meta = parse_path(cif)
    if meta is None:
        return None
    row = dict(file=str(cif), **meta)
    row.update(confidence_for(cif))
    try:
        rep = g4_report(str(cif))
    except DetectorError as e:
        row["detector_error"] = str(e)[:200]
        return row
    row["detector_error"] = ""
    got = {tuple(sorted(int(x) for x in t.split("+"))) for t in rep["tetrads"]}
    row.update(
        n_tetrads=rep["n_tetrads"],
        tetrads=";".join(rep["tetrads"]),
        hoogsteen_total=rep["hoogsteen_total"],
        hoogsteen_per_tetrad=";".join(map(str, rep["hoogsteen_hbonds"])),
        planarity=";".join(map(str, rep["tetrad_planarity"])),
        area=";".join(map(str, rep["tetrad_area"])),
        rise=";".join(map(str, rep.get("rise", []))),
        n_pairs=rep["n_pairs"],
        n_syn=rep["n_syn"],
        syn_residues=";".join(map(str, rep["syn_residues"])),
        n_inverted_ribose=rep["n_inverted_ribose"],
        inverted_ribose=";".join(map(str, rep["inverted_ribose"])),
    )
    for name, tets in {**REGISTERS, **EXTRA_REGISTERS}.items():
        exp = {tuple(sorted(t)) for t in tets}
        row[f"reg_{name}_hit"] = len(exp & got)
        row[f"reg_{name}_exact"] = int(exp == got)
    # which named register does it match best (only registers defined for THIS target,
    # so R2453 rows are never labelled with R2454's identically-numbered register)
    cands = [n for n in REGISTERS if n.startswith(meta["target"])] + list(EXTRA_REGISTERS)
    best, bestn = "", -1
    for name in cands:
        if row[f"reg_{name}_hit"] > bestn:
            best, bestn = name, row[f"reg_{name}_hit"]
    row["register_best"] = best if bestn > 0 else "none"
    row["register_best_hit"] = bestn
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="pool")
    ap.add_argument("--out", default="scored.tsv")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--glob", default="*_sample_*.cif",
                    help="*_sample_*.cif (raw) | *_sample_*.relax100.pdb | ...relax500.pdb")
    a = ap.parse_args()

    cifs = sorted(str(p) for p in (PROJ / a.pool).rglob(a.glob))
    print(f"[score] {len(cifs)} predictions")
    rows = []
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        futs = {ex.submit(score_one, c): c for c in cifs}
        for n, f in enumerate(as_completed(futs), 1):
            r = f.result()
            if r:
                rows.append(r)
            if n % 250 == 0:
                print(f"  {n}/{len(cifs)}")

    if not rows:
        sys.exit("[score] no rows produced")
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    out = PROJ / a.out
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, delimiter="\t", restval="")
        w.writeheader(); w.writerows(rows)

    nerr = sum(1 for r in rows if r.get("detector_error"))
    ok = [r for r in rows if not r.get("detector_error")]
    print(f"\nwrote {out}  ({len(rows)} rows, {nerr} detector errors)")
    if ok:
        n3 = sum(1 for r in ok if r.get("n_tetrads") == 3)
        full = sum(1 for r in ok if r.get("hoogsteen_total") == 24)
        print(f"  3-tetrad formation rate : {n3}/{len(ok)} = {100*n3/len(ok):.1f}%")
        print(f"  full 24-Hoogsteen rate  : {full}/{len(ok)} = {100*full/len(ok):.1f}%")
        from collections import Counter
        for tgt in sorted({r["target"] for r in ok}):
            sub = [r for r in ok if r["target"] == tgt]
            c = Counter(r["register_best"] for r in sub)
            print(f"  {tgt}: register_best {dict(c)}")


if __name__ == "__main__":
    main()
