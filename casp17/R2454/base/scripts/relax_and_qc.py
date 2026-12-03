#!/usr/bin/env python3
"""Relax a set of picks under several OpenMM iteration counts and QC every variant.

Answers, with measurements rather than convention, the question these NMR targets raise:
  do we ship RAW or RELAXED, and if relaxed, how hard?

Raw Nucleo predictions here run clashscore ~8-40, so raw is not shippable as-is.
But the relax control (scripts/relax_control.py) showed OpenMM inflates the 3'-outer
tetrad of a KNOWN-CORRECT BCL2 rG4 from ~42.5 to ~49 A^2 and flattens the measured
non-uniform rise (3.2/3.7 -> 3.4/3.4).  So we want the LEAST relaxation that clears
the clashes, chosen per rank.

Per candidate x variant we measure:
  - Phenix clashscore                     (a >=0.4 A overlap definition, H-aware)
  - OST bad bonds / bad angles / clashes  (the CASP-ranking sterics definition)
  - DSSR G4: n_tetrads, Hoogsteen total, tetrad areas, rises        (feature survival)
  - ribose chiral volume at C3'           (OST and Phenix are BLIND to this)
  - 5'-phosphate min contact              (the no-op declash-sweep failure mode)
  - heavy-atom RMSD to the raw model      (how far the relax moved it)

Selection rule (applied per rank, logged):
  1. drop variants with any OST bad bond/angle, any inverted ribose, or a lost tetrad
     (n_tetrads or Hoogsteen below the raw model's value);
  2. among survivors require clashscore <= --clash-target;
  3. among those pick the one with the SMALLEST tetrad-III area inflation vs raw
     (i.e. the least idealised), breaking ties by lower clashscore.
"""
from __future__ import annotations
import argparse, csv, json, os, re, shutil, subprocess, sys
from pathlib import Path
import numpy as np
import gemmi

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
REPO = Path("$NUCLEO_REPO")
sys.path.insert(0, str(HERE))
from g4_metrics import g4_report, DetectorError          # noqa: E402

PHENIX = "$PHENIX_HOME/bin/phenix.clashscore"
MAMBA = "eval \"$(mamba shell hook --shell bash)\" && mamba activate"


def phenix_clashscore(pdb):
    if not os.path.exists(PHENIX):
        return None
    r = subprocess.run([PHENIX, str(pdb)], capture_output=True, text=True, timeout=600)
    m = re.findall(r"clashscore\s*=\s*([0-9.]+)", r.stdout)
    return float(m[-1]) if m else None


def ost_stereo(pdbs):
    """Return {basename: (bad_bonds, bad_angles, clashes)}; runs in the nucleo_ost env."""
    if not pdbs:
        return {}
    script = HERE / "ost_stereochem.py"
    cmd = f'{MAMBA} nucleo_ost && python3 {script} ' + " ".join(f'"{p}"' for p in pdbs)
    r = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=1800)
    out = {}
    for line in r.stdout.splitlines():
        parts = line.strip().split("\t")
        if len(parts) == 4 and parts[0] != "file":
            try:
                out[parts[0]] = (int(parts[1]), int(parts[2]), int(parts[3]))
            except ValueError:
                out[parts[0]] = (None, None, None)
    if not out:
        print(f"[warn] OST produced nothing. stderr={r.stderr[-400:]}")
    return out


def five_prime_min_contact(pdb):
    """Min distance from res-1 {P,OP1,OP2} to any heavy atom EXCLUDING res 1's own
    P/OP1/OP2/OP3/O5'/C5'. Healthy >= 3.8 A."""
    st = gemmi.read_structure(str(pdb))
    st.setup_entities()
    ch = st[0][0]
    r1 = ch[0]
    grp = {"P", "OP1", "OP2"}
    excl = {"P", "OP1", "OP2", "OP3", "O5'", "C5'"}
    src = [a for a in r1 if a.name in grp]
    if not src:
        return None
    best = 1e9
    for ri, res in enumerate(ch):
        for a in res:
            if a.element.name == "H":
                continue
            if ri == 0 and a.name in excl:
                continue
            for s in src:
                d = s.pos.dist(a.pos)
                best = min(best, d)
    return None if best > 1e8 else float(best)


def rmsd_heavy(a, b):
    sa, sb = gemmi.read_structure(str(a)), gemmi.read_structure(str(b))
    pa, pb = [], []
    for ra, rb in zip(sa[0][0], sb[0][0]):
        for at in ra:
            if at.element.name == "H":
                continue
            m = rb.find_atom(at.name, "*")
            if m is not None:
                pa.append([at.pos.x, at.pos.y, at.pos.z]); pb.append([m.pos.x, m.pos.y, m.pos.z])
    if not pa:
        return None
    return float(np.sqrt(((np.array(pa) - np.array(pb)) ** 2).sum(axis=1).mean()))


def run_openmm(inp: Path, outdir: Path, iters: int, k: float = 0.0):
    outdir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(REPO / "scripts/run_openmm_variant.py"),
           "--input-dir", str(inp.parent), "--input-glob", inp.name,
           "--out-dir", str(outdir), "--variant", "openmm_only",
           "--model-family", "v1", "--openmm-iter", str(iters), "--openmm-k", str(k)]
    subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    p = outdir / (inp.stem + ".openmm.pdb")
    return p if p.exists() else None


def measure(pdb: Path, raw: Path | None):
    row = {"file": str(pdb), "name": pdb.name}
    try:
        rep = g4_report(str(pdb))
        row.update(n_tetrads=rep["n_tetrads"], hoogsteen=rep["hoogsteen_total"],
                   tetrads=";".join(rep["tetrads"]),
                   areas=";".join(map(str, rep["tetrad_area"])),
                   rises=";".join(map(str, rep.get("rise", []))),
                   n_inverted_ribose=rep["n_inverted_ribose"],
                   inverted=";".join(map(str, rep["inverted_ribose"])),
                   n_syn=rep["n_syn"])
        row["area3"] = rep["tetrad_area"][-1] if rep["tetrad_area"] else None
    except DetectorError as e:
        row["detector_error"] = str(e)[:150]
    row["clashscore"] = phenix_clashscore(pdb)
    row["five_p_min"] = five_prime_min_contact(pdb)
    row["rmsd_to_raw"] = 0.0 if raw is None else rmsd_heavy(raw, pdb)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--picks", nargs="+", required=True, help="raw pick PDBs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", default="20,100,500,2000")
    ap.add_argument("--clash-target", type=float, default=2.0)
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rawdir = out / "raw"; rawdir.mkdir(exist_ok=True)
    rows, per_pick = [], {}

    for src in [Path(p) for p in a.picks]:
        raw = rawdir / src.name
        shutil.copy(src, raw)
        variants = {"raw": raw}
        for it in [int(x) for x in a.iters.split(",")]:
            p = run_openmm(raw, out / f"iter{it}", it)
            if p:
                variants[f"iter{it}"] = p
        recs = []
        for vname, vp in variants.items():
            r = measure(vp, None if vname == "raw" else raw)
            r["pick"] = src.stem; r["variant"] = vname
            recs.append(r); rows.append(r)
        per_pick[src.stem] = recs
        print(f"  {src.stem}: " + "  ".join(
            f"{r['variant']}=cs{r.get('clashscore')}/hb{r.get('hoogsteen')}/a3{r.get('area3')}"
            for r in recs))

    # OST in one batch
    allp = [r["file"] for r in rows]
    stereo = ost_stereo(allp)
    for r in rows:
        bb, ba, cl = stereo.get(os.path.basename(r["file"]), (None, None, None))
        r["ost_bad_bonds"], r["ost_bad_angles"], r["ost_clashes"] = bb, ba, cl

    # ---- per-pick arbitration
    choices = []
    for pick, recs in per_pick.items():
        rawr = next(r for r in recs if r["variant"] == "raw")
        ok = []
        for r in recs:
            if r.get("detector_error"):
                continue
            if r.get("ost_bad_bonds") or r.get("ost_bad_angles"):
                continue
            if r.get("n_inverted_ribose"):
                continue
            if r.get("n_tetrads", 0) < rawr.get("n_tetrads", 0):
                continue
            if r.get("hoogsteen", 0) < rawr.get("hoogsteen", 0):
                continue
            ok.append(r)
        clean = [r for r in ok if (r.get("clashscore") is not None
                                   and r["clashscore"] <= a.clash_target)]
        pool = clean or ok or recs
        raw_a3 = rawr.get("area3") or 0.0

        def key(r):
            infl = abs((r.get("area3") or raw_a3) - raw_a3)
            return (infl, r.get("clashscore") if r.get("clashscore") is not None else 1e9)
        best = min(pool, key=key)
        choices.append(dict(pick=pick, chosen=best["variant"], file=best["file"],
                            clashscore=best.get("clashscore"),
                            hoogsteen=best.get("hoogsteen"), area3=best.get("area3"),
                            raw_area3=raw_a3, raw_clashscore=rawr.get("clashscore"),
                            rmsd_to_raw=best.get("rmsd_to_raw"),
                            n_clean_variants=len(clean)))
        print(f"  -> {pick}: CHOSE {best['variant']} "
              f"(cs {rawr.get('clashscore')} -> {best.get('clashscore')}, "
              f"area3 {raw_a3} -> {best.get('area3')})")

    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(out / "qc_table.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, delimiter="\t", restval="")
        w.writeheader(); w.writerows(rows)
    (out / "arbitration.json").write_text(json.dumps(choices, indent=2))
    print(f"\nwrote {out/'qc_table.tsv'} and {out/'arbitration.json'}")


if __name__ == "__main__":
    main()
