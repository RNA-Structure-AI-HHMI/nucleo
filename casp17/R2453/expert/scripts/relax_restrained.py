#!/usr/bin/env python3
"""Hoogsteen-restrained relax: clear the clashes WITHOUT inflating the tetrad.

The unrestrained sweep buys clashscore 0 but pays real tetrad geometry. Measured on the
shipped R2454 EXPERT picks: 3'-outer tetrad area 44.7 -> 49.2 and 44.9 -> 51.2 A^2 on two
of five ranks, against a reference of 42.25 +- 0.44 A^2 over 60 NMR frames. Since the
tetrad's compactness is the class-defining feature of this fold, that is a bad trade if it
can be avoided.

Remedy (INV-65 / the M1435 protonated-triple fix): FLAT-BOTTOM distance restraints on the
24 cyclic Hoogsteen bonds -- free inside the window, harmonic outside -- so the minimiser
may relieve loop clashes but may not pull the tetrad apart. A flat bottom rather than a
hard pin, because predictions are sometimes over-tight and pinning would lock that in.

Window is taken from the references, not invented: N1...O6 and N2...N7 across all 60 NMR
frames. Restraints are emitted for the register the MODEL actually has, read from DSSR,
so a register-B or bulged model is restrained on its own tetrads.
"""
from __future__ import annotations
import argparse, csv, json, subprocess, sys
from pathlib import Path
import numpy as np
import gemmi

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
REPO = Path("$NUCLEO_REPO")
sys.path.insert(0, str(HERE))
from g4_metrics import g4_report, hoogsteen_hbonds, DetectorError      # noqa: E402
from relax_and_qc import phenix_clashscore, five_prime_min_contact, rmsd_heavy  # noqa: E402


def reference_window():
    """Min/max of the 24 Hoogsteen donor-acceptor distances over all 60 reference frames."""
    ds = []
    for cif in sorted((PROJ / "templates/cif").glob("*.cif")):
        st = gemmi.read_structure(str(cif)); st.setup_entities()
        for m in st:
            ch = m[0]
            for t in [(1, 9, 13, 20), (2, 10, 14, 21), (3, 11, 15, 22)]:
                n, md, cyc = hoogsteen_hbonds(ch, t)
                if cyc is None:
                    continue
                for k in range(4):
                    i, j = cyc[k], cyc[(k + 1) % 4]
                    for a, b in (("N1", "O6"), ("N2", "N7")):
                        pa = ch[i - 1].find_atom(a, "*")
                        pb = ch[j - 1].find_atom(b, "*")
                        if pa and pb:
                            ds.append(pa.pos.dist(pb.pos))
    ds = np.array(ds)
    return float(ds.min()), float(ds.max()), float(ds.mean()), float(ds.std()), len(ds)


def pairs_for_model(pdb):
    """Emit --restrain-pair specs for the tetrads the MODEL actually forms."""
    rep = g4_report(str(pdb))
    st = gemmi.read_structure(str(pdb)); st.setup_entities()
    ch = st[0][0]
    specs = []
    for t in rep["tetrads"]:
        ids = tuple(int(x) for x in t.split("+"))
        n, md, cyc = hoogsteen_hbonds(ch, ids)
        if cyc is None:
            continue
        for k in range(4):
            i, j = cyc[k], cyc[(k + 1) % 4]
            specs.append((i, "N1", j, "O6"))
            specs.append((i, "N2", j, "N7"))
    return specs, rep


def run(inp: Path, outdir: Path, iters: int, specs, lo, hi, k_pair=100000.0):
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / (inp.stem + ".openmm.pdb")
    cmd = [sys.executable, str(REPO / "runner/_postprocess_openmm_worker.py"),
           "--input", str(inp), "--output", str(out), "--k", "0.0", "--iter", str(iters)]
    for (i, a, j, b) in specs:
        cmd += ["--restrain-pair", f"A:{i}:{a}-A:{j}:{b}:{lo:.2f}:{hi:.2f}"]
    cmd += ["--k-pair", str(k_pair)]
    r = subprocess.run(["bash", "-lc",
                        'eval "$(mamba shell hook --shell bash)" && mamba activate nucleo_openmm && '
                        + " ".join(f'"{c}"' if " " in c else c for c in cmd)],
                       capture_output=True, text=True, timeout=1800)
    return (out if out.exists() else None), r.stdout + r.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--picks", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", default="100,500,2000")
    a = ap.parse_args()

    lo_m, hi_m, mean, sd, n = reference_window()
    lo, hi = round(mean - 2 * sd, 2), round(mean + 2 * sd, 2)
    print(f"reference Hoogsteen distances over {n} measurements: "
          f"mean {mean:.2f} sd {sd:.2f} range {lo_m:.2f}-{hi_m:.2f}")
    print(f"flat-bottom window used: {lo:.2f} - {hi:.2f} A (mean +- 2sd)")

    out = PROJ / a.out
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in [Path(x) for x in a.picks]:
        try:
            specs, rep0 = pairs_for_model(p)
        except DetectorError as e:
            print(f"  {p.name}: detector error {e}"); continue
        raw_a3 = rep0["tetrad_area"][-1] if rep0["tetrad_area"] else None
        raw_cs = phenix_clashscore(p)
        print(f"\n  {p.name}: {len(specs)} restraints, raw clash {raw_cs}, raw areaIII {raw_a3}")
        for it in [int(x) for x in a.iters.split(",")]:
            prod, log = run(p, out / f"restr_iter{it}", it, specs, lo, hi)
            if prod is None:
                print(f"    iter{it}: FAILED  {log[-300:]}")
                continue
            try:
                rep = g4_report(str(prod))
            except DetectorError as e:
                print(f"    iter{it}: detector error"); continue
            cs = phenix_clashscore(prod)
            a3 = rep["tetrad_area"][-1] if rep["tetrad_area"] else None
            rows.append(dict(pick=p.stem, variant=f"restr_iter{it}", file=str(prod),
                             clashscore=cs, hoogsteen=rep["hoogsteen_total"],
                             n_tetrads=rep["n_tetrads"], area3=a3,
                             areas=";".join(map(str, rep["tetrad_area"])),
                             rises=";".join(map(str, rep.get("rise", []))),
                             n_inverted_ribose=rep["n_inverted_ribose"],
                             five_p_min=five_prime_min_contact(prod),
                             rmsd_to_raw=rmsd_heavy(p, prod),
                             raw_clashscore=raw_cs, raw_area3=raw_a3))
            print(f"    iter{it}: clash {raw_cs} -> {cs}   areaIII {raw_a3} -> {a3}   "
                  f"hb {rep['hoogsteen_total']}  invRib {rep['n_inverted_ribose']}")
    if rows:
        with open(out / "restrained.tsv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
            w.writeheader(); w.writerows(rows)
        print(f"\nwrote {out/'restrained.tsv'}")


if __name__ == "__main__":
    main()
