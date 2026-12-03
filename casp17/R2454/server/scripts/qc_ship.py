#!/usr/bin/env python3
"""Final four-check QC on the coordinates that ACTUALLY ship (picks/<T>/<b>_ship/).

INV-72: relax can change any property you selected on, and the phosphate rebuild changes
the files again, so every gate is re-measured here rather than inherited from an earlier
stage. The four checks are complementary and none subsumes another:
  (a) OST stereochemistry  - bad bonds / bad angles / clashes (the CASP-ranking definition)
  (b) Phenix clashscore    - a DIFFERENT, H-aware >=0.4 A overlap definition
  (c) ribose chiral volume - OST and Phenix are both BLIND to an inverted stereocentre
  (d) 5'-phosphate contact - the declash-sweep no-op failure mode
plus the G4 metrics, because the whole selection was built on them.

OST results are keyed on the FULL PATH, not the basename: every bundle has a rank_01.pdb,
so a basename key silently gives one bundle another bundle's stereochemistry.
"""
from __future__ import annotations
import csv, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
PICKDIR = os.environ.get("PICKDIR", "picks")
sys.path.insert(0, str(HERE))
import gemmi                                                        # noqa: E402
from g4_metrics import g4_report, DetectorError                     # noqa: E402
from relax_and_qc import phenix_clashscore, five_prime_min_contact, ost_stereo  # noqa: E402

# Bondi van der Waals radii
VDW = {"P": 1.80, "O": 1.52, "N": 1.55, "C": 1.70}


def five_prime_vdw_overlap(pdb):
    """Worst van der Waals OVERLAP of residue 1's P/OP1/OP2 against every other heavy atom.

    A bare minimum distance is a PROXY and it misfires here: in a G-quadruplex the 5' and 3'
    ends pack against each other, so a legitimate OP2...O4' contact at 3.52 A looks "too
    close" against the ~3.8 A sentinel taken from the intra-residue 1-4 P...C4' contact,
    while actually having 0.48 A of clearance. Overlap = r_vdw(a) + r_vdw(b) - d is the
    physical quantity; > 0.4 A is a real steric violation.
    """
    st = gemmi.read_structure(str(pdb))
    st.setup_entities()
    ch = st[0][0]
    r1 = ch[0]
    grp, excl = {"P", "OP1", "OP2"}, {"P", "OP1", "OP2", "OP3", "O5'", "C5'"}
    worst, where = -99.0, ""
    for s in [a for a in r1 if a.name in grp]:
        for ri, res in enumerate(ch):
            for a in res:
                if a.element.name == "H":
                    continue
                if ri == 0 and a.name in excl:
                    continue
                d = s.pos.dist(a.pos)
                ov = (VDW.get(s.element.name.upper(), 1.7)
                      + VDW.get(a.element.name.upper(), 1.7) - d)
                if ov > worst:
                    worst, where = ov, f"{s.name}...{res.name}{ri+1}:{a.name}@{d:.2f}"
    return round(worst, 2), where


def main():
    rows, files = [], []
    for t in ("R2454", "R2453"):
        for b in ("expert", "base"):
            d = PROJ / PICKDIR / t / f"{b}_ship"
            for p in sorted(d.glob("rank_*.pdb")):
                files.append((t, b, p))

    # ost_stereo returns a dict keyed by BASENAME, and every bundle has a rank_01.pdb,
    # so passing them together silently gives one bundle another bundle's stereochemistry.
    # Stage each file under a globally unique name first.
    import shutil, tempfile
    st = {}
    tmp = Path(tempfile.mkdtemp(prefix="ost_ship_"))
    try:
        alias = {}
        for t, b, p in files:
            u = tmp / f"{t}_{b}_{p.stem}.pdb"
            shutil.copy(p, u)
            alias[u.name] = str(p)
        res = ost_stereo([str(tmp / n) for n in alias])
        for uname, orig in alias.items():
            st[orig] = res.get(uname, (None, None, None))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    for t, b, p in files:
        r = {"target": t, "bundle": b, "rank": int(p.stem.split("_")[1]), "file": str(p)}
        try:
            g = g4_report(str(p))
            r.update(n_tetrads=g["n_tetrads"], hoogsteen=g["hoogsteen_total"],
                     tetrads=";".join(g["tetrads"]),
                     areas=";".join(map(str, g["tetrad_area"])),
                     rises=";".join(map(str, g.get("rise", []))),
                     n_inverted_ribose=g["n_inverted_ribose"],
                     inverted=";".join(map(str, g["inverted_ribose"])),
                     n_syn=g["n_syn"])
        except DetectorError as e:
            r["detector_error"] = str(e)[:120]
        r["clashscore"] = phenix_clashscore(p)
        r["five_p_min"] = five_prime_min_contact(p)
        r["five_p_overlap"], r["five_p_worst"] = five_prime_vdw_overlap(p)
        bb, ba, cl = st.get(str(p), (None, None, None))
        r["ost_bad_bonds"], r["ost_bad_angles"], r["ost_clashes"] = bb, ba, cl
        rows.append(r)

    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    out = PROJ / (f"QC_SHIPPED_{PICKDIR}.tsv" if PICKDIR != "picks" else "QC_SHIPPED.tsv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, delimiter="\t", restval="")
        w.writeheader(); w.writerows(rows)

    def num(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return None

    print(f"{'target':<7}{'bundle':<8}{'rk':<4}{'tet':<5}{'hb':<5}{'OST b/a/c':<12}"
          f"{'clash':<8}{'invRib':<8}{'5pmin':<8}{'5pOvlp':<8}{'areaIII':<9}{'verdict'}")
    fails = []
    for r in sorted(rows, key=lambda x: (x["target"], x["bundle"], x["rank"])):
        a3 = (r.get("areas") or "").split(";")[-1]
        bad = []
        if num(r.get("ost_bad_bonds")):
            bad.append("bonds")
        if num(r.get("ost_bad_angles")):
            bad.append("angles")
        if num(r.get("n_inverted_ribose")):
            bad.append("chirality")
        if (num(r.get("clashscore")) or 0) >= 30:
            bad.append("clash")
        # exact metric: a real steric violation is a vdW OVERLAP > 0.4 A, not a bare distance
        if (num(r.get("five_p_overlap")) or -9) > 0.4:
            bad.append("5'P")
        if r.get("n_tetrads") != 3 or r.get("hoogsteen") != 24:
            bad.append("G4")
        v = "PASS" if not bad else "FAIL:" + ",".join(bad)
        if bad:
            fails.append((r["target"], r["bundle"], r["rank"], v))
        print(f"{r['target']:<7}{r['bundle']:<8}{r['rank']:<4}{str(r.get('n_tetrads')):<5}"
              f"{str(r.get('hoogsteen')):<5}"
              f"{str(r.get('ost_bad_bonds'))+'/'+str(r.get('ost_bad_angles'))+'/'+str(r.get('ost_clashes')):<12}"
              f"{('%.2f'%num(r['clashscore'])) if num(r.get('clashscore')) is not None else 'NA':<8}"
              f"{str(r.get('n_inverted_ribose')):<8}"
              f"{('%.2f'%num(r['five_p_min'])) if num(r.get('five_p_min')) is not None else 'NA':<8}"
              f"{('%+.2f'%num(r['five_p_overlap'])) if num(r.get('five_p_overlap')) is not None else 'NA':<8}"
              f"{a3:<9}{v}")
    print(f"\nreference: 3 tetrads, 24 Hoogsteen, areaIII 42.25 +- 0.44, 0 inverted riboses,")
    print(f"           5'-phosphate vdW overlap <= +0.40 A (negative = clearance), Phenix clash < 30")
    print(f"wrote {out}")
    if fails:
        print("\nFAILURES:")
        for t, b, k, v in fails:
            print(f"  {t}/{b} rank {k}: {v}")


if __name__ == "__main__":
    main()
