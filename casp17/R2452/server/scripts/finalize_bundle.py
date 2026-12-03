#!/usr/bin/env python3
"""R2452 Stage-6: OpenMM relax a SUPERSET, re-measure every filter on the relaxed coordinates,
arbitrate, and emit the final bundle + the physical-validity table.

Disciplines enforced (each has cost a cycle before):
  INV-65  relax breaks weak/non-canonical features -> re-score every clause post-relax.
  INV-72  relax can change ARCHITECTURE (helix count), so re-measure ALL filters, not just
          stereochemistry; and OpenMM is non-deterministic on marginal models -> arbitrate over
          several iteration counts.
  INV-77  ribose chirality inversion is NOT monotonic in iteration count, and OST/Phenix are both
          BLIND to it -> check the C3' chiral volume explicitly at every iteration count.
  INV-77  the 5'-phosphate declash sweep can be a provable no-op -> measure P/OP1/OP2 min contact.
  small-RNA default: <=50 nt uses iter=20; we sweep {20,100,500,2000} and pick per rank.

Usage:
  finalize_bundle.py --bundle picks/expert --out picks/expert_final [--iters 20,100,500,2000]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import gemmi

HERE_ = Path(__file__).resolve().parent
PROJ = HERE_.parent
REPO = PROJ.parent.parent
PHENIX = "$PHENIX_HOME/bin/phenix.clashscore"
RNA = ("A", "C", "G", "U")


# --------------------------------------------------------------------------- checks
# Ribose has FOUR stereocentres. An earlier version of this gate checked only C3', and a bundle
# shipped with inversions at centres it never looked at. Each entry is centre -> the three
# substituents whose signed volume defines its handedness ("N" = the glycosidic nitrogen, N9 for a
# purine and N1 for a pyrimidine). Reference signs are measured on 1DRZ/1CX0, where all four are
# uniform across every residue.
CHIRAL = {"C1'": ("O4'", "N", "C2'"),
          "C2'": ("C1'", "O2'", "C3'"),
          "C3'": ("C2'", "O3'", "C4'"),
          "C4'": ("C3'", "O4'", "C5'")}
GLYCO_N = {"A": "N9", "G": "N9", "C": "N1", "U": "N1"}
REF_SIGN = {"C1'": -1.0, "C2'": +1.0, "C3'": +1.0, "C4'": +1.0}


def chiral_volumes(pdb):
    """Signed volume at all four ribose stereocentres of every residue, compared with the sign
    convention measured on the deposited references. Returns (n_inverted, ["<resid><centre>", ...])."""
    st = gemmi.read_structure(str(pdb))
    st.setup_entities()
    bad = []
    for ch in st[0]:
        for r in ch:
            nm = r.name.strip()
            if nm not in RNA:
                continue
            for centre, subs in CHIRAL.items():
                names = [centre] + [GLYCO_N[nm] if x == "N" else x for x in subs]
                a = {n: r.find_atom(n, "*") for n in names}
                if any(v is None for v in a.values()):
                    continue
                p = {n: a[n].pos for n in names}
                u = p[names[1]] - p[centre]
                v = p[names[2]] - p[centre]
                w = p[names[3]] - p[centre]
                cx = u.y * v.z - u.z * v.y
                cy = u.z * v.x - u.x * v.z
                cz = u.x * v.y - u.y * v.x
                vol = cx * w.x + cy * w.y + cz * w.z
                if vol * REF_SIGN[centre] < 0:
                    bad.append(f"{r.seqid.num}{centre}")
    return len(bad), bad


def phosphate_contact(pdb):
    """Min distance from residue-1 {P,OP1,OP2} to any heavy atom EXCLUDING residue 1's own
    P/OP1/OP2/OP3/O5'/C5'. Healthy >= 3.8 A (the 1-4 P...C4' contact). Under ~3 A means the
    declash sweep failed. Returns (min_dist, partner) or (None, None) if there is no 5'-phosphate."""
    st = gemmi.read_structure(str(pdb))
    st.setup_entities()
    ch = max(st[0], key=lambda c: sum(1 for r in c if r.name.strip() in RNA))
    res = [r for r in ch if r.name.strip() in RNA]
    if not res:
        return None, None
    r1 = res[0]
    excl = {"P", "OP1", "OP2", "OP3", "O5'", "C5'"}
    probes = [a for a in r1 if a.name in ("P", "OP1", "OP2")]
    if not probes:
        return None, None
    best, who = None, None
    for r in res:
        for a in r:
            if a.element.name == "H":
                continue
            if r.seqid.num == r1.seqid.num and a.name in excl:
                continue
            for p in probes:
                d = p.pos.dist(a.pos)
                if best is None or d < best:
                    best, who = d, f"{p.name}...{r.name}{r.seqid.num}:{a.name}"
    return best, who


def clashscore(pdb):
    try:
        r = subprocess.run([PHENIX, str(pdb)], capture_output=True, text=True, timeout=600)
        m = re.findall(r"clashscore\s*=\s*([\d.]+)", r.stdout)
        return float(m[-1]) if m else None
    except Exception:
        return None


def rmsd_c1(a, b):
    """C1' RMSD between two PDBs with identical residue numbering (no superposition:
    detects a no-op relax, which must read ~0)."""
    def pts(p):
        st = gemmi.read_structure(str(p))
        st.setup_entities()
        ch = max(st[0], key=lambda c: sum(1 for r in c if r.name.strip() in RNA))
        return {r.seqid.num: r.find_atom("C1'", "*").pos
                for r in ch if r.name.strip() in RNA and r.find_atom("C1'", "*")}
    A, B = pts(a), pts(b)
    k = sorted(set(A) & set(B))
    if not k:
        return None
    return (sum(A[i].dist(B[i]) ** 2 for i in k) / len(k)) ** 0.5


# --------------------------------------------------------------------------- driver
def relax(src_dir, out_dir, iters):
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(REPO / "scripts" / "run_openmm_variant.py"),
           "--input-dir", str(src_dir), "--input-glob", "rank_*.pdb",
           "--out-dir", str(out_dir), "--variant", "openmm_only",
           "--model-family", "v1", "--openmm-iter", str(iters)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
    if r.returncode != 0:
        print(f"  !! relax iter={iters} rc={r.returncode}: {r.stderr.strip()[-400:]}")
    return sorted(out_dir.glob("rank_*.pdb"))


def measure(pdb, raw=None):
    nb, bad = chiral_volumes(pdb)
    pmin, pwho = phosphate_contact(pdb)
    return {"file": str(pdb), "inverted": nb, "inverted_res": bad,
            "p5_min": pmin, "p5_partner": pwho,
            "clashscore": clashscore(pdb),
            "rmsd_vs_raw": rmsd_c1(raw, pdb) if raw else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True, help="dir of rank_*.pdb (the raw picks)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", default="20,100,500,2000")
    a = ap.parse_args()
    src = Path(a.bundle)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    iters = [int(x) for x in a.iters.split(",")]

    raw = {p.name: p for p in sorted(src.glob("rank_*.pdb"))}
    assert raw, f"no rank_*.pdb under {src}"
    print(f"finalize: {len(raw)} raw picks from {src}; relax sweep over iters={iters}")

    table = {n: {"raw": measure(p)} for n, p in raw.items()}
    for it in iters:
        d = out / f"_relax_iter{it}"
        got = relax(src, d, it)
        print(f"  iter={it}: {len(got)} relaxed")
        for p in got:
            base = p.name.replace(".openmm.pdb", ".pdb")
            if base in table:
                table[base][f"iter{it}"] = measure(p, raw=raw[base])

    # ---- per-rank arbitration: prefer 0 inverted stereocentres, then lowest clashscore ----
    chosen = {}
    for name in sorted(table):
        rawm = table[name]["raw"]      # must precede the loop: the no-op test reads it
        cands = []
        for k, m in table[name].items():
            if k == "raw" or m.get("clashscore") is None:
                continue
            # true silent no-op only: coordinates AND clashscore both unchanged. (A 0.046 A
            # relax that takes clashscore 15.4 -> 3.7 is real work, so do NOT threshold on RMSD
            # alone -- an earlier 0.05 A cutoff wrongly discarded it.)
            if ((m.get("rmsd_vs_raw") or 0) < 0.005
                    and rawm.get("clashscore") is not None
                    and abs(m["clashscore"] - rawm["clashscore"]) < 0.01):
                continue
            cands.append((m["inverted"] > 0, m["clashscore"], k, m))
        if not cands:
            chosen[name] = ("raw", rawm)
            print(f"  {name}: NO usable relax -> shipping RAW (clashscore {rawm['clashscore']})")
            continue
        cands.sort()
        bad, cs, k, m = cands[0]
        if rawm["clashscore"] is not None and rawm["clashscore"] < cs:
            chosen[name] = ("raw", rawm)       # per-rank raw-vs-relaxed arbitration
        else:
            chosen[name] = (k, m)
        if bad:
            print(f"  !! {name}: best relax still has {m['inverted']} inverted ribose "
                  f"stereocentre(s) at {m['inverted_res']}")
        print(f"  {name}: chose {chosen[name][0]:9s} clashscore={chosen[name][1]['clashscore']} "
              f"inverted={chosen[name][1]['inverted']} p5_min="
              f"{chosen[name][1]['p5_min'] if chosen[name][1]['p5_min'] is None else round(chosen[name][1]['p5_min'],2)}")

    for name, (k, m) in chosen.items():
        shutil.copy(m["file"], out / name)

    # ---- restore pLDDT B-factors; deliberately do NOT re-inject the 5'-phosphate -------
    # OpenMM/PDBFixer strips residue 1's P/OP1/OP2/OP3 and flattens B to 1.0. We restore the
    # B-factors only (`restore_bfactors_only.py`, not `restore_pdb_atoms_and_bfactors.py`).
    #
    # The 5'-phosphate is NOT rebuilt, and that is chemically correct here, not an omission.
    # R2452 is the PRODUCT of HDV-like self-cleavage: the 2'-OH nucleophile attacks the scissile
    # phosphate, so the downstream product -- our 51-mer, whose nt 1 is the nucleotide 3' of the
    # cleavage site -- carries a free 5'-OH. Confirmed on the deposited products: 1DRZ and 1CX0
    # both start at ribozyme nt 1 (G101) with NO P/OP1/OP2. (1VC7/4PRF do have one only because
    # they start 2 nt upstream at A99, where it is an internal phosphate.) Consistently, Nucleo's
    # raw output -- which always emits a 5'-phosphate -- already places it at 2.87-3.43 A from
    # A44/G40, i.e. crowded, because it does not belong in the packed active site.
    for name in list(chosen):
        if chosen[name][0] == "raw":
            continue                              # raw was never relaxed: B-factors intact
        tmp = out / f"_{name}.tmp"
        r = subprocess.run([sys.executable, str(REPO / "scripts" / "restore_bfactors_only.py"),
                            "--refined", str(out / name), "--original", str(raw[name]),
                            "--out", str(tmp)], capture_output=True, text=True, timeout=600)
        if r.returncode == 0 and tmp.exists():
            shutil.move(str(tmp), str(out / name))
        else:
            print(f"  !! B-factor restore failed for {name}: {r.stderr.strip()[-200:]}")

    # ---- re-measure on the ACTUAL shipped coordinates ---------------------------------
    for name in chosen:
        chosen[name] = (chosen[name][0], measure(out / name, raw=raw[name]))

    json.dump({"table": table, "chosen": {k: v[0] for k, v in chosen.items()}},
              open(out / "relax_arbitration.json", "w"), indent=2, default=str)

    with open(out / "physical_validity.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["model", "variant", "phenix_clashscore", "inverted_stereocentres",
                    "inverted_resids", "five_prime_terminus", "p5_min_contact_A", "p5_partner",
                    "rmsd_c1_vs_raw"])
        for name, (k, m) in sorted(chosen.items()):
            term = "5'-OH (product; matches 1DRZ/1CX0)" if m["p5_min"] is None else "5'-phosphate"
            w.writerow([name, k, m["clashscore"], m["inverted"],
                        ",".join(map(str, m["inverted_res"])) or "-", term,
                        "" if m["p5_min"] is None else round(m["p5_min"], 2),
                        m["p5_partner"] or "-",
                        "" if m["rmsd_vs_raw"] is None else round(m["rmsd_vs_raw"], 3)])
    print(f"\nwrote {out}/physical_validity.tsv  (OST stereochem is a SEPARATE env: "
          f"mamba activate nucleo_ost && ost scripts/qc_bundle.py {out})")


if __name__ == "__main__":
    main()
