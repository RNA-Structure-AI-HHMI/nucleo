#!/usr/bin/env python3
"""Per-model relax arbitration for the grafted bundle: sweep settings, pick the best PER MODEL.

Minimisation of a 622-residue RNP is not monotonic in its settings -- the M1435 campaign measured
a recipe that rescued one model's triple while wrecking another's RNA. Grafting sharpens that: each
model's graft introduces a different amount of junction strain (WC-pair fit residual ranged
0.30-0.90 A across these ten), so each needs a different amount of minimisation to discharge it.
Too few steps and the broken phosphodiester survives; too many and the model drifts off the
prediction the expert approved.

So sweep max_iter per model and select on a fixed, ordered rubric rather than one global setting.

Selection order (first criterion that separates wins):
  1. junctions repaired            -- all 6 phosphodiester O3'-P in 1.40-1.80 A. A 2.9 A bond is a
                                      broken backbone; nothing else matters until this is fixed.
  2. no C12.C38 impostor           -- the point raised in the feedback (C12 in the plane of a
                                      different base pair), so a variant that reintroduces it is disqualified.
  3. DSSR multiplet present        -- the triple must EXIST, not just have short distances.
  4. all four H-bonds <= 3.5 A
  5. drift <= max-drift            -- fidelity to the approved prediction; relax removes clashes and
                                      bad stereochemistry, it does not re-fold.
  6. lowest C12 tilt
"""
from __future__ import annotations
import argparse, json, re, subprocess, sys
from pathlib import Path
import numpy as np
import gemmi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, "$NUCLEO_REPO")
sys.path.insert(0, "$NUCLEO_REPO/projects/CAMPAIGN/analysis")
from runner.postprocess import _run_openmm            # noqa: E402
from dssr_cgc_pair import bases                       # noqa: E402
from coplanarity import coplanarity                   # noqa: E402

DSSR = "x3dna-dssr"
KCAL = 418.4
PIN = ["B:12", "C:37", "C:8"]
GRAFT = {("B", 12), ("C", 37), ("C", 8)}


def junctions(f: Path):
    st = gemmi.read_structure(str(f)); st.setup_entities()
    m = {(c.name, r.seqid.num): r for c in st[0] for r in c}
    vals = []
    for ch, ri in sorted(GRAFT):
        for nb in (ri - 1, ri + 1):
            lo, hi = (m.get((ch, ri)), m.get((ch, nb))) if nb == ri + 1 else (m.get((ch, nb)), m.get((ch, ri)))
            if not lo or not hi:
                continue
            try:
                vals.append([x for x in lo if x.name == "O3'"][0].pos.dist(
                    [x for x in hi if x.name == "P"][0].pos))
            except IndexError:
                pass
    bad = sum(1 for v in vals if v > 1.80 or v < 1.40)
    return bad, (max(vals) if vals else float("nan"))


def dssr(f: Path):
    o = subprocess.run([DSSR, f"--input={f.resolve()}", "--more"],
                       capture_output=True, text=True, timeout=300).stdout
    return (1 if re.search(r"B\.C12.*C\.C8.*C\.G37|B\.C12.*C\.G37.*C\.C8", o) else 0,
            1 if re.search(r"B\.C12 +C\.C38|C\.C38 +B\.C12", o) else 0)


def heavy(p: Path):
    o = {}
    for ln in open(p):
        if ln.startswith("ATOM"):
            o[(ln[21], int(ln[22:26]), ln[12:16].strip())] = (
                float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
    return o


def drift(a: Path, b: Path):
    u, v = heavy(a), heavy(b)
    k = sorted(set(u) & set(v))
    if not k:
        return None
    return float(np.sqrt(((np.array([u[i] for i in k]) - np.array([v[i] for i in k])) ** 2).sum(1).mean()))


def assess(src: Path, out: Path):
    nbad, jmax = junctions(out)
    mult, imp = dssr(out)
    r = bases(str(out))

    def d(k1, a1, k2, a2):
        try:
            return float(np.linalg.norm(np.array(r[k1]["atoms"][a1]) - np.array(r[k2]["atoms"][a2])))
        except KeyError:
            return float("nan")
    hb = [d(("B", 12), "N3", ("C", 37), "N7"), d(("B", 12), "N4", ("C", 37), "O6"),
          d(("C", 8), "N3", ("C", 37), "N1"), d(("C", 8), "N4", ("C", 37), "O6")]
    cp = coplanarity(str(out))
    return dict(junc_bad=nbad, junc_max=round(jmax, 2), mult=mult, impostor=imp,
                all4=bool(max(hb) <= 3.5), tilt=cp["plane_ang"], drift=drift(src, out))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--picks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--iters", type=int, nargs="+", default=[50, 100, 200, 400])
    ap.add_argument("--k-pin", type=float, default=400.0)
    ap.add_argument("--max-drift", type=float, default=0.60)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    work = a.out / "_variants"; work.mkdir(exist_ok=True)
    report = []
    for src in sorted(a.picks.glob("*.pdb")):
        cands = []
        for it in a.iters:
            dst = work / f"{src.stem}__it{it}.pdb"
            ok, err = _run_openmm(src, dst, k_rest=0.0, max_iter=it,
                                  restrain_atoms=PIN, k_atoms=a.k_pin * KCAL)
            if not ok or not dst.exists():
                print(f"    {src.stem} it={it}: FAILED ({err})"); continue
            m = assess(src, dst); m["iter"] = it; m["path"] = str(dst); cands.append(m)
            print(f"    {src.stem} it={it:4d}: junc {m['junc_bad']}bad/{m['junc_max']:.2f}  "
                  f"imp {m['impostor']}  mult {m['mult']}  all4 {int(m['all4'])}  "
                  f"tilt {m['tilt']:.1f}d  drift {m['drift']:.3f}")
        if not cands:
            print(f"  {src.stem}: NO VIABLE VARIANT"); continue
        best = sorted(cands, key=lambda m: (m["junc_bad"], m["impostor"], -m["mult"],
                                            not m["all4"], m["drift"] > a.max_drift, m["tilt"]))[0]
        Path(best["path"]).replace(a.out / src.name)
        best["model"] = src.name; report.append(best)
        print(f"  -> {src.stem}: CHOSE it={best['iter']}  "
              f"junc {best['junc_bad']}bad  imp {best['impostor']}  tilt {best['tilt']:.1f}d  "
              f"drift {best['drift']:.3f}\n")
    (a.out / "arbitration.json").write_text(json.dumps(report, indent=2, default=str))
    ok = [r for r in report if r["junc_bad"] == 0 and r["impostor"] == 0 and r["mult"] == 1
          and r["all4"] and r["drift"] <= a.max_drift]
    print(f"clean on every criterion: {len(ok)}/{len(report)}")
    for r in report:
        if r not in ok:
            why = []
            if r["junc_bad"]: why.append(f"{r['junc_bad']} broken junctions")
            if r["impostor"]: why.append("C38 impostor")
            if not r["mult"]: why.append("no multiplet")
            if not r["all4"]: why.append("H-bond >3.5")
            if r["drift"] > a.max_drift: why.append(f"drift {r['drift']:.2f}")
            print(f"  🚨 {r['model']}: {', '.join(why)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
