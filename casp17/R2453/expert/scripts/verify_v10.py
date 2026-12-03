#!/usr/bin/env python3
"""Per-slot hypothesis verification for the v10 bundle.

Each slot exists to embody ONE structural hypothesis. This script measures what the
coordinates actually contain and checks it against that slot's claim, one criterion at a
time. A criterion is PASS only if the measurement matches exactly -- an approximate or
partial match is FAIL, not "close enough".

Measured per slot:
  sequence, register (+ runner-up margin), per-layer CLOSURE (4-cycle of donor->acceptor
  H-bonds, not a raw contact count), per-layer HB count, tetrad planarity (plane RMS + max
  tilt), syn guanines with chi, strict C2'-endo [144,180) and broad South [126,198) with
  ring AMPLITUDE (a sub-20 deg nu_max ring is degenerate and its P is meaningless), loop
  South count, backbone breaks, ribose chirality, B-factor non-uniformity, clashscore.

Usage: python scripts/verify_v10.py --bundle R2453_bundle_v10
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import gemmi

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "scripts"))
from g4_metrics import chi_and_pucker, _xyz, _torsion            # noqa: E402
from closure import closes                                       # noqa: E402
from audit_bundle import REGISTERS, hb_layer, is_syn, pucker_class  # noqa: E402
from final_bundle_table import breaks, clashscore, LOOPS_C2      # noqa: E402

SEQ = "GGGCCAUGGGAUGGGGUCUGGG"
ALL_G = [1, 2, 3, 8, 9, 10, 13, 14, 15, 16, 20, 21, 22]
RING = ["N9", "C8", "N7", "C5", "C4", "N3", "C2", "N1", "C6"]
POL = ["N1", "N2", "N3", "N7", "O6"]
# reference envelope over the 60 NMR frames of 7Q6L/7Q48/7QA2
PLANE_RMS_MAX, TILT_MAX = 0.33, 21.0


def amplitude(res):
    """nu_max in degrees. Canonical furanose 35-45; below ~20 the ring is degenerate."""
    s = [_xyz(res, n) for n in ("C1'", "C2'", "C3'", "C4'", "O4'")]
    if any(x is None for x in s):
        return None
    c1, c2, c3, c4, o4 = s
    nu = [_torsion(c4, o4, c1, c2), _torsion(o4, c1, c2, c3), _torsion(c1, c2, c3, c4),
          _torsion(c2, c3, c4, o4), _torsion(c3, c4, o4, c1)]
    num = (nu[4] + nu[1]) - (nu[3] + nu[0])
    den = 2.0 * nu[2] * (np.sin(np.radians(36.0)) + np.sin(np.radians(72.0)))
    P = np.arctan2(num, den)
    return abs(float(nu[2] / np.cos(P))) if abs(np.cos(P)) > 1e-6 else None


def base_atoms(res):
    return {a.name.strip(): np.array([a.pos.x, a.pos.y, a.pos.z]) for a in res
            if a.name.strip() in POL}


def planarity(ch, tet):
    """RMS of the 4 base rings from their common best-fit plane, and max per-base tilt."""
    pts, norms = [], []
    for r in tet:
        p = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in ch[r - 1]
                      if a.name.strip() in RING])
        if len(p) < 6:
            return None, None
        pts.append(p)
        c = p.mean(0)
        norms.append(np.linalg.svd(p - c)[2][2])
    allp = np.vstack(pts)
    c = allp.mean(0)
    n = np.linalg.svd(allp - c)[2][2]
    rms = float(np.sqrt((((allp - c) @ n) ** 2).mean()))
    tilt = max(float(np.degrees(np.arccos(min(1.0, abs(float(np.dot(n, m)))))))
               for m in norms)
    return round(rms, 3), round(tilt, 1)


def measure(f):
    st = gemmi.read_structure(str(f)); st.setup_entities(); ch = st[0][0]
    seq = "".join(gemmi.find_tabulated_residue(r.name).one_letter_code.upper() for r in ch)
    P = {r.seqid.num: chi_and_pucker(r)[:2] for r in ch}
    A = {r.seqid.num: amplitude(r) for r in ch}

    scores = sorted(((sum(hb_layer(ch, t) for t in tets), nm)
                     for nm, tets in REGISTERS.items()), reverse=True)
    hb, reg = scores[0]
    tets = REGISTERS[reg]
    core = [r for t in tets for r in t]
    lay = []
    for t in tets:
        bases = {r: base_atoms(ch[r - 1]) for r in t}
        lay.append(dict(tet="+".join(map(str, t)), closed=bool(closes(bases)),
                        hb=hb_layer(ch, t), plane=planarity(ch, t)))
    bs = [a.b_iso for r in ch for a in r]
    return dict(
        file=str(f), seq_ok=(seq == SEQ), seq=seq,
        reg=reg, hb=hb, runner=scores[1][1], runner_hb=scores[1][0],
        layers=lay, n_closed=sum(1 for l in lay if l["closed"]),
        core=core, spare=[g for g in ALL_G if g not in core],
        syn={f"G{r}": round(P[r][0], 1) for r in core if is_syn(P[r][0])},
        syn_noncore={f"{seq[r-1]}{r}": round(P[r][0], 1) for r in range(1, 23)
                     if r not in core and P[r][0] is not None and is_syn(P[r][0])},
        strict={f"G{r}": round(P[r][1], 1) for r in core
                if P[r][1] is not None and 144 <= P[r][1] < 180},
        broad={f"G{r}": round(P[r][1], 1) for r in core
               if P[r][1] is not None and 126 <= P[r][1] < 198},
        pucker_class={f"G{r}": pucker_class(P[r][1]) for r in core},
        low_amp={f"G{r}": round(A[r], 1) for r in core if A[r] is not None and A[r] < 20},
        amp_min=round(min(v for v in A.values() if v is not None), 1),
        loopS=sum(1 for r in LOOPS_C2 if P.get(r, (None, None))[1] is not None
                  and 126 <= P[r][1] < 198),
        breaks=breaks(ch), b_uniform=(len(set(bs)) < 2),
        b_range=[round(min(bs), 2), round(max(bs), 2)],
        clashscore=clashscore(f),
    )


# ---- per-slot hypothesis criteria ---------------------------------------------------
def checks(name, m):
    """(label, ok, detail) for the hypothesis this slot claims."""
    out = [("sequence == R2453 target", m["seq_ok"], m["seq"]),
           ("all 3 tetrad layers CLOSED (4-cycle)", m["n_closed"] == 3,
            f"{m['n_closed']}/3  " + " ".join(f"{l['tet']}:{'closed' if l['closed'] else 'OPEN'}({l['hb']}/8)" for l in m["layers"])),
           ("tetrad planarity within reference envelope",
            all(l["plane"][0] is not None and l["plane"][0] <= PLANE_RMS_MAX
                and l["plane"][1] <= TILT_MAX for l in m["layers"]),
            " ".join(f"{l['tet']}:rms{l['plane'][0]}/tilt{l['plane'][1]}" for l in m["layers"])),
           ("no backbone breaks", m["breaks"] == 0, str(m["breaks"])),
           ("no degenerate (nu_max<20) ribose in the core", not m["low_amp"],
            f"min nu_max {m['amp_min']} deg" + (f"  LOW: {m['low_amp']}" if m["low_amp"] else "")),
           ("B-factors carry real pLDDT (not uniform)", not m["b_uniform"], str(m["b_range"])),
           ("clashscore <= 5", isinstance(m["clashscore"], float) and m["clashscore"] <= 5.0,
            str(m["clashscore"]))]

    if name.startswith("slot1"):   # conformation 1: the wild-type-like fold
        out += [("register A", m["reg"] == "A", f"{m['reg']} {m['hb']}/24 vs {m['runner']} {m['runner_hb']}/24"),
                ("ZERO syn guanines in the core", not m["syn"], str(m["syn"] or "none")),
                ("exactly ONE core C2'-endo, and it is G10",
                 list(m["strict"]) == ["G10"], str(m["strict"])),
                ("loops predominantly South (>=7/9)", m["loopS"] >= 7, f"{m['loopS']}/9")]
    elif name.startswith("slot2"):  # conformation 2: syn G16 in the C15 register
        out += [("register C15 (G15 bulged out)", m["reg"] == "C15",
                 f"{m['reg']} {m['hb']}/24 vs {m['runner']} {m['runner_hb']}/24"),
                ("G15 is the spare residue", m["spare"] == [15], str(m["spare"])),
                ("exactly one syn guanine, and it is G16",
                 list(m["syn"]) == ["G16"], str(m["syn"])),
                ("its tetrad (3+10+16+22) closes",
                 any(l["tet"] == "3+10+16+22" and l["closed"] for l in m["layers"]),
                 " ".join(f"{l['tet']}:{l['closed']}" for l in m["layers"]))]
    elif name.startswith("slot3"):  # alternate register: C14
        out += [("register C14 (G14 everted)", m["reg"] == "C14",
                 f"{m['reg']} {m['hb']}/24 vs {m['runner']} {m['runner_hb']}/24"),
                ("G14 is the spare residue", m["spare"] == [14], str(m["spare"])),
                ("no syn guanines in the core", not m["syn"], str(m["syn"] or "none")),
                (">=2 core C2'-endo", len(m["strict"]) >= 2, str(m["strict"]))]
    elif name.startswith("slot4"):  # South-rich core, all anti
        out += [("register A", m["reg"] == "A", f"{m['reg']} {m['hb']}/24 vs {m['runner']} {m['runner_hb']}/24"),
                ("no syn guanines in the core", not m["syn"], str(m["syn"] or "none")),
                (">=6 core guanines STRICT C2'-endo", len(m["strict"]) >= 6,
                 f"{len(m['strict'])}: {m['strict']}")]
    elif name.startswith("slot5"):  # full syn tetrad hedge
        out += [("register A", m["reg"] == "A", f"{m['reg']} {m['hb']}/24 vs {m['runner']} {m['runner_hb']}/24"),
                ("a WHOLE tetrad layer is syn (all 4 guanines)",
                 any(all(f"G{r}" in m["syn"] for r in t) for t in REGISTERS[m["reg"]]),
                 str(m["syn"]))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--files", nargs="*")
    a = ap.parse_args()
    files = ([Path(x) for x in a.files] if a.files
             else sorted((PROJ / a.bundle).glob("slot*.pdb")))
    allm, nfail = {}, 0
    for f in files:
        m = measure(f)
        allm[f.stem] = m
        print(f"\n=== {f.stem}")
        print(f"  register {m['reg']} {m['hb']}/24 (runner-up {m['runner']} {m['runner_hb']}/24)"
              f"  spare {m['spare']}")
        print(f"  syn core {m['syn'] or 'none'}   syn non-core {m['syn_noncore'] or 'none'}")
        print(f"  strict C2'-endo {m['strict']}")
        print(f"  broad South     {m['broad']}")
        for l in m["layers"]:
            print(f"  layer {l['tet']:<12} {'CLOSED' if l['closed'] else 'OPEN  '} "
                  f"hb {l['hb']}/8  planeRMS {l['plane'][0]} tilt {l['plane'][1]}")
        for lab, ok, det in checks(f.stem, m):
            if not ok:
                nfail += 1
            print(f"    [{'PASS' if ok else 'FAIL'}] {lab:<48} {det}")
    print("\n" + "=" * 78)
    print("ALL SLOTS PASS EVERY CRITERION" if nfail == 0
          else f"{nfail} FAILED CRITERION(S) -- do not ship until resolved")
    json.dump(allm, open(PROJ / a.bundle / "verify_v10.json", "w")
              if not a.files else open("/dev/null", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
