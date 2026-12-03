#!/usr/bin/env python3
"""Per-nucleobase planarity -- the check neither Phenix nor OST performs.

Phenix clashscore counts steric overlaps only. OST stereochemistry checks bond lengths and bond
angles, but NOT improper dihedrals or planarity groups, so a warped base ring passes both while
being chemically impossible: an aromatic nucleobase is planar.

🚨 FULL BASE, ring PLUS exocyclic substituents. A ring-only metric is the documented shortcut
that in June 2026 produced an overstated "v2 fixed planarity on 4/5" claim which the exact
full-base metric reversed. Exocyclic atoms (O6/N2, N6, O2/N4, O2/O4) are conjugated and coplanar
with the ring; they are also the atoms that actually swing out when a base is distorted, so
excluding them hides exactly the defect being looked for.

🚨 NO INVENTED CUTOFF. The pass/fail envelope is measured from the reference structures on the
same metric -- 60 NMR frames of 7Q6L/7Q48/7QA2 plus the 10 models of 8Q4O -- not chosen.

Reported per base: RMS and MAX deviation of the full base from its own best-fit plane, and the
deviation of C1' from that plane (the glycosidic carbon should lie close to it; a large value
means the base is tilted off its sugar attachment rather than internally warped).

Usage: python scripts/base_planarity.py --reference     # establish the envelope
       python scripts/base_planarity.py --files R2453_bundle_v11/slot*.pdb
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import gemmi

PROJ = Path(__file__).resolve().parent.parent
# ring + exocyclic, per base
BASE_ATOMS = {
    "G": ["N9", "C8", "N7", "C5", "C6", "N1", "C2", "N3", "C4", "O6", "N2"],
    "A": ["N9", "C8", "N7", "C5", "C6", "N1", "C2", "N3", "C4", "N6"],
    "C": ["N1", "C2", "N3", "C4", "C5", "C6", "O2", "N4"],
    "U": ["N1", "C2", "N3", "C4", "C5", "C6", "O2", "O4"],
}


def planarity(res):
    """(rms, maxdev, c1p_dev, n_atoms) of the full base about its own best-fit plane."""
    nm = res.name.strip().upper()
    names = BASE_ATOMS.get(nm)
    if names is None:
        return None
    d = {a.name.strip(): np.array([a.pos.x, a.pos.y, a.pos.z]) for a in res}
    pts = np.array([d[n] for n in names if n in d])
    if len(pts) < len(names):
        return None
    c = pts.mean(0)
    n = np.linalg.svd(pts - c)[2][2]
    dev = (pts - c) @ n
    c1 = abs(float((d["C1'"] - c) @ n)) if "C1'" in d else None
    return float(np.sqrt((dev ** 2).mean())), float(np.abs(dev).max()), c1, len(pts)


def scan(paths, label):
    rows = []
    for p in paths:
        st = gemmi.read_structure(str(p)); st.setup_entities()
        for mi, m in enumerate(st, 1):
            for r in m[0]:
                v = planarity(r)
                if v:
                    rows.append((p.name, mi, r.seqid.num, r.name.strip(), *v))
    rms = np.array([r[4] for r in rows]); mx = np.array([r[5] for r in rows])
    print(f"\n{label}: {len(rows)} bases over {len(paths)} file(s)")
    print(f"  full-base RMS from plane   mean {rms.mean():.4f}  p95 {np.percentile(rms,95):.4f}  "
          f"MAX {rms.max():.4f} A")
    print(f"  full-base MAX atom dev     mean {mx.mean():.4f}  p95 {np.percentile(mx,95):.4f}  "
          f"MAX {mx.max():.4f} A")
    return rows, rms, mx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="*")
    ap.add_argument("--reference", action="store_true")
    a = ap.parse_args()

    ref_rms = ref_mx = None
    if a.reference or a.files:
        refs = sorted((PROJ / "templates/cif").glob("*.cif"))
        extra = Path("$SCRATCH_DIR/8q4o.cif")
        if extra.exists():
            refs = refs + [extra]
        _, ref_rms, ref_mx = scan(refs, "REFERENCE (deposited NMR ensembles)")
        env_rms, env_mx = ref_rms.max(), ref_mx.max()
        print(f"  -> envelope from the references: RMS <= {env_rms:.4f}, MAX atom dev <= {env_mx:.4f} A")

    if not a.files:
        return
    rows, rms, mx = scan([Path(f) for f in a.files], "BUNDLE")
    bad = [r for r in rows if r[4] > env_rms or r[5] > env_mx]
    print(f"\n  bases outside the reference envelope: {len(bad)} of {len(rows)}")
    for r in sorted(rows, key=lambda x: -x[4])[:8]:
        flag = "  <-- OUTSIDE" if (r[4] > env_rms or r[5] > env_mx) else ""
        print(f"    worst: {r[0]:<38} {r[3]}{r[2]:<3} RMS {r[4]:.4f}  max {r[5]:.4f}  "
              f"C1' {r[6]:.3f}{flag}")


if __name__ == "__main__":
    main()
