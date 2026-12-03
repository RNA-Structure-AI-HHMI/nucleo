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

"""bundle_qc: validity checks on the exact files of a bundle, one TSV row per model (PLAYBOOK QC-01, QC-02, QC-03).

Each check sees defects the others cannot, so all run on every model:

  ost_*          OST bad bonds / bad angles / clashes on heavy atoms (`$NUCLEO_OST`, default arguments only: a
                 positional link-data argument lands in stereo_data and returns wrong counts). The only check
                 that sees a relax-inflated base ring. OST skips ligands missing from its compound library.
  clashscore     Phenix clashscore (`source $NUCLEO_PHENIX_ENV`). Required < --clashscore-max.
  chir_inverted  ribose stereocentres C1', C2', C3', C4' with the wrong hand: chiral volume
                 v = (a-X) x (b-X) . (c-X) against the sign measured on experimental residues (the same table
                 as runner/_postprocess_openmm_worker.py). OST and Phenix clashscore are both blind to it.
  p5_clearance   per nucleotide chain, the closest heavy atom to residue 1's P / OP1 / OP2 / OP3 that is not
                 in that phosphate or residue 1's O5' / C5' (A), where the phosphate is present. Healthy is >= ~3.8;
                 below --p5-min fails. A missing 5'-phosphate (the relaxed 5'-OH) is listed, not failed: only a
                 CASP file needs it, and casp_format_check.py checks that.
  planarity_max  largest out-of-plane deviation over each base's FULL base (ring + exocyclic atoms), least-squares
                 plane (A). A warning only (--planarity-max): it matters where a pairing or stacking claim rests on it.
  lig_clashes    ligand-polymer heavy-atom overlaps > 0.4 A, polar N/O pairs only below 2.2 A (ligand_site_clash.py);
                 NA without a ligand.

`fail` lists the hard checks a model fails, `warn` the planarity warning; each `*_detail` column localises the
violations to chain:residue:atom (QC-06). Exit status 1 when any model fails.

Run in an env with gemmi and numpy (e.g. $NUCLEO_INFER_ENV) after `set -a; . ./.env; set +a`:
  python scripts/relax_qc/bundle_qc.py relaxed/ --glob 'rank_*.pdb' --out qc.tsv
  python scripts/relax_qc/bundle_qc.py a.pdb b.pdb --ligand TOY --out qc.tsv
One model per file (only the first MODEL is read).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent if "__file__" in globals() else None  # `ost` runs the file without __file__

# centre: (a, b, c, sign); "N*" = N9 for purines, else N1. Same table as runner/_postprocess_openmm_worker.py.
RIBOSE_CENTRES = {
    "C1'": ("O4'", "C2'", "N*", 1.0),
    "C2'": ("C1'", "C3'", "O2'", -1.0),
    "C3'": ("C2'", "C4'", "O3'", -1.0),
    "C4'": ("C3'", "O4'", "C5'", 1.0),
}
_PUR = ["N9", "C8", "N7", "C5", "C6", "N1", "C2", "N3", "C4"]
_PYR = ["N1", "C2", "N3", "C4", "C5", "C6"]
FULL_BASE = {
    "A": _PUR + ["N6"],
    "G": _PUR + ["O6", "N2"],
    "C": _PYR + ["O2", "N4"],
    "U": _PYR + ["O2", "O4"],
    "DA": _PUR + ["N6"],
    "DG": _PUR + ["O6", "N2"],
    "DC": _PYR + ["O2", "N4"],
    "DT": _PYR + ["O2", "O4", "C7"],
}
PHOS = ("P", "OP1", "OP2", "OP3")

COLUMNS = [
    "model",
    "n_nt",
    "ost_bad_bonds",
    "ost_bad_angles",
    "ost_clashes",
    "ost_detail",
    "clashscore",
    "phenix_detail",
    "chir_inverted",
    "chir_detail",
    "p5_clearance",
    "p5_detail",
    "planarity_max",
    "planarity_n_over",
    "planarity_detail",
    "lig_clashes",
    "lig_worst_overlap",
    "lig_detail",
    "fail",
    "warn",
]


def need_env(name):
    v = os.environ.get(name)
    if not v:
        sys.exit(f"{name} is not set; load your .env (set -a; . ./.env; set +a)")
    return v


# OST -------------------------------------------------------------------------------------------------------------


def _ost_worker(paths, out_json):
    """Runs inside `ost`: write {path: {bonds, angles, clashes, detail}}."""
    from ost import io, mol
    from ost.mol.alg import stereochemistry as S

    def lab(a):
        r = a.GetResidue()
        return f"{r.GetChain().GetName()}:{r.GetNumber().GetNum()}:{r.GetName()}:{a.GetName()}"

    res = {}
    for p in paths:
        ent = io.LoadMMCIF(p) if p.endswith((".cif", ".mmcif")) else io.LoadPDB(p)
        ent = mol.CreateEntityFromView(ent.Select("ele!=H and ele!=D"), True)
        bb, ba, cl = S.GetBadBonds(ent), S.GetBadAngles(ent), S.GetClashes(ent)
        det = (
            [f"bond {lab(b.a1)}-{b.a2.GetName()} {b.length:.2f}/{b.exp_length:.2f}" for b in bb]
            + [f"angle {lab(x.a2)} {x.angle:.0f}/{x.exp_angle:.0f}" for x in ba]
            + [f"clash {lab(c.a1)}-{lab(c.a2)} {c.dist:.2f}" for c in cl]
        )
        res[p] = {"bonds": len(bb), "angles": len(ba), "clashes": len(cl), "detail": det}
    Path(out_json).write_text(json.dumps(res))


def run_ost(paths):
    """-> {path: {bonds, angles, clashes, detail}} from one `$NUCLEO_OST` call."""
    ost = need_env("NUCLEO_OST")
    paths = [str(Path(p).resolve()) for p in paths]
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "ost.json"
        r = subprocess.run(
            [ost, str(HERE / "bundle_qc.py"), "--ost-worker", out, *paths], capture_output=True, text=True
        )
        if r.returncode != 0 or not out.exists():
            sys.exit(f"OST failed (rc {r.returncode}):\n{r.stderr[-2000:]}")
        return json.loads(out.read_text())


# Phenix ----------------------------------------------------------------------------------------------------------


def run_phenix(path):
    """-> (clashscore, [(overlap, label_a, label_b)]) from phenix.clashscore json=True verbose=True."""
    env = need_env("NUCLEO_PHENIX_ENV")
    path = str(Path(path).resolve())
    cmd = f'source "{env}" >/dev/null 2>&1 && phenix.clashscore model="{path}" json=True verbose=True'
    with tempfile.TemporaryDirectory() as td:
        r = subprocess.run(["bash", "-c", cmd], cwd=td, capture_output=True, text=True)
    t = r.stdout
    i = t.find('"validation_type"')
    if i < 0:
        return None, [f"phenix failed: {(r.stderr or t)[-300:].strip()}"]
    d = json.loads(t[t.rfind("{", 0, i) : t.rfind("}") + 1])
    score = next(iter(d["summary_results"].values()))["clashscore"]

    def lab(c, p=""):
        return ":".join(str(c[p + k]).strip() for k in ("chain_id", "resseq", "resname", "name"))

    seen, pairs = set(), []
    for c in d["flat_results"]:
        a, b = lab(c), lab(c, "target_")
        if frozenset((a, b)) not in seen:
            seen.add(frozenset((a, b)))
            pairs.append((-float(c["overlap"]), a, b))
    return float(score), sorted(pairs, reverse=True)


# Geometry (gemmi) ------------------------------------------------------------------------------------------------


def _nucleotides(st):
    import gemmi

    for chain in st[0]:
        nts = [r for r in chain if (t := gemmi.find_tabulated_residue(r.name)) is not None and t.is_nucleic_acid()]
        if nts:
            yield chain, nts


def _xyz(res):
    import numpy as np

    return {a.name: np.array([a.pos.x, a.pos.y, a.pos.z]) for a in res if a.element.name not in ("H", "D")}


def chirality(st):
    """(nucleotides checked, inverted ribose centres as CHAIN:NUM:RES:ATOM labels) for one structure."""
    import numpy as np

    bad, n = [], 0
    for chain, nts in _nucleotides(st):
        for r in nts:
            x = _xyz(r)
            n += 1
            for centre, (a, b, c, sgn) in RIBOSE_CENTRES.items():
                c = ("N9" if "N9" in x else "N1") if c == "N*" else c
                if not all(k in x for k in (centre, a, b, c)):
                    continue
                X = x[centre]
                v = float(np.dot(np.cross(x[a] - X, x[b] - X), x[c] - X))
                if sgn * v <= 0:
                    bad.append(f"{chain.name}:{r.seqid.num}:{r.name}:{centre} v={v:+.2f}")
    return n, bad


def p5_clearance(st):
    """-> (min clearance over chains or None, details, missing chains)."""
    import numpy as np

    heavy = [
        (
            (chain.name, str(r.seqid)),
            a.name,
            np.array([a.pos.x, a.pos.y, a.pos.z]),
            f"{chain.name}:{r.seqid.num}:{r.name}:{a.name}",
        )
        for chain in st[0]
        for r in chain
        for a in r
        if a.element.name not in ("H", "D")
    ]
    worst, det, missing = None, [], []
    for chain, nts in _nucleotides(st):
        r1 = nts[0]
        phos = [(a.name, np.array([a.pos.x, a.pos.y, a.pos.z])) for a in r1 if a.name in PHOS]
        if not any(n == "P" for n, _ in phos):
            missing.append(f"{chain.name}:{r1.seqid.num}:{r1.name} no 5'-P")
            continue
        key = (chain.name, str(r1.seqid))
        others = [h for h in heavy if not (h[0] == key and h[1] in PHOS + ("O5'", "C5'"))]
        oxyz = np.array([h[2] for h in others])
        best = (1e9, "")
        for name, p in phos:
            d = np.linalg.norm(oxyz - p, axis=1)
            j = int(d.argmin())
            if d[j] < best[0]:
                best = (float(d[j]), f"{chain.name}:{r1.seqid.num}:{name}-{others[j][3]} {d[j]:.2f}")
        det.append(best[1])
        worst = best[0] if worst is None else min(worst, best[0])
    return worst, det, missing


def planarity(st, limit):
    """(largest base-plane deviation in A, the bases above `limit`, the worst base) over the full base atoms."""
    import numpy as np

    devs = []
    for chain, nts in _nucleotides(st):
        for r in nts:
            x = _xyz(r)
            names = [n for n in FULL_BASE.get(r.name, []) if n in x]
            if len(names) < 6:
                continue
            P = np.array([x[n] for n in names])
            P = P - P.mean(axis=0)
            normal = np.linalg.svd(P)[2][-1]
            dev = np.abs(P @ normal)
            k = int(dev.argmax())
            devs.append((float(dev[k]), f"{chain.name}:{r.seqid.num}:{r.name}:{names[k]} {dev[k]:.3f}"))
    devs.sort(reverse=True)
    over = [d for d in devs if d[0] > limit]
    return (devs[0][0] if devs else 0.0), over, devs[:1]


# Driver ----------------------------------------------------------------------------------------------------------


def qc_models(paths, ligand=None, clashscore_max=30.0, p5_min=3.0, planarity_max=0.10, ligand_max=0):
    """-> list of row dicts (COLUMNS) for the given model files."""
    import gemmi

    sys.path.insert(0, str(HERE))
    import ligand_site_clash as LSC

    paths = [str(p) for p in paths]
    ost = run_ost(paths)
    rows = []
    for p in paths:
        st = gemmi.read_structure(p)
        st.setup_entities()
        o = ost[str(Path(p).resolve())]
        cs, ph = run_phenix(p)
        n_nt, chir = chirality(st)
        p5, p5det, p5miss = p5_clearance(st)
        pmax, pover, pworst = planarity(st, planarity_max)
        lig = LSC.check(p, ligand)
        has_lig = lig["n_ligand_atoms"] > 0

        fail = []
        if o["bonds"] or o["angles"] or o["clashes"]:
            fail.append("ost")
        if cs is None or cs >= clashscore_max:
            fail.append("clashscore")
        if chir:
            fail.append("chirality")
        if p5 is not None and p5 < p5_min:
            fail.append("p5")
        if has_lig and lig["n_clashes"] > ligand_max:
            fail.append("ligand_site")
        rows.append(
            {
                "model": p,
                "n_nt": n_nt,
                "ost_bad_bonds": o["bonds"],
                "ost_bad_angles": o["angles"],
                "ost_clashes": o["clashes"],
                "ost_detail": "; ".join(o["detail"][:8]) or "-",
                "clashscore": "NA" if cs is None else f"{cs:.2f}",
                "phenix_detail": (
                    ("; ".join(f"{a}-{b} {ov:.2f}" for ov, a, b in ph[:5]) or "-") if cs is not None else ph[0]
                ),
                "chir_inverted": len(chir),
                "chir_detail": "; ".join(chir[:8]) or "-",
                "p5_clearance": "NA" if p5 is None else f"{p5:.2f}",
                "p5_detail": "; ".join(p5miss + p5det) or "-",
                "planarity_max": f"{pmax:.3f}",
                "planarity_n_over": len(pover),
                "planarity_detail": "; ".join(d for _, d in (pover or pworst)[:8]) or "-",
                "lig_clashes": lig["n_clashes"] if has_lig else "NA",
                "lig_worst_overlap": f"{lig['worst_overlap']:.2f}" if has_lig else "NA",
                "lig_detail": LSC.fmt_pairs(lig["clashes"]) if has_lig else "NA",
                "fail": ",".join(fail) or "-",
                "warn": "planarity" if pover else "-",
            }
        )
    return rows


def write_tsv(rows, out):
    text = "\t".join(COLUMNS) + "\n" + "".join("\t".join(str(r[c]) for c in COLUMNS) + "\n" for r in rows)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(text)


def collect(inputs, glob):
    """The model files named by `inputs`: files as given, directories expanded with `glob`; stops when none."""
    files = []
    for x in inputs:
        p = Path(x)
        if p.is_dir():
            files += sorted(p.glob(glob))
        elif p.is_file():
            files.append(p)
        else:
            sys.exit(f"not found: {x}")
    if not files:
        sys.exit("no model files found")
    return files


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--ost-worker":
        _ost_worker(sys.argv[3:], sys.argv[2])
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="model files and/or directories")
    ap.add_argument("--glob", default="*.pdb", help="file pattern inside a directory (default *.pdb)")
    ap.add_argument("--out", required=True, help="qc.tsv path")
    ap.add_argument("--ligand", nargs="*", default=None, help="ligand residue names (default: all non-polymer)")
    ap.add_argument("--clashscore-max", type=float, default=30.0)
    ap.add_argument("--p5-min", type=float, default=3.0, help="5'-phosphate clearance floor (A)")
    ap.add_argument("--planarity-max", type=float, default=0.10, help="full-base out-of-plane warning (A)")
    ap.add_argument("--ligand-max", type=int, default=0, help="ligand-site clashes allowed")
    a = ap.parse_args()

    rows = qc_models(collect(a.inputs, a.glob), a.ligand, a.clashscore_max, a.p5_min, a.planarity_max, a.ligand_max)
    write_tsv(rows, a.out)
    for r in rows:
        print(
            f"{Path(r['model']).name:<28} ost {r['ost_bad_bonds']}/{r['ost_bad_angles']}/{r['ost_clashes']}"
            f"  clash {r['clashscore']:>6}  chir {r['chir_inverted']}  p5 {r['p5_clearance']}"
            f"  plan {r['planarity_max']}  lig {r['lig_clashes']}  fail {r['fail']}  warn {r['warn']}"
        )
    n_fail = sum(r["fail"] != "-" for r in rows)
    print(f"wrote {a.out}: {len(rows)} models, {n_fail} failing")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
