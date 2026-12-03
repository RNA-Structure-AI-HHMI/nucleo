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

"""build_pool: fleet_predict.py output -> pool.tsv, one row per prediction, for score_pool.py and select_picks.py.

Walks <OUTPUT_DIR>/<member>/<target>/seed_*/predictions/<target>_seed_<S>_sample_<N>.pdb for every member of the
fleet spec the run used. Files stay in place: pdb_path is the runner's own PDB, with its summary JSON beside it,
which is where selection reads confidence. Each row carries every field of that summary JSON (per-chain arrays as
JSON strings), member / msa / tpl from the spec, and tpl_fed (whether the member's input in <OUTPUT_DIR>/_inputs
carried templates: fleet_predict turns templates off when every CSV is blank). member and pred_id use the selector's
spelling of a known cell id (selection.canonical_member: spec id itt_contact -> ITT_contact). Pooled top-N
directories are never walked. An optional arm (e.g. an MSA-off spec copy run into its own OUTPUT_DIR) is one more --run.

Exits 1 when a spec member has no predictions, a member's seed x sample grid is incomplete or differs between members
(or from --seeds x --n-sample), a PDB has no summary JSON, a CIF has no PDB, a pred_id repeats, or a pick in
<OUTPUT_DIR>/<target>/fleet_top_*/manifest.tsv is not in the pool.

Usage:
  python build_pool.py --run fleet_specs/nucleo_casp_fleet.yaml $RUN/pool/fleet \
      [--run $RUN/specs/nucleo_casp_fleet_msaoff.yaml $RUN/pool/fleet_msaoff] \
      [--target 9OBM] [--seeds 101,102,103 --n-sample 5] --out $RUN/pool/pool.tsv
"""

from __future__ import annotations
import argparse, csv, json, os, re, sys
from pathlib import Path

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from selection import canonical_member

HEAD = ["pred_id", "target", "msa", "member", "seed", "sample", "tpl", "tpl_fed"]
CONF_FIRST = ["plddt", "ptm", "iptm", "gpde", "ranking_score", "has_clash", "disorder", "num_recycles"]


def spec_members(spec_path):
    """The members of a fleet spec as dicts: spec id, the selector's member name, MSA and template on / off."""
    data = yaml.safe_load(Path(spec_path).read_text())
    ckpts = data.get("checkpoints") or []
    if not ckpts:
        sys.exit(f"ERROR {spec_path}: no checkpoints")
    members = [
        {
            "id": str(c["id"]),
            "member": canonical_member(str(c["id"])),
            "msa": "on" if c["use_msa"] else "off",
            "tpl": "on" if c["use_template"] else "off",
        }
        for c in ckpts
    ]
    for m in members:
        if m["member"] != m["id"]:
            print(f"  note: spec member {m['id']} written as {m['member']} (the selector's spelling)")
    return members


def find_target(out_dir, member_ids):
    """The one target directory name under the member directories (a dir holding seed_* dirs)."""
    names = {
        d.name
        for m in member_ids
        if (out_dir / m).is_dir()
        for d in (out_dir / m).iterdir()
        if d.is_dir() and any(d.glob("seed_*"))
    }
    if len(names) != 1:
        sys.exit(f"ERROR {out_dir}: found targets {sorted(names) or 'none'}; pass --target")
    return names.pop()


def tpl_fed(out_dir, member):
    vj = out_dir / "_inputs" / f"{member}.json"
    if not vj.exists():
        return ""
    cond = json.loads(vj.read_text())[0].get("conditioning") or {}
    return "on" if (cond.get("template_csv_files") or cond.get("template_cif")) else "off"


def member_rows(out_dir, target, m, errors):
    """One pool row per prediction of member `m` for `target`: paths, seed, sample and the summary-confidence
    fields. Problems are appended to `errors`.
    """
    pred_dir_glob = f"{m['id']}/{target}/seed_*/predictions"
    rx = re.compile(rf"^{re.escape(target)}_seed_(\d+)_sample_(\d+)\.(pdb|cif)$")
    rows, cifs = [], set()
    fed = tpl_fed(out_dir, m["id"])
    for pdir in sorted(out_dir.glob(pred_dir_glob)):
        for f in sorted(pdir.iterdir()):
            mt = rx.match(f.name)
            if not mt:
                continue
            seed, sample, ext = mt.groups()
            if ext == "cif":
                cifs.add(f.with_suffix(".pdb"))
                continue
            sj = f.with_name(f"{target}_seed_{seed}_summary_confidence_sample_{sample}.json")
            if not sj.exists():
                errors.append(f"{f}: no summary JSON beside it")
                continue
            conf = json.loads(sj.read_text())
            row = {
                "pred_id": f"{m['member']}|s{seed}|n{sample}",
                "target": target,
                "msa": m["msa"],
                "member": m["member"],
                "seed": seed,
                "sample": sample,
                "tpl": m["tpl"],
                "tpl_fed": fed,
            }
            for k, v in conf.items():
                row[k] = json.dumps(v) if isinstance(v, (list, dict)) else int(v) if isinstance(v, bool) else v
            row["pdb_path"], row["summary_path"] = str(f.resolve()), str(sj.resolve())
            rows.append(row)
    no_pdb = sorted(c for c in cifs if not c.exists())
    if no_pdb:
        errors.append(
            f"{m['id']}: {len(no_pdb)} CIFs without a PDB (first {no_pdb[0].with_suffix('.cif')}); "
            "convert them with gemmi before pooling"
        )
    if fed and fed != m["tpl"]:
        print(f"  note: {m['id']} spec tpl={m['tpl']} but its input had tpl={fed}")
    return rows


def check_grid(rows_by_member, seeds, n_sample, errors):
    """Check that every member has each (seed, sample) of the grid; a gap is appended to `errors`."""
    grids = {}
    for mid, rows in rows_by_member.items():
        got = {(int(r["seed"]), int(r["sample"])) for r in rows}
        if not got:
            errors.append(f"{mid}: no predictions")
            continue
        s_seen, n_seen = {s for s, _ in got}, {n for _, n in got}
        want = {(s, n) for s in (seeds or s_seen) for n in (range(n_sample) if n_sample else n_seen)}
        if got != want:
            miss = sorted(want - got)
            errors.append(
                f"{mid}: {len(got)} predictions, expected {len(want)} (missing {miss[:5]}"
                f"{' ...' if len(miss) > 5 else ''}{'; extra ' + str(sorted(got - want)[:5]) if got - want else ''})"
            )
        grids[mid] = len(got)
    if len(set(grids.values())) > 1:
        errors.append(f"members differ in prediction count: {grids}")
    return grids


def check_manifests(out_dir, target, pool_by_path, errors):
    """Check that every pick of the fleet's own top-N manifests is a pool row of the same member."""
    mans = sorted(out_dir.glob(f"{target}/fleet_top_*_by_*/manifest.tsv"))
    if not mans:
        print(f"  {out_dir}: no fleet_top_*/manifest.tsv (run with --no_pool?)")
    for man in mans:
        picks = list(csv.DictReader(open(man), delimiter="\t"))
        bad = []
        for p in picks:
            path = p.get("pdb") or str(Path(p["cif"]).with_suffix(".pdb"))
            row = pool_by_path.get(str(Path(path).resolve()))
            if row is None or row["member"] != canonical_member(p["ckpt_id"]):
                bad.append(path)
        if bad:
            errors.append(f"{man}: {len(bad)} of {len(picks)} picks not in the pool (first {bad[0]})")
        else:
            print(f"  {man.parent.name}: all {len(picks)} picks in the pool")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--run",
        nargs=2,
        action="append",
        required=True,
        metavar=("SPEC", "OUTPUT_DIR"),
        help="fleet spec YAML and the OUTPUT_DIR fleet_predict.py wrote with it; repeat per arm",
    )
    ap.add_argument("--target", help="target name (the input JSON's name); default: the one found")
    ap.add_argument("--seeds", help="comma-separated seeds every member must have (default: as found)")
    ap.add_argument("--n-sample", type=int, help="samples per seed every member must have (default: as found)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    seeds = {int(s) for s in args.seeds.split(",")} if args.seeds else None

    rows, errors, rows_by_member = [], [], {}
    for spec, od in args.run:
        out_dir = Path(od)
        if not out_dir.is_dir():
            sys.exit(f"ERROR {out_dir}: not a directory")
        members = spec_members(spec)
        target = args.target or find_target(out_dir, [m["id"] for m in members])
        run_rows = []
        for m in members:
            if m["member"] in rows_by_member:
                errors.append(f"member id {m['member']} appears in two runs")
            mr = member_rows(out_dir, target, m, errors)
            rows_by_member[m["member"]] = mr
            run_rows += mr
            err = out_dir / m["id"] / "ERR"
            if err.is_dir() and any(err.iterdir()):
                print(f"  {m['id']}: ERR/ holds {', '.join(sorted(p.name for p in err.iterdir())[:5])}: read it")
        check_manifests(out_dir, target, {r["pdb_path"]: r for r in run_rows}, errors)
        rows += run_rows
    grids = check_grid(rows_by_member, seeds, args.n_sample, errors)
    ids = [r["pred_id"] for r in rows]
    if len(set(ids)) != len(ids):
        errors.append(f"{len(ids) - len(set(ids))} duplicate pred_ids")
    if errors:
        sys.exit("ERROR\n  " + "\n  ".join(errors))

    conf_cols = [c for c in CONF_FIRST if any(c in r for r in rows)]
    for r in rows:
        conf_cols += [k for k in r if k not in HEAD and k not in conf_cols and k not in ("pdb_path", "summary_path")]
    cols = HEAD + conf_cols + ["pdb_path", "summary_path"]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}: {len(rows)} rows, {len(grids)} members x {next(iter(grids.values()))} predictions")


if __name__ == "__main__":
    main()
