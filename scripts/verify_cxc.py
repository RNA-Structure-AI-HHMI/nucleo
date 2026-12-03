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

"""Static verification of a ChimeraX viz bundle, for scenes written where ChimeraX is not installed (the
scenes are UNEXECUTED).

Beyond syntax it makes the four checks a syntax-only verifier misses (hide-models, legend, frame,
distance): a scene can pass syntax and still fail in a reviewer's hands.

Checks, per .cxc file:
  1. VOCABULARY     - every command verb is in the proven set.
  2. FORBIDDEN      - save_scene / scene / log / rename must not appear.
  3. PATHS          - every "open <path>" resolves relative to the bundle dir.
  4. SPECS          - every residue in every #model spec exists in the file that model number
                      refers to (tracked via open order); every chain in a spec exists there too.
  5. SELF-CONTAINED - each file starts with "close session".
  6. HIDE-MODELS    - `hide <spec> models` hides the whole MODEL, not the chain, and blanks the
                      scene. Use `transparency <spec> 100 target c` instead.
  7. LEGEND         - ChimeraX does not render `#` comments, so a scene explained only in comments
                      reaches the reviewer as an unlabelled colour picture. Require a 2dlabels.
  8. FRAME          - any scene opening >1 model must matchmaker (chain-restricted) or declare the
                      pre-superposition in a comment containing PRE-SUPERPOSED (state the in-frame
                      residual there), else the models may sit in different coordinate frames.
  9. DISTANCE       - every drawn `distance` is MEASURED in the staged coordinates and must be
                      <= MAX_DISTANCE (default 3.5 A), an upper bound for a dash captioned as a contact.

Usage:  python3 verify_cxc.py [bundle_dir]      (default: the directory holding this script)
        --max-distance FLOAT                    (default 3.5)
"""

import argparse
import glob
import math
import os
import re
import sys

# Proven ChimeraX vocabulary (union of the vetted scenes). Embedded so this verifier
# is self-contained and does not depend on a project path that may move.
PROVEN_VERBS = {
    "2dlabels",
    "close",
    "color",
    "distance",
    "graphics",
    "hide",
    "lighting",
    "matchmaker",
    "nucleotides",
    "open",
    "set",
    "show",
    "style",
    "transparency",
    "view",
}
FORBIDDEN = ["save_scene", "scene", "log", "rename"]

# A proven VERB with an unproven ARGUMENT still fails at run time: `style` sets the ATOM representation
# and does not accept `cartoon` (ChimeraX: "Expected a keyword"); ribbons are `show cartoon`.
# Keys are verbs whose trailing keyword is a closed set in the vetted bundles.
PROVEN_ARGS = {
    "style": {"sphere", "ball", "stick"},
    "nucleotides": {"tube/slab", "ladder", "stubs", "fill/slab", "atoms"},
}

QUOTED = re.compile(r'"[^"]*"')
SPEC = re.compile(r"#!?(\d+)(?:-(\d+))?(?:/([A-Za-z0-9]+))?(?::([0-9,\-]+))?")
# fully-qualified atom spec: #M[/CHAIN]:RES@ATOM
ATOM_SPEC = re.compile(r"#!?(\d+)(?:/([A-Za-z0-9]+))?:(-?\d+)@([A-Za-z0-9_'*\"]+)")


def verbs_of(path):
    out = []
    for line in open(path):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        out.append(s.split()[0])
    return out


def atoms_of(path):
    """{(chain, resnum, atomname): (x, y, z)} for a .pdb or .cif model file."""
    out = {}
    if path.endswith(".pdb"):
        for line in open(path):
            if line.startswith(("ATOM", "HETATM")):
                ch = line[21].strip()
                out[(ch, int(line[22:26]), line[12:16].strip())] = (
                    float(line[30:38]),
                    float(line[38:46]),
                    float(line[46:54]),
                )
        return out
    cols, rows, inloop = [], [], False
    for line in open(path):
        s = line.strip()
        if s.startswith("_atom_site."):
            cols.append(s.split(".")[1])
            inloop = True
            continue
        if inloop:
            if s.startswith(("#", "loop_", "_")) or not s:
                if rows:
                    break
                continue
            rows.append(s.split())
    i = {c: k for k, c in enumerate(cols)}
    for r in rows:
        name = r[i["label_atom_id"]]
        if name.startswith('"') and name.endswith('"'):
            name = name[1:-1]
        out[(r[i["auth_asym_id"]], int(r[i["auth_seq_id"]]), name)] = (
            float(r[i["Cartn_x"]]),
            float(r[i["Cartn_y"]]),
            float(r[i["Cartn_z"]]),
        )
    return out


def expand(rangestr):
    """Residue numbers from a range string such as "3-5,9" (a leading minus is a negative number)."""
    out = []
    for part in rangestr.split(","):
        if not part:
            continue
        if "-" in part.lstrip("-"):
            a, b = part.rsplit("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def lookup(atoms, chain, res, name):
    """Coordinates for an atom spec; chain may be omitted (unique-match required)."""
    name = name.strip('"')
    if chain:
        return atoms.get((chain, res, name))
    hits = [v for (c, r, n), v in atoms.items() if r == res and n == name]
    return hits[0] if len(hits) == 1 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle_dir", nargs="?", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument(
        "--max-distance",
        type=float,
        default=3.5,
        help="upper bound (A) for any drawn `distance` (default 3.5 = H-bond)",
    )
    args = ap.parse_args()
    here = os.path.abspath(args.bundle_dir)

    print("proven vocabulary (%d verbs): %s" % (len(PROVEN_VERBS), " ".join(sorted(PROVEN_VERBS))))
    print("bundle: %s   max drawn distance: %.2f A\n" % (here, args.max_distance))

    scenes = sorted(glob.glob(os.path.join(here, "*.cxc")))
    if not scenes:
        print("NO .cxc FILES FOUND in %s" % here)
        return 1

    fails = []
    for path in scenes:
        name = os.path.basename(path)
        lines = open(path).read().splitlines()
        cmds = [l.strip() for l in lines if l.strip() and not l.strip().startswith("#")]
        comments = [l.strip() for l in lines if l.strip().startswith("#")]

        # 5. self-contained
        if not cmds or cmds[0] != "close session":
            fails.append("%s: does not start with 'close session'" % name)

        # 1. vocabulary
        unknown = sorted(set(verbs_of(path)) - PROVEN_VERBS)
        if unknown:
            fails.append("%s: verbs NOT in the proven set: %s" % (name, unknown))

        # 2. forbidden
        for line in cmds:
            if line.split()[0] in FORBIDDEN:
                fails.append("%s: forbidden command in: %s" % (name, line))

        # 2b. proven ARGUMENTS for the verbs whose trailing keyword is a closed set
        for line in cmds:
            toks = line.split()
            allowed = PROVEN_ARGS.get(toks[0]) if toks else None
            if allowed and toks[-1] not in allowed:
                fails.append(
                    "%s: '%s' argument %r not in the proven set %s — in: %s"
                    % (name, toks[0], toks[-1], sorted(allowed), line)
                )

        # 3. paths + model-number tracking
        models, n = {}, 0
        for line in cmds:
            if line.startswith("open "):
                n += 1
                rel = line.split(None, 1)[1].strip()
                full = os.path.normpath(os.path.join(here, rel))
                if not os.path.exists(full):
                    fails.append("%s: open path does NOT resolve: %s" % (name, rel))
                else:
                    models[n] = full
        atoms = {m: atoms_of(f) for m, f in models.items()}
        # Chain-AWARE: a chain-agnostic residue set only checks that a residue exists SOMEWHERE in the
        # model, so `#1/A:150-160` would pass when 150-160 live in chain B and chain A lacks them, and on
        # an RNA-protein bundle point the reviewer at the wrong molecule. Keep BOTH: per-(chain, res) for
        # chain-qualified specs, and the chain-agnostic set for specs written without a chain.
        resid = {m: {(c, r) for (c, r, _) in a} for m, a in atoms.items()}
        resid_any = {m: {r for (_, r, _) in a} for m, a in atoms.items()}
        chains = {m: {c for (c, _, _) in a} for m, a in atoms.items()}

        # 4. residue + chain specs
        checked = 0
        for line in cmds:
            bare = QUOTED.sub('""', line)  # never parse inside label text
            for m in SPEC.finditer(bare):
                lo = int(m.group(1))
                hi = int(m.group(2)) if m.group(2) else lo
                ch, rng = m.group(3), m.group(4)
                for mi in range(lo, hi + 1):
                    if mi not in models:
                        fails.append(
                            "%s: spec references #%d but only %d model(s) opened: %s" % (name, mi, len(models), line)
                        )
                        continue
                    if ch and ch not in chains[mi]:
                        fails.append(
                            "%s: chain %r absent from #%d (%s has %s): %s"
                            % (name, ch, mi, os.path.basename(models[mi]), sorted(chains[mi]), line)
                        )
                    if not rng:
                        continue
                    want = expand(rng)
                    checked += len(want)
                    if ch:
                        missing = [r for r in want if (ch, r) not in resid[mi]]
                    else:
                        missing = [r for r in want if r not in resid_any[mi]]
                    if missing:
                        fails.append(
                            "%s: #%d (%s) missing residues %s%s in: %s"
                            % (
                                name,
                                mi,
                                os.path.basename(models[mi]),
                                missing[:8],
                                (" in chain %r" % ch) if ch else "",
                                line,
                            )
                        )

        # 6. `hide ... models` hides the whole MODEL
        for line in cmds:
            tok = line.split()
            if tok[0] == "hide" and "models" in tok[1:]:
                fails.append(
                    "%s: `hide … models` hides the ENTIRE model, not the chain — use "
                    "`transparency <spec> 100 target c`: %s" % (name, line)
                )

        # 7. on-screen legend
        n_labels = sum(1 for l in cmds if l.split()[0] == "2dlabels")
        if n_labels == 0:
            fails.append(
                "%s: no `2dlabels` — ChimeraX does not render `#` comments, so this scene "
                "reaches the reviewer unlabelled" % name
            )

        # 8. shared frame for multi-model scenes
        if len(models) > 1:
            mm = [l for l in cmds if l.split()[0] == "matchmaker"]
            presup = [c for c in comments if "PRE-SUPERPOSED" in c.upper()]
            if not mm and not presup:
                fails.append(
                    "%s: %d models opened with no `matchmaker` and no PRE-SUPERPOSED "
                    "comment — models are in RAW frames" % (name, len(models))
                )
            for l in mm:
                if "/" not in l:
                    fails.append(
                        "%s: matchmaker is not chain-restricted (unrestricted over all "
                        "chains errors out in ChimeraX): %s" % (name, l)
                    )

        # 9. measure every drawn distance
        n_dist = 0
        for line in cmds:
            if line.split()[0] != "distance":
                continue
            specs = ATOM_SPEC.findall(QUOTED.sub('""', line))
            if len(specs) != 2:
                fails.append(
                    "%s: `distance` needs two fully-qualified atom specs "
                    "(#M[/CHAIN]:RES@ATOM) to be verifiable: %s" % (name, line)
                )
                continue
            pts = []
            for mi, ch, res, at in specs:
                mi = int(mi)
                if mi not in models:
                    pts.append(None)
                    continue
                pts.append(lookup(atoms[mi], ch, int(res), at))
            if None in pts:
                fails.append("%s: `distance` atom not found in the staged model: %s" % (name, line))
                continue
            d = math.dist(pts[0], pts[1])
            n_dist += 1
            if d > args.max_distance:
                fails.append(
                    "%s: drawn distance measures %.2f A > %.2f A — it is NOT a contact; "
                    "re-read the acceptor off DSSR or drop the dash: %s" % (name, d, args.max_distance, line)
                )

        print(
            "%-28s %2d cmds | %d model(s) | %d residue refs | %d labels | %d distances measured"
            % (name, len(cmds), len(models), checked, n_labels, n_dist)
        )

    print()
    if fails:
        print("FAILURES (%d):" % len(fails))
        for f in fails:
            print("  " + f)
        return 1
    print("ALL STATIC CHECKS PASSED (scenes are still UNEXECUTED — this is not visual correctness)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
