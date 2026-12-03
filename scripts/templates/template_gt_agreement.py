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

"""GT agreement of MMseqs training templates + coordinate-identical copies; writes a template revision with the columns.

It builds the columns the training floor (base_info template_gt_floor) reads. Run in nucleo with PYTHONPATH = the repo
(score imports the featurizer's own reader).

  score  One shard of the template files (= RNA auth chains) of --templates-dir, PDB-strided. Per file:
         * every slot that passes the identity gate (the featurizer's own reader _read_chain_file with the training
           gate, all 40 slots, NO pool cut; each returned slot is matched back to its CSV slot k by exact coordinates) is
           scored against the chain's OWN deposited C1' (pkl in --pkl-dir) with the metric code below
           (write_pdb, usalign, kabsch_rmsd, lddt): n_common, C1' RMSD after Kabsch, tm_c (US-align -TMscore 1 -mol RNA -atom " C1'",
           normalised by n_common), lDDT at R0 = 30 A over the covered residues (lddt30_cov) and over every GT pair
           (lddt30_full). Fixed correspondence: template row of res_id <-> GT C1' of the same res_id.
         * every non-empty slot gets dup_of = the first earlier slot (a group root) of the SAME template entry (PDB id of
           template_id, from the .hits.tsv manifest) with the same covered-row mask and Kabsch C1' RMSD <= --dup-tol.
           Pairs across entries are counted (pairs TSV), never linked.
  write  A NEW revision dir (refuses an existing one; built in <out>.partial, renamed at the end). Each per-chain CSV is
         the source file's decompressed bytes with per-slot columns appended to every line (gt_lddt30_cov_k, gt_tm_c_k,
         gt_rmsd_k, gt_n_common_k, dup_of_k for k = 1..n_slots; an empty field = NaN = not gate-passing / not scored /
         undefined / root), gzip mtime 0. Every other file is a relative symlink to the source dir. GT_MANIFEST.tsv
         (sha256 of each new file and of its source) and TEMPLATES_GT_PROVENANCE.md.
  check  Re-reads a written revision: original fields byte-identical per line, columns == scores, symlinks, manifest.

usage:
  template_gt_agreement.py score --templates-dir T --pkl-dir P --out O --set NAME --shard i --n-shards n [--only IDS]
  template_gt_agreement.py write --templates-dir T --scores O --out NEW [--note TEXT]
  template_gt_agreement.py check --templates-dir T --scores O --rev NEW
"""

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict

import numpy as np
import pandas as pd

_INVALID = -1e8  # nucleo.data.conditioning.template_csv.INVALID_COORDINATE
USALIGN = os.environ.get("NUCLEO_USALIGN", "USalign")
GT_COLS = ("gt_lddt30_cov", "gt_tm_c", "gt_rmsd", "gt_n_common", "dup_of")
# US-align prints TM with 5 decimals (written exactly); lDDT / RMSD are written with 8
FMT = {"gt_lddt30_cov": "%.8f", "gt_tm_c": "%.5f", "gt_rmsd": "%.8f", "gt_n_common": "%d", "dup_of": "%d"}
SRC_COL = {
    "gt_lddt30_cov": "lddt30_cov",
    "gt_tm_c": "tm_c",
    "gt_rmsd": "rmsd",
    "gt_n_common": "n_common",
    "dup_of": "dup_of",
}
DUP_TOL = 0.01  # A; Kabsch C1' RMSD at or below which two slots of one entry are copies
PAIR_BINS = [0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, np.inf]
SUFFIX = ".templates.csv.gz"

# ----------------------------------------------------------------------- metric code (C1' RMSD, US-align TM, lDDT)
TM_RE = {
    k: re.compile(rf"TM-score= ([\d.]+) \(normalized by length of Structure_{k}: L=(\d+), d0=([\d.]+)\)")
    for k in (1, 2)
}
TMP = None


def write_pdb(fn, ids, X):
    with open(fn, "w") as f:
        for n, (i, x) in enumerate(zip(ids, X)):
            f.write(
                "ATOM  %5d  C1'   A A%4d    %8.3f%8.3f%8.3f  1.00  0.00           C\n" % (n + 1, i, x[0], x[1], x[2])
            )
        f.write("END\n")


def usalign(mfn, nfn):
    """USalign C1' TM-scores of `mfn` against `nfn` as {1: (TM, L, d0), 2: (TM, L, d0)}, normalised by the
    first and the second structure; (nan, -1, nan) where the output has none.
    """
    r = subprocess.run(
        [USALIGN, mfn, nfn, "-TMscore", "1", "-mol", "RNA", "-atom", " C1'"],
        capture_output=True,
        text=True,
        timeout=1800,
    )
    out = {}
    for k in (1, 2):
        m = TM_RE[k].search(r.stdout)
        out[k] = (float(m.group(1)), int(m.group(2)), float(m.group(3))) if m else (np.nan, -1, np.nan)
    return out


def kabsch_rmsd(P, Q):
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    U_, _, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(Vt.T @ U_.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U_.T
    return float(np.sqrt((((R @ Pc.T).T - Qc) ** 2).sum(1).mean()))


def lddt(G, T, has, r0):
    """C1' lDDT. G: GT coords of the observed residues (n,3); T: template coords at the same residues (nan where
    absent); has: template present. Returns (covered lDDT over pairs among present residues, full lDDT over every
    GT pair with absent counted as not preserved, n_pairs_cov, n_pairs_full)."""
    n = len(G)
    if n < 2:
        return np.nan, np.nan, 0, 0
    dg = np.sqrt(((G[:, None, :] - G[None, :, :]) ** 2).sum(-1))
    iu = np.triu_indices(n, 1)
    dgv = dg[iu]
    incl = dgv < r0
    hv = has[iu[0]] & has[iu[1]]
    if hv.any():
        Th = np.where(has[:, None], T, 0.0)
        dt = np.sqrt(((Th[:, None, :] - Th[None, :, :]) ** 2).sum(-1))[iu]
        diff = np.abs(dt - dgv)
        pres = sum((diff < t).astype(np.float64) for t in (0.5, 1.0, 2.0, 4.0)) / 4.0
        pres = np.where(hv, pres, 0.0)
    else:
        pres = np.zeros(len(dgv))
    nf = int(incl.sum())
    nc = int((incl & hv).sum())
    full = float(pres[incl].sum() / nf) if nf else np.nan
    cov = float(pres[incl & hv].sum() / nc) if nc else np.nan
    return cov, full, nc, nf


def csv_slots(fpath):
    """(k, coords with _INVALID fill) for every x_k column, in file order, the featurizer's own parse."""
    raw = pd.read_csv(fpath)
    raw["_resid"] = raw["ID"].str.rsplit("_", n=1).str[-1].astype(int)
    f = raw.fillna(_INVALID)
    out = []
    for k in range(1, 41):
        if f"x_{k}" not in f.columns:
            break
        out.append((k, f[[f"x_{k}", f"y_{k}", f"z_{k}"]].values.astype(np.float32)))
    return raw, out


# ----------------------------------------------------------------------------------------------- end of metric code


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def floor_keep(lddt30, tm, rmsd, n_common, fl):
    """The training GT floor (featurizer template_gt_floor) on one slot's values; NaN fails every clause."""
    main = lddt30 >= fl["lddt30_min"] and (tm >= fl["tm_min"] or rmsd <= fl["rmsd_max"])
    rescue = tm >= fl["rescue_tm_min"] and n_common >= fl["rescue_n_common_min"]
    return bool(main or rescue)


DECIDED_FLOOR = {"lddt30_min": 0.6, "tm_min": 0.5, "rmsd_max": 5.0, "rescue_tm_min": 0.8, "rescue_n_common_min": 100}


def dup_groups(slots_xyz, entries, tol):
    """Greedy leader clustering of the non-empty slots of ONE file within a template entry.
    slots_xyz: {k: (X float64 (L,3) or None, mask bool (L,))}; entries: {k: entry id}. Returns (dup_of {k: root or
    None}, pairs [(j, k, same_entry, n_mask, rmsd)] for every same-mask pair, n_ambiguous (k matches a non-root member
    of another group, or more than one root))."""
    ks = sorted(k for k, (_, m) in slots_xyz.items() if m.any())
    dup_of, roots, pairs = {}, defaultdict(list), []
    rms = {}
    for i, k in enumerate(ks):
        Xk, mk = slots_xyz[k]
        for j in ks[:i]:
            Xj, mj = slots_xyz[j]
            if mk.sum() != mj.sum() or not np.array_equal(mk, mj):
                continue
            r = kabsch_rmsd(Xj[mj], Xk[mk]) if mk.sum() >= 3 else (0.0 if np.allclose(Xj[mj], Xk[mk]) else np.inf)
            rms[(j, k)] = r
            pairs.append((j, k, entries.get(j) == entries.get(k), int(mk.sum()), r))
    amb = 0
    for k in ks:
        e = entries.get(k)
        hit = [j for j in roots[e] if rms.get((j, k), np.inf) <= tol]
        dup_of[k] = hit[0] if hit else None
        if hit:
            members = [m for m in ks if m < k and dup_of.get(m) == hit[0]] + [hit[0]]
            if len(hit) > 1 or any(rms.get((m, k), np.inf) > tol for m in members):
                amb += 1
        else:
            roots[e].append(k)
            if any(rms.get((m, k), np.inf) <= tol for m in ks if m < k and entries.get(m) == e):
                amb += 1  # matches a non-root member but no root
    return dup_of, pairs, amb


# ------------------------------------------------------------------------------------------------------------ score
def gt_groups(aa, mol_types):
    """{auth: [(base label, [label copies sorted])]} for the target-type chains."""
    targ = np.isin(aa.mol_type, list(mol_types))
    groups = {}
    for c in sorted(set(aa.chain_id[targ])):
        m = aa.chain_id == c
        auth = str(aa.auth_asym_id[m & targ][0])
        groups.setdefault((auth, c.split(".")[0]), []).append(c)
    out = defaultdict(list)
    for (auth, base), copies in sorted(groups.items()):
        out[auth].append((base, copies))
    return out


def gt_chain(aa, copies):
    """GT extraction for one (auth, base label) group: first copy, resolved C1' per res_id."""
    c0 = copies[0]
    mc = (aa.chain_id == c0) & (aa.mol_type != "ligand")
    res_all = np.unique(aa.res_id[mc])
    c1m = mc & (aa.atom_name == "C1'") & aa.is_resolved
    gt = {}
    for r, x in zip(aa.res_id[c1m], aa.coord[c1m]):
        gt.setdefault(int(r), np.asarray(x, np.float64))
    ids = sorted(gt)
    G = np.array([gt[i] for i in ids]) if ids else np.zeros((0, 3))
    copy_ok = True
    for c in copies[1:4]:
        mm = (aa.chain_id == c) & (aa.atom_name == "C1'") & aa.is_resolved & (aa.mol_type != "ligand")
        Gc = np.asarray(aa.coord[mm], np.float64)[:200]
        G0 = G[:200]
        if len(Gc) != len(G0) or (
            len(G0) > 1
            and np.abs(
                np.linalg.norm(Gc[:, None] - Gc[None], axis=-1) - np.linalg.norm(G0[:, None] - G0[None], axis=-1)
            ).max()
            > 1e-2
        ):
            copy_ok = False
    return ids, G, len(res_all), copy_ok


def score_slot(ids, G, t, nfn):
    """The agreement of one template slot `t` with the true C1' coordinates `G` of residues `ids`: rows and
    common residues, Kabsch RMSD (A), TM-scores (from `nfn`, the true structure as PDB) and lDDT at 30 A.
    """
    r2row = t["res_id_to_row"]
    X, msk = t["coords"].astype(np.float64), t["coords_mask"].astype(bool)
    T = np.full((len(ids), 3), np.nan)
    has = np.zeros(len(ids), bool)
    for n, i in enumerate(ids):
        rr = r2row.get(i)
        if rr is not None and msk[rr]:
            T[n] = X[rr]
            has[n] = True
    rec = {"n_tpl_rows": int(msk.sum()), "n_common": int(has.sum())}
    if has.sum() >= 3:
        rec["rmsd"] = kabsch_rmsd(T[has], G[has])
        mfn = os.path.join(TMP, "model.pdb")
        write_pdb(mfn, [i for i, hh in zip(ids, has) if hh], T[has])
        u = usalign(mfn, nfn)
        rec["tm_c"], rec["usalign_L1"], rec["d0_c"] = u[1]
        rec["tm_L"], rec["usalign_L2"], rec["d0_L"] = u[2]
    else:
        rec.update({"rmsd": np.nan, "tm_c": np.nan, "tm_L": 0.0 if not has.any() else np.nan})
    cv, fu, nc, nf = lddt(G, T, has, 30)
    rec.update({"lddt30_cov": cv, "lddt30_full": fu, "npairs30_cov": nc, "npairs30_full": nf})
    return rec


def cmd_score(a):
    global TMP
    from nucleo.data.per_chain_template_featurizer import PerChainTemplateFeaturizer
    from nucleo.utils.file_io import load_pickle

    tf = PerChainTemplateFeaturizer(
        templates_dir=a.templates_dir,
        max_templates=4,
        mol_types={"rna", "dna"},
        min_similarity=a.gate_min_similarity,
        template_gate_feature=a.gate_feature,
        template_min_aligned=a.gate_min_aligned,
        template_min_aligned_frac=a.gate_min_aligned_frac,
    )
    files = sorted(f for f in os.listdir(a.templates_dir) if f.endswith(SUFFIX))
    by_pdb = defaultdict(list)
    for f in files:
        p, auth = f[: -len(SUFFIX)].split("_", 1)
        by_pdb[p].append(auth)
    pdbs = sorted(by_pdb)
    if a.only:
        want = set(re.split(r"[,:+]", a.only.upper()))
        mine = [p for p in pdbs if p in want]
    else:
        mine = pdbs[a.shard :: a.n_shards]
    tag = f"{a.set}_{a.shard:03d}_of_{a.n_shards}" + ("_only" if a.only else "")
    os.makedirs(a.out, exist_ok=True)
    TMP = tempfile.mkdtemp(prefix="tgf_", dir=os.environ.get("TMPDIR") or None)
    print(
        f"[{tag}] files {len(files)} / PDBs {len(pdbs)}; this shard {len(mine)} PDBs; gate {a.gate_feature} >= "
        f"{a.gate_min_similarity}, n_aligned >= min({a.gate_min_aligned}, ceil({a.gate_min_aligned_frac} L)); "
        f"dup tol {a.dup_tol}",
        flush=True,
    )
    srows, crows, prow = [], [], []
    bins = np.zeros((2, len(PAIR_BINS) - 1), int)
    t0 = time.time()
    for pi, P in enumerate(mine):
        pkl = os.path.join(a.pkl_dir, f"{P.lower()}.pkl.gz")
        with gzip.open(pkl, "rb") as fh:
            aa = load_pickle(fh)["atom_array"]
        psha = sha256(pkl)
        groups = gt_groups(aa, tf.mol_types)
        targ = np.isin(aa.mol_type, list(tf.mol_types))
        auth_mol = {}
        for a_, mt in zip(aa.auth_asym_id[targ], aa.mol_type[targ]):
            if auth_mol.get(a_) != "rna":
                auth_mol[a_] = mt
        for auth in sorted(by_pdb[P]):
            fpath = os.path.join(a.templates_dir, f"{P}_{auth}{SUFFIX}")
            grp = groups.get(auth, [])
            crec = {
                "set": a.set,
                "pdb": P,
                "auth": auth,
                "file": os.path.basename(fpath),
                "file_sha256": sha256(fpath),
                "pkl_sha256": psha,
                "n_base_labels": len(grp),
                "label": grp[0][0] if grp else "",
                "copies": ",".join(grp[0][1]) if grp else "",
                "mol": auth_mol.get(auth, ""),
            }
            raw, slots_all = csv_slots(fpath)
            crec["csv_rows"], crec["n_slots_in_file"] = len(raw), len(slots_all)
            hpath = fpath.replace(SUFFIX, ".hits.tsv")
            H = pd.read_csv(hpath, sep="\t", dtype={"template_id": str}, keep_default_na=False, na_values=[""])
            Hs = H[H.slot > 0].set_index("slot")
            assert Hs.index.is_unique, (P, auth, "duplicate slot in manifest")
            tid = {int(k): str(v) for k, v in Hs.template_id.items()}
            entry = {k: v.split("_")[0].upper() for k, v in tid.items()}
            templates = tf._read_chain_file(P, auth, auth_mol.get(auth, "rna"))
            ks, j = [], 0
            for t in templates:
                if "slot" in t:  # the reader's own CSV slot index, when it reports one
                    ks.append(int(t["slot"]))
                    continue
                while j < len(slots_all) and not np.array_equal(slots_all[j][1], t["coords"]):
                    j += 1
                assert j < len(slots_all), (P, auth, "gate slot not found in CSV")
                ks.append(slots_all[j][0])
                j += 1
            # dedup over every non-empty written slot
            xyz = {}
            for k, Xf in slots_all:
                m = Xf[:, 0] > _INVALID + 1.0
                xyz[k] = (Xf.astype(np.float64), m)
            nonempty = [k for k in xyz if xyz[k][1].any()]
            missing_tid = [k for k in nonempty if k not in tid]
            assert not missing_tid, (P, auth, "non-empty slot without a manifest row", missing_tid)
            dup_of, pairs, amb = dup_groups(xyz, entry, a.dup_tol)
            for jj, kk, same, nm, r in pairs:
                b = int(np.searchsorted(PAIR_BINS, r, side="right") - 1)
                bins[int(same), min(b, len(PAIR_BINS) - 2)] += 1
                if same or r <= a.pair_keep:
                    prow.append(
                        {
                            "set": a.set,
                            "pdb": P,
                            "auth": auth,
                            "j": jj,
                            "k": kk,
                            "tid_j": tid.get(jj),
                            "tid_k": tid.get(kk),
                            "same_entry": int(same),
                            "n_mask": nm,
                            "rmsd": r,
                            "gate_j": int(jj in ks),
                            "gate_k": int(kk in ks),
                        }
                    )
            crec.update(
                {
                    "n_written": len(nonempty),
                    "n_gate": len(ks),
                    "n_dup": sum(1 for v in dup_of.values() if v),
                    "n_dup_ambiguous": amb,
                }
            )
            ids, G, L_full, copy_ok = gt_chain(aa, grp[0][1]) if grp else ([], np.zeros((0, 3)), 0, True)
            crec.update({"L_full": L_full, "L_obs": len(ids), "copies_rigid_ok": copy_ok})
            # cross-check: gate-passing slots per the manifest
            gp = set(int(k) for k in Hs.index[Hs.gate_pass == 1]) if "gate_pass" in Hs.columns else None
            crec["gate_matches_manifest"] = (gp == set(ks)) if gp is not None else None
            crows.append(crec)
            nfn = None
            if ids and ks:
                nfn = os.path.join(TMP, "native.pdb")
                write_pdb(nfn, ids, G)
            gate_t = dict(zip(ks, templates))
            for k in nonempty:
                rec = {
                    "set": a.set,
                    "pdb": P,
                    "auth": auth,
                    "label": crec["label"],
                    "slot": k,
                    "template_id": tid[k],
                    "entry": entry[k],
                    "gate": int(k in gate_t),
                    "dup_of": dup_of.get(k),
                    "L_obs": len(ids),
                    "L_full": L_full,
                }
                if k in gate_t and ids:
                    rec.update(score_slot(ids, G, gate_t[k], nfn))
                srows.append(rec)
        if pi % 20 == 0:
            print(f"  {pi + 1}/{len(mine)} {P} slots so far {len(srows)} ({time.time() - t0:.0f}s)", flush=True)
    shutil.rmtree(TMP, ignore_errors=True)
    S = pd.DataFrame(srows)
    for c in ("dup_of",):
        if c in S.columns:
            S[c] = S[c].astype("Int64")
    S.to_csv(os.path.join(a.out, f"slots_{tag}.tsv"), sep="\t", index=False, lineterminator="\n")
    pd.DataFrame(crows).to_csv(os.path.join(a.out, f"chains_{tag}.tsv"), sep="\t", index=False, lineterminator="\n")
    pd.DataFrame(prow).to_csv(os.path.join(a.out, f"pairs_{tag}.tsv"), sep="\t", index=False, lineterminator="\n")
    B = pd.DataFrame(
        [
            {"same_entry": s, "lo": PAIR_BINS[b], "hi": PAIR_BINS[b + 1], "n": int(bins[s, b])}
            for s in (0, 1)
            for b in range(len(PAIR_BINS) - 1)
        ]
    )
    B.to_csv(os.path.join(a.out, f"pairbins_{tag}.tsv"), sep="\t", index=False, lineterminator="\n")
    print(
        f"[{tag}] done: PDBs {len(mine)}, files {len(crows)}, slots {len(S)} (gate {int(S.gate.sum()) if len(S) else 0}), "
        f"{time.time() - t0:.0f}s",
        flush=True,
    )


# ------------------------------------------------------------------------------------------------------------ write
def load_scores(scores_dir, set_name):
    """Merged slot + chain tables of one set; asserts one complete shard family."""
    fam = defaultdict(list)
    for f in os.listdir(scores_dir):
        m = re.fullmatch(rf"(slots|chains)_{re.escape(set_name)}_(\d+)_of_(\d+)\.tsv", f)
        if m:
            fam[(m.group(1), int(m.group(3)))].append(int(m.group(2)))
    out = {}
    for kind in ("slots", "chains"):
        ns = [n for (k, n) in fam if k == kind]
        assert len(ns) == 1, (kind, set_name, sorted(fam))
        n = ns[0]
        assert sorted(fam[(kind, n)]) == list(range(n)), (kind, set_name, "incomplete shards")
        parts = []
        for i in range(n):
            p = os.path.join(scores_dir, f"{kind}_{set_name}_{i:03d}_of_{n}.tsv")
            if os.path.getsize(p) > 1:
                parts.append(
                    pd.read_csv(
                        p,
                        sep="\t",
                        dtype={
                            "pdb": str,
                            "auth": str,
                            "label": str,
                            "template_id": str,
                            "entry": str,
                            "copies": str,
                            "file": str,
                        },
                        keep_default_na=False,
                        na_values=[""],
                    )
                )
        out[kind] = pd.concat(parts, ignore_index=True)
    return out["slots"], out["chains"]


def fmt(v, col):
    if v is None or (isinstance(v, float) and not np.isfinite(v)) or pd.isna(v):
        return ""
    return FMT[col] % v


def annotate_lines(text, n_slots, values):
    """Append the per-slot columns to every line of one CSV text. values: {(col, k): str}."""
    lines = text.split("\n")
    assert lines[-1] == "", "CSV text must end with a newline"
    head = ",".join(f"{c}_{k}" for c in GT_COLS for k in range(1, n_slots + 1))
    tail = "," + ",".join(values.get((c, k), "") for c in GT_COLS for k in range(1, n_slots + 1))
    out = [lines[0] + "," + head] + [ln + tail for ln in lines[1:-1]]
    return "\n".join(out) + "\n"


def file_values(S_file):
    """{(column, slot): formatted value} of the agreement columns of one template file; only gate-passing
    slots carry values, except `dup_of`.
    """
    vals = {}
    for r in S_file.itertuples(index=False):
        for c in GT_COLS:
            v = getattr(r, SRC_COL[c]) if hasattr(r, SRC_COL[c]) else None
            if c != "dup_of" and not int(r.gate):
                continue
            s = fmt(v, c)
            if s:
                vals[(c, int(r.slot))] = s
    return vals


def cmd_write(a):
    src = os.path.realpath(a.templates_dir)
    out = os.path.abspath(a.out)
    part = out + ".partial"
    if os.path.exists(out) or os.path.exists(part):
        sys.exit(f"refusing: {out} (or .partial) exists; a revision is write-once")
    S, C = load_scores(a.scores, a.set)
    files = sorted(os.listdir(src))
    csvs = [f for f in files if f.endswith(SUFFIX)]
    assert set(C.file) == set(csvs), ("scored files != source files", len(set(C.file) ^ set(csvs)))
    assert C.file.is_unique
    C = C.set_index("file", drop=False)
    # every scored file still has the bytes it was scored on
    os.makedirs(part)
    by_file = {f: g for f, g in S.assign(file=S.pdb + "_" + S.auth + SUFFIX).groupby("file")}
    man = []
    rel = os.path.relpath(src, out)  # the links sit inside out/
    t0 = time.time()
    for i, f in enumerate(files):
        sp = os.path.join(src, f)
        if not f.endswith(SUFFIX):
            os.symlink(os.path.join(rel, f), os.path.join(part, f))
            continue
        crec = C.loc[f]
        ssha = sha256(sp)
        assert ssha == crec.file_sha256, (f, "source changed since scoring")
        text = gzip.decompress(open(sp, "rb").read()).decode()
        n_slots = int(crec.n_slots_in_file)
        g = by_file.get(f)
        vals = file_values(g) if g is not None else {}
        new = annotate_lines(text, n_slots, vals)
        dp = os.path.join(part, f)
        with open(dp + ".tmp", "wb") as fh:
            fh.write(gzip.compress(new.encode(), compresslevel=6, mtime=0))
        os.replace(dp + ".tmp", dp)
        man.append(
            {
                "file": f,
                "sha256": sha256(dp),
                "source_sha256": ssha,
                "rows": text.count("\n") - 1,
                "n_slots": n_slots,
                "n_gate": int(crec.n_gate),
                "n_scored": int((g.gate == 1).sum()) if g is not None else 0,
                "n_dup": int(g.dup_of.notna().sum()) if g is not None else 0,
            }
        )
        if i % 2000 == 0:
            print(f"  {i}/{len(files)} ({time.time() - t0:.0f}s)", flush=True)
    M = pd.DataFrame(man)
    M.to_csv(os.path.join(part, "GT_MANIFEST.tsv"), sep="\t", index=False, lineterminator="\n")
    with open(os.path.join(part, "TEMPLATES_GT_PROVENANCE.md"), "w") as fh:
        fh.write(provenance_text(a, src, out, M, S, C))
    os.rename(part, out)
    print(f"wrote {out}: {len(M)} annotated CSVs, {len(files) - len(M)} symlinks ({time.time() - t0:.0f}s)")


def provenance_text(a, src, out, M, S, C):
    """The REVISION.md text of a written revision: source, tool and its sha256, the decided floor and counts."""
    me = os.path.abspath(__file__)
    g = S[S.gate == 1]
    fl = DECIDED_FLOOR
    keep = [floor_keep(r.lddt30_cov, r.tm_c, r.rmsd, r.n_common, fl) for r in g.itertuples()]
    return f"""# Template revision with GT-agreement + dedup columns ({os.path.basename(out)})

Written {time.strftime("%Y-%m-%d %H:%M %Z")} by `{me}` (sha256 `{sha256(me)}`) `write`.
Source revision (unchanged): `{src}`. Scores: `{os.path.abspath(a.scores)}` (set `{a.set}`).
{a.note or ""}

- Per-chain CSVs: the source file's decompressed bytes, every line extended by `gt_lddt30_cov_k, gt_tm_c_k, gt_rmsd_k,
  gt_n_common_k, dup_of_k` (k = 1..n slots of the file; an empty field = NaN). gzip mtime 0. Every other file is a
  relative symlink into the source dir. `GT_MANIFEST.tsv`: sha256 of each new CSV and of the source CSV it extends.
- gt_* = C1' agreement of a slot that passes the identity gate (local_identity >= 0.9 AND n_aligned >= min(25,
  ceil(0.8 L))) with the query chain's OWN deposited structure (the metric code of this script). NaN = not
  gate-passing, or undefined (n_common < 3). These columns encode the answer: TRAINING ONLY (featurizer
  `template_gt_floor` refuses eval / inference). dup_of_k = first slot of the same template entry with the same
  covered rows and C1' RMSD <= {DUP_TOL} A (`template_dedup_identical`).
- Files {len(M):,}; slots written {len(S):,}; gate-passing {len(g):,}; scored with n_common >= 3
  {int(g.n_common.ge(3).sum()):,}; dup_of set {int(S.dup_of.notna().sum()):,}. Decided floor (lddt30 >= 0.6 AND (tm >= 0.5 OR
  rmsd <= 5)) OR (tm >= 0.8 AND n_common >= 100) keeps {sum(keep):,} of {len(g):,} gate-passing slots.
"""


# ------------------------------------------------------------------------------------------------------------ check
def cmd_check(a):
    src, rev = os.path.realpath(a.templates_dir), os.path.realpath(a.rev)
    S, C = load_scores(a.scores, a.set)
    M = pd.read_csv(os.path.join(rev, "GT_MANIFEST.tsv"), sep="\t")
    by_file = {f: g for f, g in S.assign(file=S.pdb + "_" + S.auth + SUFFIX).groupby("file")}
    bad = []
    names = sorted(os.listdir(src))
    rnames = sorted(os.listdir(rev))
    extra = sorted(set(rnames) - set(names) - {"GT_MANIFEST.tsv", "TEMPLATES_GT_PROVENANCE.md"})
    if extra or set(names) - set(rnames):
        bad.append(("names", extra[:5], sorted(set(names) - set(rnames))[:5]))
    for f in names:
        p = os.path.join(rev, f)
        if not f.endswith(SUFFIX):
            # same real file as the source entry (a bootstrap snapshot's templates_mmseqs/ is itself a link farm)
            if not (os.path.islink(p) and os.path.realpath(p) == os.path.realpath(os.path.join(src, f))):
                bad.append((f, "not a link to the source"))
            continue
        if os.path.islink(p):
            bad.append((f, "CSV is a link"))
            continue
        mrow = M[M.file == f]
        if (
            len(mrow) != 1
            or mrow.sha256.iloc[0] != sha256(p)
            or mrow.source_sha256.iloc[0] != sha256(os.path.join(src, f))
        ):
            bad.append((f, "manifest sha256"))
        old = gzip.decompress(open(os.path.join(src, f), "rb").read()).decode().split("\n")
        new = gzip.decompress(open(p, "rb").read()).decode().split("\n")
        if len(old) != len(new) or any(not n.startswith(o + ",") for o, n in zip(old[:-1], new[:-1])) or new[-1] != "":
            bad.append((f, "original fields not a byte prefix"))
            continue
        df = pd.read_csv(p)
        n = int(M[M.file == f].n_slots.iloc[0])
        g = by_file.get(f)
        exp = file_values(g) if g is not None else {}
        for c in GT_COLS:
            for k in range(1, n + 1):
                col = df[f"{c}_{k}"]
                e = exp.get((c, k))
                if e is None:
                    if col.notna().any():
                        bad.append((f, c, k, "expected NaN"))
                elif not (col.nunique(dropna=False) == 1 and np.isclose(float(col.iloc[0]), float(e), rtol=0, atol=0)):
                    bad.append((f, c, k, "value", e, col.iloc[0]))
        if len(bad) > 50:
            break
    print(
        json.dumps(
            {"rev": rev, "csvs": int(len(M)), "problems": len(bad), "first": [str(b) for b in bad[:20]]}, indent=1
        )
    )
    sys.exit(1 if bad else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--templates-dir", required=True)
    s.add_argument("--pkl-dir", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--set", required=True)
    s.add_argument("--shard", type=int, default=0)
    s.add_argument("--n-shards", type=int, default=1)
    s.add_argument("--only", default="", help="PDB ids separated by , : or + (smoke tests)")
    s.add_argument("--gate-feature", default="local_identity")
    s.add_argument("--gate-min-similarity", type=float, default=0.9)
    s.add_argument("--gate-min-aligned", type=int, default=25)
    s.add_argument("--gate-min-aligned-frac", type=float, default=0.8)
    s.add_argument("--dup-tol", type=float, default=DUP_TOL)
    s.add_argument("--pair-keep", type=float, default=0.2, help="also list cross-entry same-mask pairs up to this RMSD")
    w = sub.add_parser("write")
    w.add_argument("--templates-dir", required=True)
    w.add_argument("--scores", required=True)
    w.add_argument("--set", required=True)
    w.add_argument("--out", required=True)
    w.add_argument("--note", default="")
    c = sub.add_parser("check")
    c.add_argument("--templates-dir", required=True)
    c.add_argument("--scores", required=True)
    c.add_argument("--set", required=True)
    c.add_argument("--rev", required=True)
    a = ap.parse_args()
    {"score": cmd_score, "write": cmd_write, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
