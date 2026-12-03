"""C1'-LDDT of M1377 predictions vs the 8BTZ (PXT) experimental structure.

Why LDDT (not TM): TM/RMSD are GLOBAL, so the aptamer-arm bend (which for M1377 is
CORRECT — it displays aptamers + docks the protein; 8BTZ is a bare triangle) drags TM
down even when the local scaffold geometry matches. LDDT is local (R0=15 A) and
superposition-free, so it isolates "is the PXT local geometry preserved?".

Cross-sequence correspondence comes from the SS-topology map (smoke/m1377_to_8btz_map.json,
M1377_res -> 8BTZ_res). C1'-LDDT over the mapped residues, thresholds 0.5/1/2/4 A.

Result (2026-06-13): untempl MSA-on picks LDDT 0.907 (TM only 0.67-0.76) => the current
bundle already reproduces the PXT scaffold locally; the 8BTZ template (LDDT 0.94) is
net-negative (marginal local gain, breaks the U14<->Cys137 interface). => keep untemplated.

Needs gemmi + numpy + USalign. Usage: python lddt_vs_8btz.py <pred.pdb> [<pred.pdb> ...]
"""
from __future__ import annotations
import json, subprocess, sys, tempfile, shutil
import numpy as np
import gemmi

PROJ = "projects/CAMPAIGN"
CIF8 = "$PDB_RNA_DIR/all/8BTZ.cif"
MAP = f"{PROJ}/smoke/m1377_to_8btz_map.json"


def c1_pdb(path, chain="C"):
    st = gemmi.read_structure(path)[0]; d = {}
    for ch in st:
        if chain and ch.name != chain:
            continue
        for r in ch:
            for a in r:
                if a.name == "C1'":
                    d[r.seqid.num] = np.array([a.pos.x, a.pos.y, a.pos.z])
    return d


def c1_cif(cif):
    st = gemmi.read_structure(cif)[0]; d = {}
    for ch in st:
        for r in ch:
            if r.name in ("A", "U", "G", "C"):
                for a in r:
                    if a.name == "C1'":
                        d[r.seqid.num] = np.array([a.pos.x, a.pos.y, a.pos.z])
    return d


def lddt(pred, ref, mp, R0=15.0, thr=(0.5, 1, 2, 4)):
    pairs = [(pr, rf) for pr, rf in mp.items() if pr in pred and rf in ref]
    tot = ok = 0
    for i in range(len(pairs)):
        for j in range(i + 1, len(pairs)):
            dref = np.linalg.norm(ref[pairs[i][1]] - ref[pairs[j][1]])
            if dref < R0:
                dmod = np.linalg.norm(pred[pairs[i][0]] - pred[pairs[j][0]])
                for t in thr:
                    tot += 1; ok += abs(dref - dmod) < t
    return ok / tot if tot else float("nan")


def main():
    mp = {int(k): int(v) for k, v in json.load(open(MAP)).items()}
    ref = c1_cif(CIF8)
    td = tempfile.mkdtemp()
    o = gemmi.Structure(); o.add_model(gemmi.Model("1"))
    for ch in gemmi.read_structure(CIF8)[0]:
        if any(r.name in "AUGC" for r in ch):
            o[0].add_chain(ch.clone())
    o.write_pdb(f"{td}/8btz.pdb")

    def tm(path):
        st = gemmi.read_structure(path); q = gemmi.Structure(); q.add_model(gemmi.Model("1"))
        q[0].add_chain(st[0]["C"].clone()); q.write_pdb(f"{td}/q.pdb")
        r = subprocess.run(["USalign", f"{td}/q.pdb", f"{td}/8btz.pdb"], capture_output=True, text=True)
        for l in r.stdout.splitlines():
            if l.startswith("TM-score=") and "Structure_2" in l:
                return float(l.split("=")[1].split("(")[0])
        return float("nan")

    print(f"{'structure':46s}{'TM':>7s}{'C1-LDDT':>9s}")
    for p in sys.argv[1:]:
        print(f"{p.split('/')[-1][:46]:46s}{tm(p):7.2f}{lddt(c1_pdb(p), ref, mp):9.3f}")
    shutil.rmtree(td, ignore_errors=True)


if __name__ == "__main__":
    main()
