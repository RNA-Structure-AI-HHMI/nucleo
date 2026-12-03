#!/usr/bin/env python3
"""Template-obedience per prediction: geometric agreement with each EXACT templated region.

We template three regions with exact experimental structures, so obedience to them is a
clean GT-free trust signal (no risk of obeying a coherent-but-wrong template):
  RNA_TM / RNA_RMSD  vs the 4PLX-derived triplex   (RNA chains B+C, C1', chain-permuted)
  MTD_TM             vs 6DU4  (protein 1-291, CA)
  KA1_TM             vs 6M1U  (protein 310-381 + 513-562, CA)

USE (per the discussion): a QC column + a DOMAIN-DISTORTION flag + a diversity-cover TIEBREAK
-- NOT a hard gate. Obedience confirms the FOLDS (which are templated) and is SILENT on the
DOCKING (no template covers the interface), so it sharpens trust in the ~90% we already pin,
not the blind pose. Its one discriminating job: catch a docking hypothesis that only satisfies
its forced contacts by pulling a protein domain out of shape.

Usage:
  python3 compute_obedience.py --scored research/v2_full/scored.tsv --pool-root pool_v2_all \
      --cif-dir templates/cif --rna-ref templates/src/M1435_rna_4plx.pdb --out research/v2_full/obedience.tsv \
      [--jobs 24] [--gated-only]
"""
from __future__ import annotations

import argparse
import csv
import re
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gemmi

USALIGN = "$MAMBA_ROOT_PREFIX/envs/nucleo/bin/USalign"
RNA_SET = {"A", "C", "G", "U"}
_REF = {}


def _dump(src, chain, segs, out, ca=True):
    st = gemmi.read_structure(src); st.setup_entities()
    st.remove_ligands_and_waters(); st.remove_alternative_conformations(); st.remove_hydrogens()
    o = gemmi.Structure(); o.spacegroup_hm = "P 1"; m = gemmi.Model("1"); c = gemmi.Chain("A"); n = 0
    chn = st[0][chain] if chain in [x.name for x in st[0]] else st[0][0]
    for r in chn:
        if segs and not any(a <= r.seqid.num <= b for a, b in segs):
            continue
        if (not ca) or r.find_atom("CA", "*"):
            c.add_residue(r); n += 1
    m.add_chain(c); o.add_model(m); o.setup_entities(); o.write_pdb(out); return n


def _dump_rna(src, out):
    st = gemmi.read_structure(src); st.setup_entities()
    st.remove_alternative_conformations(); st.remove_hydrogens(); st.remove_waters()
    o = gemmi.Structure(); o.spacegroup_hm = "P 1"; m = gemmi.Model("1")
    for ch in st[0]:
        names = {r.name for r in ch}
        if names and names <= RNA_SET and len(names) <= 4:
            c = gemmi.Chain(ch.name)
            for r in ch:
                c.add_residue(r)
            m.add_chain(c)
    o.add_model(m); o.setup_entities(); o.write_pdb(out)


def _init(cif_dir, rna_ref):
    td = Path(tempfile.mkdtemp(prefix="obedref_"))
    _dump(f"{cif_dir}/6DU4.cif", "A", [(5, 301)], str(td / "mtd.pdb"))
    _dump(f"{cif_dir}/6M1U.cif", "A", [(310, 381), (513, 562)], str(td / "ka1.pdb"))
    _REF["mtd"] = str(td / "mtd.pdb"); _REF["ka1"] = str(td / "ka1.pdb"); _REF["rna"] = rna_ref


def _tm(mob, ref, extra=None):
    r = subprocess.run([USALIGN, mob, ref] + (extra or []), capture_output=True, text=True)
    t = re.findall(r"TM-score=\s*([0-9.]+)\s*\(normalized by length of Structure_2", r.stdout)
    m = re.search(r"Aligned length=\s*\d+, RMSD=\s*([0-9.]+)", r.stdout)
    return (float(t[0]) if t else None, float(m.group(1)) if m else None)


def obey_one(args_tuple):
    rel, pool = args_tuple
    src = f"{pool}/{rel}"
    with tempfile.TemporaryDirectory() as td:
        try:
            nm = _dump(src, "A", [(1, 291)], f"{td}/pm.pdb")
            nk = _dump(src, "A", [(310, 381), (513, 562)], f"{td}/pk.pdb")
            _dump_rna(src, f"{td}/pr.pdb")
        except Exception:
            return None
        mtd = _tm(f"{td}/pm.pdb", _REF["mtd"])[0] if nm else None
        ka1 = _tm(f"{td}/pk.pdb", _REF["ka1"])[0] if nk else None
        rtm, rrmsd = _tm(f"{td}/pr.pdb", _REF["rna"], ["-mm", "1", "-ter", "0"])
    return {"file": rel, "RNA_TM": rtm, "RNA_RMSD": rrmsd, "MTD_TM": mtd, "KA1_TM": ka1}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", type=Path, required=True)
    ap.add_argument("--pool-root", type=Path, required=True)
    ap.add_argument("--cif-dir", type=Path, required=True)
    ap.add_argument("--rna-ref", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--gated-only", action="store_true")
    args = ap.parse_args()

    rows = list(csv.DictReader(args.scored.open(), delimiter="\t"))
    files = [r["file"] for r in rows if (not args.gated_only or r["gate_pass"] == "1")]
    print(f"computing obedience for {len(files)} predictions ({args.jobs} workers) ...")
    work = [(f, str(args.pool_root)) for f in files]
    out = {}
    with ProcessPoolExecutor(max_workers=args.jobs,
                             initializer=_init, initargs=(str(args.cif_dir), str(args.rna_ref))) as ex:
        for i, r in enumerate(ex.map(obey_one, work, chunksize=4)):
            if r:
                out[r["file"]] = r
            if (i + 1) % 300 == 0:
                print(f"  {i+1}/{len(files)} ...", flush=True)

    # merge obedience columns into a new scored table
    cols = list(rows[0].keys()) + ["RNA_TM", "RNA_RMSD", "MTD_TM", "KA1_TM", "obey_flag"]
    with args.out.open("w") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            o = out.get(r["file"], {})
            r = dict(r)
            r.update({k: o.get(k) for k in ("RNA_TM", "RNA_RMSD", "MTD_TM", "KA1_TM")})
            # PROTEIN-domain-distortion flag: a templated domain that DIDN'T land (fold broken
            # by the diffusion/contact-forcing). Floors set well below the clean medians
            # (MTD 0.933, KA1 0.868) to catch genuine distortion, not normal flex.
            # NB: RNA obedience is the DSSR duplex/triple GATE, NOT RNA_TM -- TM-score is
            # length-normalized and severely deflated for a 60-nt 2-chain RNA (a perfect
            # triplex scores only ~0.6), so RNA_TM is a report-only column, never a flag.
            flags = []
            if r.get("MTD_TM") is not None and r["MTD_TM"] < 0.85:
                flags.append("MTD_distorted")
            if r.get("KA1_TM") is not None and r["KA1_TM"] < 0.72:
                flags.append("KA1_distorted")
            r["obey_flag"] = ",".join(flags)
            f.write("\t".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + "\n")

    import statistics as st
    vals = {k: [o[k] for o in out.values() if o.get(k) is not None] for k in ("RNA_TM", "MTD_TM", "KA1_TM")}
    print(f"\nwrote {args.out}")
    for k, v in vals.items():
        if v:
            print(f"  {k}: median {st.median(v):.3f}  mean {st.mean(v):.3f}  "
                  f"min {min(v):.3f}  frac<floor {sum(1 for x in v if x < (0.85 if k=='MTD_TM' else 0.72 if k=='KA1_TM' else 0.80))/len(v):.1%}")
    n_flag = sum(1 for o in out.values() if False)  # placeholder
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
