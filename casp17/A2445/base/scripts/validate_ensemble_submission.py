#!/usr/bin/env python3
"""Validate a CASP17 ENSEMBLE submission (A2445 gateway rules from target.md) BEFORE upload.

Checks:
  1. 10-100 model files named <target>TS<group>_N (N contiguous 1..K).
  2. Each file: PFRMAT TS / TARGET <target> / MODEL N / PARENT header; ATOM records only (no HETATM);
     RNA chain '0' (A-target RNA-only => NUMERIC chain, per casp_format_check A/R rule); 456 residues
     1..456 with standard AUGC; TER + END present; B-factor column populated (pLDDT).
  3. confidence.txt: exactly one line per model, "<name> <score>", score float in [0,1], names match
     the model files 1:1.
  4. Tarball (if given): contains ./<target>/ with all model files + confidence.txt.

Usage: validate_ensemble_submission.py <submission_dir>/<target>  [--tarball <tgz>] [--target A2445]
"""
import os, sys, re, argparse, tarfile

STD = {"A", "U", "G", "C"}


def check_model(path, target, expect_n):
    errs = []
    lines = open(path).read().splitlines()
    hdr = [l for l in lines if not l.startswith(("ATOM", "HETATM"))]
    txt = "\n".join(hdr)
    if not lines or lines[0].strip() != "PFRMAT TS":
        errs.append("missing/!PFRMAT TS on line 1")
    if not re.search(rf"^TARGET\s+{target}\b", txt, re.M):
        errs.append("missing TARGET")
    m = re.search(r"^MODEL\s+(\d+)", txt, re.M)
    if not m:
        errs.append("missing MODEL")
    elif int(m.group(1)) != expect_n:
        errs.append(f"MODEL {m.group(1)} != expected {expect_n}")
    if not re.search(r"^PARENT", txt, re.M):
        errs.append("missing PARENT")
    if any(l.startswith("HETATM") for l in lines):
        errs.append("HETATM present (RNA-only expected)")
    atoms = [l for l in lines if l.startswith("ATOM")]
    if not atoms:
        errs.append("no ATOM records")
        return errs
    chains = {l[21] for l in atoms}
    if chains != {"0"}:
        errs.append(f"chain(s) {sorted(chains)} != {{'0'}} (A-target RNA must be numeric chain 0)")
    # res 1 MUST carry the 5'-phosphate P/OP1/OP2 as its FIRST atoms — the CASP RNA model check
    # matches atoms positionally against the template (whose res 1 starts P/OP1/OP2); a bare 5'-OH
    # (res 1 starting at O5') mis-registers every atom -> "not found in the template" (iteration_00 bug).
    res1_atoms = [l[12:16].strip() for l in atoms if int(l[22:26]) == 1]
    if res1_atoms[:3] != ["P", "OP1", "OP2"]:
        errs.append(f"res 1 must start with P/OP1/OP2 (5'-phosphate); got {res1_atoms[:3]}")
    resids, resn, bad_b = set(), set(), 0
    for l in atoms:
        resids.add(int(l[22:26]))
        resn.add(l[17:20].strip())
        try:
            if float(l[60:66]) == 0.0:
                bad_b += 1
        except ValueError:
            bad_b += 1
    if resn - STD:
        errs.append(f"non-AUGC resnames: {sorted(resn - STD)}")
    if min(resids) != 1 or max(resids) != 456 or len(resids) != 456:
        errs.append(f"resids not 1..456 contiguous (got {min(resids)}..{max(resids)}, n={len(resids)})")
    if bad_b > 0.5 * len(atoms):
        errs.append(f"B-factor column mostly zero ({bad_b}/{len(atoms)}) — pLDDT not restored")
    if not re.search(r"^TER", "\n".join(lines), re.M):
        errs.append("missing TER")
    if not re.search(r"^END", "\n".join(lines), re.M):
        errs.append("missing END")
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sub_dir", help="the ./<target>/ dir containing model files + confidence.txt")
    ap.add_argument("--target", default="A2445")
    ap.add_argument("--tarball", default=None)
    args = ap.parse_args()

    files = sorted(os.listdir(args.sub_dir))
    models = sorted([f for f in files if re.match(rf"{args.target}TS\d+_\d+$", f)],
                    key=lambda f: int(f.rsplit("_", 1)[1]))
    ok = True
    print(f"== {len(models)} model files in {args.sub_dir} ==")
    if not (10 <= len(models) <= 100):
        print(f"  FAIL: {len(models)} models not in [10,100]"); ok = False
    groups = {f.split("TS")[1].split("_")[0] for f in models}
    if len(groups) != 1:
        print(f"  FAIL: mixed group numbers {groups}"); ok = False
    nums = [int(f.rsplit("_", 1)[1]) for f in models]
    if nums != list(range(1, len(models) + 1)):
        print(f"  FAIL: model numbers not contiguous 1..{len(models)}: {nums}"); ok = False

    for i, f in enumerate(models, 1):
        errs = check_model(os.path.join(args.sub_dir, f), args.target, i)
        if errs:
            ok = False
            print(f"  {f}: " + "; ".join(errs))
    if all(not check_model(os.path.join(args.sub_dir, f), args.target, i)
           for i, f in enumerate(models, 1)):
        print(f"  all {len(models)} model files well-formed (PFRMAT/TARGET/MODEL/PARENT/chain 0/456 res/TER/END/pLDDT-B)")

    # confidence.txt
    cpath = os.path.join(args.sub_dir, "confidence.txt")
    if not os.path.exists(cpath):
        print("  FAIL: confidence.txt missing"); ok = False
    else:
        conf = {}
        for ln in open(cpath):
            ln = ln.strip()
            if not ln:
                continue
            parts = ln.split()
            if len(parts) != 2:
                print(f"  confidence.txt bad line: {ln!r}"); ok = False; continue
            name, sc = parts
            try:
                v = float(sc)
            except ValueError:
                print(f"  confidence.txt non-float score: {ln!r}"); ok = False; continue
            if not (0.0 <= v <= 1.0):
                print(f"  confidence.txt score out of [0,1]: {ln!r}"); ok = False
            conf[name] = v
        mset, cset = set(models), set(conf)
        if mset != cset:
            print(f"  FAIL: confidence.txt names != model files (missing {mset-cset}, extra {cset-mset})"); ok = False
        else:
            print(f"  confidence.txt OK: {len(conf)} entries, scores {min(conf.values()):.2f}..{max(conf.values()):.2f}")

    # tarball
    if args.tarball:
        with tarfile.open(args.tarball) as tf:
            names = tf.getnames()
        want = {f"{args.target}/{f}" for f in models} | {f"{args.target}/confidence.txt"}
        have = {n for n in names if not n.endswith("/")}
        # allow leading ./
        have = {n[2:] if n.startswith("./") else n for n in have}
        if not want <= have:
            print(f"  FAIL: tarball missing {want - have}"); ok = False
        else:
            print(f"  tarball OK: ./{args.target}/ has all {len(models)} models + confidence.txt")

    print("\n" + ("VALID — ready for the format-check upload." if ok else "INVALID — fix the above."))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
