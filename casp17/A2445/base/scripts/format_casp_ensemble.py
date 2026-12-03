#!/usr/bin/env python3
"""Stage 7: format the relaxed A2445 ensemble into the CASP17 ENSEMBLE submission.

Per the A2445 gateway instructions: one CASP-TS file per conformation named A2445TS<grp>_N, all in
a dir ./A2445/, plus confidence.txt (one line "A2445TS<grp>_N <score>" per model), tarred+gzipped
as A2445TS<grp>.tgz.

Each model file = standard CASP TS:
  PFRMAT TS / TARGET A2445 / MODEL <N> / PARENT N/A / ATOM... (RNA chain '0', numeric per A/R rule) /
  TER / END. B-factor column carries pLDDT (from the relaxed+restored model).

Model number N = confidence rank (1 = most confident), from ensemble/selected.tsv.

Usage: format_casp_ensemble.py [--group 597]
"""
import os, csv, argparse, tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
ENS = os.path.join(PROJ, "ensemble")


def read_atoms(pdb):
    """Yield ATOM lines (RNA). Ignore HETATM/TER/END."""
    for ln in open(pdb):
        if ln.startswith("ATOM"):
            yield ln.rstrip("\n")


def write_ts(model_pdb, out_path, target, group, model_no, author=None, method=None):
    lines = [f"PFRMAT TS", f"TARGET     {target}"]
    if author:
        lines.append(f"AUTHOR {author}")           # 12-digit das registration code
    if method:
        # wrap into <=78-char METHOD lines (CASP prefers METHOD lines within the 80-col width)
        import textwrap
        for chunk in textwrap.wrap(method, width=71):
            lines.append(f"METHOD {chunk}")
    lines += [f"MODEL     {model_no}", "PARENT     N/A"]
    n = 0
    for ln in read_atoms(model_pdb):
        n += 1
        # renumber atom serial, force chain '0' (col 22, index 21)
        serial = f"{n:>5}"
        ln = ln[:6] + serial + ln[11:]
        ln = ln[:21] + "0" + ln[22:]
        lines.append(ln)
    lines += ["TER", "END", ""]
    open(out_path, "w").write("\n".join(lines))
    return n


def main():
    ap = argparse.ArgumentParser()
    # NOT TS597. Provide the das server's numeric TS group (filename) + AUTHOR registration code.
    # das AUTHOR codes: BASE <AUTHOR> | AI_HHMI_SRV <AUTHOR> | AI_HHMI <AUTHOR>.
    ap.add_argument("--group", required=True, help="numeric CASP group for the filename A2445TS<group>_N")
    ap.add_argument("--author", default=None, help="12-digit das AUTHOR registration code")
    ap.add_argument("--method", default=None, help="one-line METHOD description")
    ap.add_argument("--target", default="A2445")
    ap.add_argument("--selected", default=os.path.join(ENS, "selected.tsv"))
    ap.add_argument("--final-dir", default=os.path.join(ENS, "final"))
    ap.add_argument("--exclude", default="", help="comma-separated selected ranks to DROP (e.g. failed QC); survivors renumbered contiguously 1..K")
    ap.add_argument("--out-root", default=os.path.join(PROJ, "submission"),
                    help="root for <target>/ dir + tarball (use an iteration_NN dir for staged checks)")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.selected), delimiter="\t"))
    rows.sort(key=lambda r: int(r["rank"]))
    sub_root = args.out_root
    os.makedirs(sub_root, exist_ok=True)
    sub_dir = os.path.join(sub_root, args.target)
    os.makedirs(sub_dir, exist_ok=True)
    # clear stale
    for fn in os.listdir(sub_dir):
        os.remove(os.path.join(sub_dir, fn))

    prefix = f"{args.target}TS{args.group}"
    exclude = {int(x) for x in args.exclude.split(",") if x.strip()}
    conf_lines = []
    M = 0  # contiguous submission model number
    for r in rows:
        rank = int(r["rank"])
        if rank in exclude:
            continue
        model_pdb = os.path.join(args.final_dir, f"model_{rank:02d}.pdb")
        if not os.path.exists(model_pdb):
            print(f"  !! missing relaxed model_{rank:02d}.pdb — SKIP"); continue
        M += 1
        name = f"{prefix}_{M}"
        natoms = write_ts(model_pdb, os.path.join(sub_dir, name), args.target, args.group, M,
                          author=args.author, method=args.method)
        conf = float(r["confidence"])
        conf_lines.append(f"{name} {conf:.2f}")
        if M <= 3 or M == len(rows) - len(exclude):
            print(f"  {name} (from rank {rank}): {natoms} atoms, confidence {conf:.2f}")
    if exclude:
        print(f"  excluded ranks {sorted(exclude)}; {M} models renumbered contiguously 1..{M}")

    open(os.path.join(sub_dir, "confidence.txt"), "w").write("\n".join(conf_lines) + "\n")
    print(f"\nwrote {len(conf_lines)} model files + confidence.txt -> {sub_dir}")

    # tarball: tar -czf A2445TS597.tgz ./A2445   (paths relative to submission/)
    tgz = os.path.join(sub_root, f"{prefix}.tgz")
    with tarfile.open(tgz, "w:gz") as tf:
        tf.add(sub_dir, arcname=args.target)
    print(f"TARBALL: {tgz}")
    print(f"\nConfidence spread: {conf_lines[0].split()[-1]} (top) .. {conf_lines[-1].split()[-1]} (tail)")
    print("Sanity: model count =", len(conf_lines), "(CASP requires 10-100)")


if __name__ == "__main__":
    main()
