#!/usr/bin/env python3
"""Copy an ACCEPTED A2445 ensemble bundle to a second CASP arm, coordinates byte-identical.

The AI_HHMI (human/expert) arm ships the same structures as AI_HHMI_SRV, so the only per-file change
is the AUTHOR registration code (and the TS<group> in the filename / confidence.txt names). Every
ATOM line is copied verbatim — no re-formatting, no re-numbering — and the copy is asserted
byte-identical to the source on the ATOM records before the tarball is written.

Usage:
  copy_ensemble_arm.py --src submission/iteration_01/A2445 --src-group 859 \
      --dst-group 820 --author <AUTHOR> --out-root submission/ai_hhmi
"""
import os, re, argparse, tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="source ./<target>/ dir (accepted bundle)")
    ap.add_argument("--src-group", required=True)
    ap.add_argument("--dst-group", required=True)
    ap.add_argument("--author", required=True, help="12-digit AUTHOR code for the destination arm")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--target", default="A2445")
    ap.add_argument("--method-sub", nargs=2, metavar=("OLD", "NEW"), default=None,
                    help="literal substring replacement applied to METHOD lines ONLY; asserts it "
                         "fires exactly once per file so a silent no-op or double hit cannot ship")
    args = ap.parse_args()

    src = os.path.join(PROJ, args.src) if not os.path.isabs(args.src) else args.src
    out_root = os.path.join(PROJ, args.out_root) if not os.path.isabs(args.out_root) else args.out_root
    dst = os.path.join(out_root, args.target)
    os.makedirs(dst, exist_ok=True)
    for fn in os.listdir(dst):
        os.remove(os.path.join(dst, fn))

    sp, dp = f"{args.target}TS{args.src_group}", f"{args.target}TS{args.dst_group}"
    models = sorted([f for f in os.listdir(src) if re.match(rf"{sp}_\d+$", f)],
                    key=lambda f: int(f.rsplit("_", 1)[1]))
    if not models:
        raise SystemExit(f"no {sp}_N model files in {src}")

    n_author, n_method = 0, 0
    for f in models:
        new = f.replace(sp, dp)
        out, hits = [], 0
        for ln in open(os.path.join(src, f)):
            if ln.startswith("AUTHOR"):
                out.append(f"AUTHOR {args.author}\n"); n_author += 1
            elif args.method_sub and ln.startswith("METHOD") and args.method_sub[0] in ln:
                out.append(ln.replace(args.method_sub[0], args.method_sub[1])); hits += 1
            else:
                out.append(ln)
        if args.method_sub:
            assert hits == 1, f"{f}: METHOD substitution fired {hits} times, expected exactly 1"
            n_method += hits
        open(os.path.join(dst, new), "w").writelines(out)
        # byte-identity of the coordinates
        a = [l for l in open(os.path.join(src, f)) if l.startswith("ATOM")]
        b = [l for l in open(os.path.join(dst, new)) if l.startswith("ATOM")]
        assert a == b, f"{new}: ATOM records differ from {f}"
    print(f"copied {len(models)} models {sp}_N -> {dp}_N ({n_author} AUTHOR lines rewritten"
          + (f", {n_method} METHOD lines corrected" if args.method_sub else "")
          + "); ATOM records byte-identical")

    # confidence.txt: same scores, renamed model ids
    cin = os.path.join(src, "confidence.txt")
    lines = [ln.strip() for ln in open(cin) if ln.strip()]
    out_lines = []
    for ln in lines:
        name, score = ln.split()
        assert name.startswith(sp + "_"), f"unexpected confidence line: {ln!r}"
        out_lines.append(f"{name.replace(sp, dp)} {score}")
    open(os.path.join(dst, "confidence.txt"), "w").write("\n".join(out_lines) + "\n")
    print(f"confidence.txt: {len(out_lines)} entries, scores unchanged "
          f"({out_lines[0].split()[-1]} .. {out_lines[-1].split()[-1]})")

    tgz = os.path.join(out_root, f"{dp}.tgz")
    with tarfile.open(tgz, "w:gz") as tf:
        tf.add(dst, arcname=args.target)
    print(f"TARBALL: {tgz}")


if __name__ == "__main__":
    main()
