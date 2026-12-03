#!/usr/bin/env python3
"""Build CASP-format TS files for an R-target from a finished pick bundle.

R-target rules (docs/CASP/11_submission_format.md, INV-51/INV-66):
  - every chain ID NUMERIC -> "0"
  - PARENT N/A is CORRECT even though 3D templates were used: a deep-learning input
    feature does not make the prediction template-based in the CASP sense. Review agents
    re-flag this; do not "fix" it.
  - residue 1 MUST carry P/OP1/OP2 (dropping them fails the template atom check, R2452).
    The terminal OP3 is OPTIONAL - accepted both with and without it on earlier CASP17 targets.
  - B-factor column carries per-atom pLDDT; CASP rejects a uniform B column.

Also (re)builds the organizer template skeleton, since the checker needs one: the
skeleton is the standard RNA atom set for the target sequence with zeroed coordinates,
chain "0", residue 1 carrying P/OP1/OP2 and NO OP3 -- which is what the CASP17 target
page shows for these targets.
"""
from __future__ import annotations
import argparse, csv
from pathlib import Path
import gemmi

PROJ = Path(__file__).resolve().parent.parent
SEQ = {"R2453": "GGGCCAUGGGAUGGGGUCUGGG", "R2454": "GGGCCAUGGGAUGGGAUCUGGG"}

# canonical heavy-atom order per base, matching the model's own output ordering
BB = ["P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'"]
BASE = {
    "G": ["N9", "C8", "N7", "C5", "C6", "O6", "N1", "C2", "N2", "N3", "C4"],
    "A": ["N9", "C8", "N7", "C5", "C6", "N6", "N1", "C2", "N3", "C4"],
    "C": ["N1", "C2", "O2", "N3", "C4", "N4", "C5", "C6"],
    "U": ["N1", "C2", "O2", "N3", "C4", "O4", "C5", "C6"],
}


def build_template(target, out):
    seq = SEQ[target]
    lines = [f"REMARK Template for target {target}", "MODEL        1"]
    n = 0
    for i, b in enumerate(seq, start=1):
        for at in BB + BASE[b]:
            n += 1
            el = at[0] if at[0] in "PCNO" else "C"
            lines.append(f"ATOM  {n:5d} {at:<4s} {b:>3s} 0{i:4d}    "
                         f"{0.0:8.3f}{0.0:8.3f}{0.0:8.3f}{1.0:6.2f}{0.0:6.2f}          {el:>2s}")
    lines += ["TER", "ENDMDL", "END"]
    Path(out).write_text("\n".join(lines) + "\n")
    return n


def write_ts(models, target, out_path, author, method_lines, keep_op3=True):
    """models: list of Paths, rank order. Writes one multi-MODEL CASP TS file."""
    out = ["PFRMAT TS", f"TARGET {target}", f"AUTHOR {author}"]
    for ln in method_lines:
        out.append(f"METHOD {ln}")
    out.append("MODEL 1")   # placeholder, replaced per model below
    out = out[:-1]
    for mi, p in enumerate(models, start=1):
        st = gemmi.read_structure(str(p))
        st.setup_entities()
        ch = st[0][0]
        out.append(f"MODEL {mi}")
        out.append("PARENT N/A")
        n = 0
        for ri, res in enumerate(ch, start=1):
            for a in res:
                if a.element.name == "H":
                    continue
                if a.name == "OP3" and not keep_op3:
                    continue
                n += 1
                el = a.element.name.upper()
                out.append(
                    f"ATOM  {n:5d} {a.name:<4s} {res.name.strip():>3s} 0{ri:4d}    "
                    f"{a.pos.x:8.3f}{a.pos.y:8.3f}{a.pos.z:8.3f}"
                    f"{a.occ:6.2f}{a.b_iso:6.2f}          {el:>2s}")
        out.append("TER")
        out.append("ENDMDL")
    out.append("END")
    Path(out_path).write_text("\n".join(out) + "\n")
    return len(models)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, choices=sorted(SEQ))
    ap.add_argument("--bundle", required=True, help="dir with rank_01..05 pdb")
    ap.add_argument("--out", required=True)
    ap.add_argument("--author", default="TBD-AUTHOR-CODE")
    ap.add_argument("--method", default=None, help="file with METHOD text, one line per line")
    ap.add_argument("--no-op3", action="store_true")
    a = ap.parse_args()

    tpl = PROJ / f"templates/{a.target}_casp_template.pdb"
    n = build_template(a.target, tpl)
    print(f"template skeleton: {tpl}  ({n} atoms, chain 0, res1 P/OP1/OP2, no OP3)")

    models = sorted(Path(a.bundle).glob("rank_*.pdb"))
    if len(models) != 5:
        print(f"[warn] expected 5 models, found {len(models)}")
    method = (Path(a.method).read_text().splitlines() if a.method
              else ["Nucleo template-forward fleet; see PROVENANCE.md"])
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    k = write_ts(models, a.target, out, a.author, method, keep_op3=not a.no_op3)
    print(f"wrote {out}  ({k} models)")
    print(f"validate with:\n  python3 $NUCLEO_REPO/scripts/casp_format_check.py "
          f"{out} --template {tpl}")


if __name__ == "__main__":
    main()
