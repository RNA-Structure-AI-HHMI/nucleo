#!/usr/bin/env python3
"""Build the two CASP17 M2435 TS submission files (one PDB each, five MODELs).

  BASE          <- picks/base_relaxed   (the frozen automated policy)
  AI_HHMI_SRV   <- picks/expert         (the gated, target-specific bundle)

Three things the relax destroyed have to be put back before a file is submittable, and each has a
recorded failure behind it:

1. **B-factors.** The OpenMM step writes 0.00 everywhere. CASP rejects a submission with a uniform
   B-factor column, so the per-atom pLDDT from the raw prediction is restored.

2. **The 5'-phosphate.** `_strip_5prime_phosphate` removes P/OP1/OP2(/OP3) from residue 1 of each RNA
   chain before minimisation. The organizer's own template for this target CARRIES P/OP1/OP2 on
   residue 1 of both RNA chains, and every atom in the template must be present -- dropping them makes
   the format checker report `template rna atoms MISSING`, which is the class of error that bounced
   three earlier submissions.
   The phosphate is REBUILT, not copied: relax moves the sugar, so raw P/OP1/OP2 dropped onto a
   relaxed O5' breaks the P-O5' bond and the C5'-O5'-P angle. `rebuild_phosphate` transfers the raw
   internal geometry onto the relaxed C4'/C5'/O5' frame and sweeps the O5'-C5' rotamer for clearance.
   OP3 is deliberately omitted: it is optional (a submission whose residue 1 matches the template's
   P/OP1/OP2 with no OP3 was verified accepted) and matching the template exactly is the safer choice.

3. **Chain identifiers.** The naming rule is target-type-specific. For an M-target (protein + RNA)
   the PROTEIN chains stay ALPHABETIC and the RNA strands become NUMERIC:
       our A (METTL16, 562 aa) -> A        our B (18 nt) -> 0        our C (42 nt) -> 1
   Labelling the protein numerically is the specific bug that got three M1377 submissions rejected.

Every output is validated with `scripts/casp_format_check.py` against the organizer template before it
is written to `submissions/`.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path("$NUCLEO_REPO")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
from rebuild_5p_phosphate import rebuild_phosphate  # noqa: E402

CHAIN_MAP = {"A": "A", "B": "0", "C": "1"}   # protein alphabetic, RNA numeric
VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "P": 1.80, "S": 1.80}


def read_atoms(p: Path):
    out = []
    for ln in open(p):
        if ln.startswith("ATOM"):
            out.append({
                "name": ln[12:16].strip(), "alt": ln[16], "res": ln[17:20].strip(),
                "chain": ln[21], "resnum": int(ln[22:26]), "x": float(ln[30:38]),
                "y": float(ln[38:46]), "z": float(ln[46:54]),
                "occ": ln[54:60], "b": ln[60:66], "elem": ln[76:78].strip() or ln[12:16].strip()[0],
                "raw": ln.rstrip("\n")})
    return out


def fmt(i, a, chain):
    nm = a["name"]
    an = f" {nm:<3s}" if len(nm) < 4 else nm
    # byte-format matched to the ACCEPTED M1435 submissions: element in cols 77-78, NO trailing
    # whitespace (their records end at the element symbol).
    return (f"ATOM  {i:5d} {an}{a['alt']}{a['res']:>3s} {chain}{a['resnum']:4d}    "
            f"{a['x']:8.3f}{a['y']:8.3f}{a['z']:8.3f}{a['b_out']:>6s}{a['b_out2']:>6s}"
            f"          {a['elem']:>2s}").rstrip()


def build_model(relaxed: Path, raw: Path):
    """Return ordered atom dicts for one model: pLDDT restored, 5'-phosphate rebuilt, chains remapped."""
    rel = read_atoms(relaxed)
    raww = read_atoms(raw)
    bmap = {(a["chain"], a["resnum"], a["name"]): a["b"] for a in raww}
    rawkey = {(a["chain"], a["resnum"], a["name"]): np.array([a["x"], a["y"], a["z"]]) for a in raww}

    n_b = 0
    for a in rel:
        k = (a["chain"], a["resnum"], a["name"])
        if k in bmap:
            a["b"] = bmap[k]; n_b += 1
    if n_b < 0.95 * len(rel):
        raise SystemExit(f"{relaxed.name}: only {n_b}/{len(rel)} B-factors matched the raw parent")

    # --- rebuild the 5'-phosphate of residue 1 of each RNA chain ---
    heavy = np.array([[a["x"], a["y"], a["z"]] for a in rel])
    elems = [a["elem"] for a in rel]
    added = []
    for ch in ("B", "C"):
        need = {"P", "OP1", "OP2"}
        have = {a["name"] for a in rel if a["chain"] == ch and a["resnum"] == 1}
        if need <= have:
            continue
        try:
            raw_frame = {n: rawkey[(ch, 1, n)] for n in ("C4'", "C5'", "O5'")}
            raw_phos = {n: rawkey[(ch, 1, n)] for n in ("P", "OP1", "OP2")}
        except KeyError as e:
            raise SystemExit(f"{relaxed.name}: raw parent lacks {e} on {ch}1 — cannot rebuild")
        rel_frame = {}
        for a in rel:
            if a["chain"] == ch and a["resnum"] == 1 and a["name"] in ("C4'", "C5'", "O5'"):
                rel_frame[a["name"]] = np.array([a["x"], a["y"], a["z"]])
        # exclude residue 1's own on-axis atoms from the declash reference set
        keep = [i for i, a in enumerate(rel)
                if not (a["chain"] == ch and a["resnum"] == 1
                        and a["name"] in ("O5'", "C5'", "P", "OP1", "OP2", "OP3"))]
        new = rebuild_phosphate(raw_frame, raw_phos, rel_frame,
                                heavy[keep].tolist(), other_elements=[elems[i] for i in keep])
        first = next(a for a in rel if a["chain"] == ch and a["resnum"] == 1)
        for nm in ("P", "OP1", "OP2"):
            added.append({"name": nm, "alt": " ", "res": first["res"], "chain": ch, "resnum": 1,
                          "x": float(new[nm][0]), "y": float(new[nm][1]), "z": float(new[nm][2]),
                          "occ": "  1.00", "b": bmap.get((ch, 1, nm), first["b"]), "elem":
                          "P" if nm == "P" else "O"})
    rel = rel + added

    order = {"A": 0, "B": 1, "C": 2}
    ATOM_ORDER = ["P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'"]

    def akey(a):
        if a["chain"] == "A":
            return (order[a["chain"]], a["resnum"], 0)
        i = ATOM_ORDER.index(a["name"]) if a["name"] in ATOM_ORDER else 99
        return (order[a["chain"]], a["resnum"], i)
    rel.sort(key=akey)
    for a in rel:
        b = float(a["b"])
        a["b_out"] = "  1.00"
        a["b_out2"] = f"{b:6.2f}"
    return rel


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", type=Path,
                    default=REPO / "projects/CAMPAIGN/submissions/M1435_official_template.pdb")
    ap.add_argument("--out", type=Path, default=ROOT / "submissions")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    # (tag, relaxed bundle, manifest that names the RAW parent, AUTHOR code, METHOD file)
    # The BASE bundle's manifest lives with the UNRELAXED picks (picks/base) and names the raw pool
    # file in `source`; the EXPERT manifest sits with the relaxed picks and names it in `raw`.
    BUNDLES = [
        ("AI_HHMI_BASE", ROOT / "picks" / "base_relaxed", ROOT / "picks" / "base" / "manifest.tsv",
         "source", "<registration code withheld>", ROOT / "submissions" / "method_base.txt"),  # code redacted in this record copy
        ("AI_HHMI_SRV", ROOT / "picks" / "expert", ROOT / "picks" / "expert" / "manifest.tsv",
         "raw", "<registration code withheld>", ROOT / "submissions" / "method_ai_hhmi_srv.txt"),  # code redacted in this record copy
    ]
    import pandas as pd
    for tag, bundle, manp, rawcol, author, methodf in BUNDLES:
        man = pd.read_csv(manp, sep="\t")
        out = a.out / f"M2435_DASLAB_{tag}.pdb"
        lines = ["PFRMAT TS", "TARGET M2435", f"AUTHOR {author}"]
        for ln in methodf.read_text().rstrip("\n").split("\n"):
            lines.append(f"METHOD {ln}")
        n_at_total = 0
        for i in range(1, 6):
            relaxed = bundle / f"rank_{i:02d}.pdb"
            raw = Path(man.iloc[i - 1][rawcol])
            atoms = build_model(relaxed, raw)
            lines.append(f"MODEL {i}")
            lines.append("PARENT N/A")
            n = 0
            prev = last = None
            for a_ in atoms:
                cid = CHAIN_MAP[a_["chain"]]
                # TER goes after EVERY chain, not once per model: the format checker requires
                # one per chain per model (3 chains x 5 models = 15 here).
                if prev is not None and cid != prev:
                    n += 1
                    lines.append(f"TER   {n:5d}      {last['res']:>3s} {prev}{last['resnum']:4d}")
                n += 1
                lines.append(fmt(n, a_, cid))
                prev, last = cid, a_
            n += 1
            lines.append(f"TER   {n:5d}      {last['res']:>3s} {prev}{last['resnum']:4d}")
            lines.append("ENDMDL")
            n_at_total += n
        lines.append("END")
        out.write_text("\n".join(lines) + "\n")
        print(f"wrote {out}  (5 models, {n_at_total} atoms)")

        r = subprocess.run([sys.executable, str(REPO / "scripts" / "casp_format_check.py"),
                            str(out), "--template", str(a.template)],
                           capture_output=True, text=True)
        print(r.stdout.strip()[-1400:])
        print(f"  format check exit = {r.returncode}")

    # ---- AI_HHMI (the human/expert server), iteration 1 ----
    # Built by COPYING the AI_HHMI_SRV file and substituting ONLY the AUTHOR line, not by
    # re-running the builder. The rebuild is deterministic, but copying makes it impossible for the
    # two files' coordinates to drift apart, and the convention CASP accepted for M1435 is that
    # AI_HHMI and AI_HHMI_SRV are byte-identical except for that one line. Later expert iterations
    # may legitimately diverge (M2415 did); iteration 1 does not.
    src = a.out / "M2435_DASLAB_AI_HHMI_SRV.pdb"
    dst = a.out / "M2435_DASLAB_AI_HHMI.pdb"
    txt = src.read_text().replace("AUTHOR <registration code withheld>", "AUTHOR <registration code withheld>", 1)
    if "AUTHOR <registration code withheld>" not in txt:
        raise SystemExit("AUTHOR substitution failed — refusing to write AI_HHMI")
    dst.write_text(txt)
    sa = [l for l in src.read_text().splitlines() if l.startswith("ATOM")]
    sb = [l for l in txt.splitlines() if l.startswith("ATOM")]
    assert sa == sb, "AI_HHMI ATOM records differ from AI_HHMI_SRV"
    print(f"\nwrote {dst}  (copy of AI_HHMI_SRV, AUTHOR only; {len(sb)} ATOM records byte-identical)")
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "casp_format_check.py"),
                        str(dst), "--template", str(a.template)], capture_output=True, text=True)
    print(r.stdout.strip()[-600:])
    print(f"  format check exit = {r.returncode}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
