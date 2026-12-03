#!/usr/bin/env python3
"""Build the final AI_HHMI bundle after round-3 expert review.

The expert's call (expert_review/feedback.txt, 2026-08-10): keep MODELs 1-4 unchanged,
DROP banked MODEL 5, insert cand_cb in its place -- for its two-domain interface
(P9.1 + P6/P5b), which the expert reads as explaining how protein binding stabilises
both the periphery and the catalytic core.

Two things this script must get exactly right:
  1. CHAIN IDS. M/A targets require protein ALPHABETIC + RNA NUMERIC. The banked file is
     A=protein / 0=RNA; cand_cb.pdb is B=protein / A=RNA (the expert-package convention).
     Mislabelling here is the exact class that got three M1377 submissions rejected.
  2. RECORD ORDER. The banked models write protein first, then RNA. cand_cb writes RNA
     first. Slot 5 is reordered to match.

MODELs 1-4 are copied VERBATIM from the accepted interim -- byte-identical coordinates.

Usage (env nucleo):  python scripts/build_final_r3.py
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
SUB = os.path.join(PROJ, "submission")
INTERIM = os.path.join(SUB, "M2439_DASLAB_AI_HHMI.pdb")
CAND = os.path.join(PROJ, "expert_review", "models", "cand_cb.pdb")
OUT = os.path.join(SUB, "M2439_DASLAB_AI_HHMI_r3.pdb")

# METHOD is rewritten in full rather than inherited. The round-2 block carried claims that
# our own audit had already retracted ("~2300 samples" vs an audited 2,040; a "mutually
# exclusive in 0/451" parenthetical retracted in RUNNING_LOG.md:342, and which the shipped
# bundle now contradicts twice); and it asserted a core-pin that INV-83 showed was silently
# dropped for slots 1-2. Every line below is taken from the run logs, not from prior prose.
# CASP allows 73 chars of content after the "METHOD " tag; checked at the end.
METHOD = [
    "Nucleo (AlphaFold3-style diffusion) with expert-curated conditioning.",
    "I-AniI maturase (277 aa) + AnCOB group IB intron (372 nt), 1:1 RNP.",
    "Protein fold pinned by a token-3D template from 1P8K chain Z (254 of",
    "277 residues, intra-chain slot, so the docking stays free). The intron",
    "fold is predicted from a 3007-sequence rMSA with no intron template.",
    "Checkpoints: models 1, 2, 3 and 5 from an inference-time-trained",
    "contact checkpoint (p@0.95); model 4 from an earlier pool on the",
    "contact-specialist checkpoint (p@0.15).",
    "Cross-chain contact_pairs steered the maturase basic patch (K258/R261/",
    "R265; R261 = conventional R239, Bolduc 2003) onto the RNA; model 5 used",
    "a single R261 contact.",
    "Models 3 and 5 additionally carry a partial RNA token-3D pin (catalytic",
    "core plus the A-rich bulge) and a 130-atom atom-level template over 6",
    "residues (83, 84, 152, 153, 179, 180) derived from 1GID, which installs",
    "the A153 A-minor into P4: token contacts set a motif REGISTER only and",
    "cannot form a specified base pair. Models 1, 2 and 4 received no RNA",
    "template.",
    "2040 samples were generated for round 2 and 1440 for round 3. Models",
    "were ranked on an explicit expert-criteria scorer (P9.1-loop/P7 H-bond;",
    "A152-A153 stacking + A-minor into P4; core RMSD and P1 integrity",
    "including the U30-G41 splice-site wobble; protein contacts to P9.1",
    "300-323 and to 118-147). The bundle spans both A-rich-bulge registers",
    "(A153|C84.G179 and A153|G83.C180) and several distinct docking faces.",
    "Round 3 (expert-curated): slot 5 was replaced on expert review by a",
    "model making typed H-bonds to two separate domains - P9.1",
    "(LYS271:NZ-G300:OP1 2.79 A) and the 118-147 window (ASN97:ND2-A139:O2'",
    "3.00 A) - an interface the reviewer judged most consistent with the",
    "maturase stabilising the periphery and the catalytic core together.",
    "Slots 1-4 are unchanged from the previous submission.",
    "Final models OpenMM amber14 backbone-restrained relaxed; pLDDT retained",
    "in the B-factor column.",
]


def read_models(path):
    """-> (header_lines, [model_body_lines]) where body excludes MODEL/ENDMDL."""
    head, models, cur = [], [], None
    for ln in open(path):
        if ln.startswith("MODEL"):
            cur = []
        elif ln.startswith("ENDMDL"):
            models.append(cur)
            cur = None
        elif ln.startswith("END"):
            continue
        elif cur is not None:
            cur.append(ln)
        else:
            head.append(ln)
    return head, models


def rechain_cand(path):
    """cand_cb (B=protein, A=RNA, RNA first) -> banked convention (A=protein, 0=RNA,
    protein first), atom serials renumbered from 1, TER after each chain."""
    prot, rna = [], []
    for ln in open(path):
        if not ln.startswith("ATOM"):
            continue
        ln = ln.rstrip("\n").ljust(80)[:80]          # normalise to fixed 80-col
        ch = ln[21]
        if ch == "B":                                 # protein
            prot.append(ln[:21] + "A" + ln[22:])
        elif ch == "A":                               # RNA
            rna.append(ln[:21] + "0" + ln[22:])
        else:
            raise SystemExit(f"unexpected chain {ch!r} in {path}")
    out, serial = [], 1
    for block in (prot, rna):
        for ln in block:
            out.append(ln[:6] + f"{serial:5d}" + ln[11:] + "\n")
            serial += 1
        last = block[-1]
        out.append("TER   " + f"{serial:5d}" + " " * 6 + last[17:27] + "\n")
        serial += 1
    return out


def main():
    head, models = read_models(INTERIM)
    if len(models) != 5:
        raise SystemExit(f"expected 5 models in the interim, found {len(models)}")

    # PARENT is written inside each model body in the banked file; reuse slot 4's.
    parent = [l for l in models[3] if l.startswith("PARENT")] or ["PARENT N/A\n"]
    slot5 = parent + rechain_cand(CAND)

    # header: keep the non-METHOD records in place, replace the METHOD block wholesale
    first_method = min(i for i, l in enumerate(head) if l.startswith("METHOD"))
    keep = [l for l in head if not l.startswith("METHOD")]
    new_head = (keep[:first_method] + [f"METHOD {t}\n" for t in METHOD]
                + keep[first_method:])

    bad = [l for l in new_head if l.startswith("METHOD") and len(l.rstrip("\n")) - 7 > 73]
    if bad:
        raise SystemExit("METHOD line over 73 chars of content:\n" + "".join(bad))
    wide = [l for l in new_head if len(l.rstrip("\n")) > 80]
    if wide:
        raise SystemExit("header line over 80 columns:\n" + "".join(wide))

    body = models[:4] + [slot5]
    with open(OUT, "w") as f:
        f.writelines(new_head)
        for i, m in enumerate(body, 1):
            f.write(f"MODEL{i:>9}\n")
            f.writelines(m)
            f.write("ENDMDL\n")
        f.write("END\n")
    print(f"[ok] {OUT}")
    print(f"     slots 1-4 verbatim from the accepted interim; slot 5 = cand_cb, re-chained")


if __name__ == "__main__":
    main()
