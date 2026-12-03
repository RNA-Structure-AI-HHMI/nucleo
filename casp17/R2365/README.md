# R2365: the "10-10" GTP aptamer with GTP (CASP17)

## Target

- CASP17 R2365, "RNA-GTP complex". One RNA chain of 60 nt plus one GTP. Released 2026-06-01.
- What it is: aptamer "10-10" from an in-vitro selection for GTP binders (Carothers and Szostak, 2004). R2365 keeps
  the 45-nt functional core of 10-10 exactly and changes only the closing stem.
  - Designed secondary structure: closing stem 1-7 / 54-60; a fixed library cassette at 25-38 (4-bp stem plus a UUCG
    loop); two CA-rich internal loops (8-24 and 39-53) that form the GTP pocket.
  - Not a G-quadruplex. The cassette is shared with the class V GTP aptamer (9HRF), which at first led us to model a
    quadruplex; that was dropped once the 10-10 match was found.
- Ligand: CASP's first SMILES was unparseable and phosphate-free; on 2026-06-02 the organisers set it to GTP
  (`CCD_GTP`). Studies of this aptamer family show that only the guanine base is read.
- Experimental method: not known to us. A 2025 abstract describes crystal structures of 10-10 with GTP: the GTP
  guanine forms a Watson-Crick pair with a cytosine, its Hoogsteen edge is also engaged, the pocket has base triplets
  and quartets, and several adenines are protonated. It does not say which cytosine.

## What CASP holds

All three groups, models 1-5 each; TS820 also has a ligand-pose (LG) file for each model. Every held model traces
exactly to a local file.

| arm | group | date | approach |
|---|---|---|---|
| `base/` | TS488 DASLAB_HHMI_BASE | 06-03 | Frozen checkpoints and selection rule, on the joint run's inputs: one `calibrated_20260424` fleet run (the 10-10 family MSA, a 9HRF template on the cassette only, GTP for the complex checkpoints), top 5 by pLDDT with one pick per checkpoint, OpenMM relax. RNA only. |
| `server/` | TS859 DASLAB_AI_HHMI_SRV | 06-03 | A 150-prediction pool (MSA on and off), all passing a DSSR check of the designed 2D. Three ligand-free models chosen for 3D diversity, plus two ligand-bound models in which the GTP guanine pairs Watson-Crick with C46 or C42. OpenMM relax. RNA only. |
| `expert/` | TS820 DASLAB_AI_HHMI | 06-15 | One model per candidate binding cytosine (C43, C46, C19, C42, C17), each the most tertiary-rich structure at that site that passes a screen built from the abstract. Models 2-5 are Nucleo runs steered by an atom-level G-C template (with contacts, or with an ITT-overfit checkpoint). **Model 1 is a MassiveFold AlphaFold3 model, not Nucleo.** Relaxed with the backbone and GTP restrained. RNA + GTP. |

The campaign records disagree with the download in both directions: the 06-03 records say the AI_HHMI bundle equals
the server bundle, and the 06-15 records say v2 went to both AI groups. CASP holds v2 as TS820 only and the 06-03
bundle as TS859. These records follow the download.

## Why each arm

- **Base** shows what the frozen fleet does with the joint run's inputs. The target was identified as aptamer 10-10
  after a question raised in the joint session about the name of the aptamer in the selection literature. That
  identification led the server and BASE to use a 10-10 family MSA (51 isolates of the original selection, built from
  a FASTA an agent's search found) instead of the automated rMSA, which was shallow and noisy for this designed
  sequence. The template covers only the 14-nt cassette, which is identical in 9HRF; the pocket is left untemplated.
- **Server.** Every prediction already formed the designed 2D, so the only open question was the tertiary pocket.
  The arm spends three slots on different folds and two on pockets that match the published recognition mode. Only
  8 of 60 holo predictions formed a GTP-cytosine Watson-Crick pair (6 of them at C42), and none of the
  confidence-ranked picks did, so the two pocket slots were chosen by geometry.
- **Expert** tried to build pockets that match every clause of the abstract, at each plausible cytosine, because the
  abstract does not name the cytosine. It enumerated seven candidate cytosines in the two internal loops, steered the
  GTP onto each, and screened about 5,100 Nucleo predictions and 8,040 MassiveFold models for the WC pair, stacking
  and pairing counts typical of purines bound in the PDB, and base triplets and quartets. Nucleo favoured C42 and
  AlphaFold3 almost always chose C43, the neighbouring residue, so the bundle weights the 3' loop (three slots) but
  keeps two 5' loop slots.
  - The experts asked for the GTP to stack on both faces as well as pair with the cytosine, and for the pocket to
    match the stacking and pairing counts of purines bound by natural RNAs, with base triplets and quartets.
  - They asked for less regular (A-form) loop nucleotides away from the site, as in conserved aptamer loops, and for
    the non-planar bases in one model to be fixed.
  - They asked to keep the two most elaborate folds (C17 and C19 sites) and one MassiveFold model.
  - The held v2 bundle has both folds and the MassiveFold AlphaFold3 model (model 1). For v2 we swapped C14 for the
    C17 fold and changed the relaxation to free the bases; v1 and v2 have about equal base planarity, and
    OpenStructure's stereochemistry check, used for CASP lDDT, removes no atoms from any of the five models.

## Folder

- `inputs/`: input JSON, the family MSA, the 9HRF cassette template, the atom templates, the expert input JSONs, the
  ITT motif and the fleet specs (`inputs/README.md`).
- `<arm>/RECIPE.md`, `<arm>/scripts/`, `<arm>/submission/` (the held model files; `expert/submission/` also has the
  held `R2365LG820_*` ligand-pose files) and `<arm>/models.tsv`.
