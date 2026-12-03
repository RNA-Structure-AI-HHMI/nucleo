# R2387: NAD+-II riboswitch with NAD+ (CASP17)

## Target

- CASP17 R2387, "RNA in complex with NAD+". One RNA chain of 43 nt plus one NAD+ (`CCD_NAD`); ligand task P. An
  all-groups target: released 2026-06-15, server deadline 2026-06-17, human deadline 2026-06-29.
- Sequence: `GGUGCGUUGCUUCCGAUGACGGCACCUUAAAAACAAUAGGAGA`.
- Experimental method: X-ray (target metadata). No experimental structure of this construct was available to us.
- What it is: an NAD+-II riboswitch aptamer (the pnuC motif), a natural bacterial element. Three searches found the
  same family: a sequence and title search over PDB metadata (an exact 11-nt match to the 2023 NAD+-II crystals 8HBA,
  8HB8, 8GXB, 8GXC, 8HB1, 8HB3, 8I3Z), JohnTBM, and KamiTBM. All parents are older than the target.
  - Its 3' end carries a ribosome-binding site that a pseudoknot (11-14 with 39-42) is expected to hide when NAD+
    binds.
  - It is shorter than every deposited NAD+-II construct (56-61 nt) and lacks their central P1a stem. Our working
    call was the shorter "mini" NAD+-II subclass, which folds as an H-type pseudoknot.
  - The deposited structures recognise NAD+ mainly through its nicotinamide. Two published models of the NAD+-bound
    state disagree on where the adenine half sits.
- The deep homolog MSA (162 sequences) and the deposited parents make the fold well determined. The NAD+ pose is the
  least determined part.

## What CASP holds

All three groups, models 1-5 each. The server and expert groups also have a ligand-pose (LG) file per model, with the
same coordinates as the TS file. The base and server models trace exactly to local files and are all Nucleo
models. The expert models equal, line for line, the five models of our upload file (see `expert/`).

| arm | group | date | approach |
|---|---|---|---|
| `base/` | TS488 DASLAB_HHMI_BASE | 06-16 | Frozen checkpoints and selection rule, on the joint run's inputs: one `calibrated_20260424` fleet run (MSA on, C1' templates 8HBA + 8HB8 found by the workflow's template search, NAD+ given to all checkpoints), top 5 by pLDDT with one pick per checkpoint, OpenMM relax, then a holo relax of the two models with NAD+. Mixed bundle: 2 models with NAD+, 3 RNA only. |
| `server/` | TS859 DASLAB_AI_HHMI_SRV | 06-17 (v3) | Two-axis hedge from a 375-prediction pool. Models 1-3 share the NAD+-II fold with the core quartet U8-G15-A19-A38 and carry three different NAD+ poses; model 1 comes from a specialist run whose atom template covered both the NAD+ pocket and the quartet. Models 4-5 are two alternative folds, one with and one without NAD+. Relax restrained to keep each model's fold (and the quartet on models 1-3). |
| `expert/` | TS820 DASLAB_AI_HHMI | built 06-24 | Our bundle. Model 2 is the server arm's first 06-16 pick (atom-template specialist, seed 101, sample 3); models 1, 4 and 5 come from three inference-time-trained (ITT) checkpoints of 06-19 to 06-23; the source of model 3 is not recorded. Models 1, 2, 4 and 5 got a backbone-restrained holo relax, then the 5'-phosphate and pLDDT were restored. Five models with NAD+. |

Two campaign records disagree with the download: the PROVENANCE says the AI_HHMI arm was never built (CASP holds
TS820 1-5), and one later note names the v2 server bundle (CASP holds v3). These records follow the download.

## Why each arm

- **Base** shows what the frozen fleet does with the family MSA and the two closest parents, found by the workflow's
  template search, as templates. Every checkpoint got the NAD+; the RNA-only checkpoints drop it, so the bundle
  mixes holo and apo models.
- **Server.** 8HBA is so close that it inflates pLDDT on the template checkpoints, so the arm ranked by structure
  rather than confidence.
  - v1 ranked by a mechanism score (pseudoknot, A-tract triplex, P1, nicotinamide pocket). It favoured the NAD+
    pocket specialist runs.
  - The research agent's brief then pointed to a base quartet at the core, of U8, G15, A19 and an adenine it named
    as A36. Checked exactly (DSSR on 8HBA, 8GXB and 8HB3), the quartet is U8-G15-A19-A38 with a U8-A38 reverse
    Watson-Crick anchor; U8-A36 is the common error in our predictions. In the 420-prediction pool of 06-16, 160
    formed the quartet and 177 paired U8 with A36. It depended on the checkpoint: A4 (MSA on or off) and A3 with MSA
    on formed it in 14-15 of 15 samples, A2 in 4-7, A1 with MSA on in 3-4. A1, A3 and A3-wildcard with MSA off, and
    all 45 NAD+-conditioned specialist predictions, never did. None of the five v1 models had it.
  - v2 gated on the quartet and split the slots over the two real uncertainties: three NAD+ poses on the quartet
    fold, and two alternative folds.
  - v2 still had no model with both the quartet and the homolog NAD+ pose. The pocket atom template had not covered
    the quartet residues. Adding them (v3, model 1) gave 15 of 15 quartet-forming predictions with NAD+ 1.1-1.6 A
    from the 8HBA pose.
- **Expert.** We built the bundle and hand-picked its five models: three from inference-time-trained (ITT)
  checkpoints, the server arm's first pick as model 2, and a fleet pick as model 3. We ranked them by the
  mechanism score with pLDDT.

## Folder

- `inputs/`: input JSON, MSA, C1' template CSV, specialist conditioning JSONs and atom templates, fleet specs, the
  NAD+ reference used by the relax scripts.
- `<arm>/RECIPE.md`, `<arm>/submission/` (the held model files, with the held `R2387LG859_*` and `R2387LG820_*`
  ligand-pose files) and `<arm>/models.tsv`; each arm also has `scripts/`.
