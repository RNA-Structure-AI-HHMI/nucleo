# CASP17 prediction records

This folder records the models our three CASP17 groups submitted and how we made them. Each target folder holds, per
group, the models exactly as CASP holds them, a recipe (commit, checkpoints, flags, seeds, selection, relaxation,
formatting, in order) and the scripts that produced them.

The records document what we ran; they are not pipelines to rerun. We replaced site paths and internal names with
placeholders and left out large inputs, prediction pools and checkpoints that we do not release. Recipe steps the
campaign did not fully record are marked `PARTIAL:`. The campaign ran under the working name RNAnix, which the CASP
files, method texts and checkpoint file names keep.

```
<TARGET>/
  README.md      the target and the approach of each group
  inputs/        sequences, input JSONs, MSAs, templates, constraints and fleet specs of the final runs
  base/ server/ expert/   one folder per group
    RECIPE.md    every step that produced the submitted models
    scripts/     the scripts that produced them
    submission/  the models exactly as CASP holds them
    models.tsv   one row per model: source, confidence, how it was picked
  SHA256SUMS
```

The folder rules are in [FORMAT.md](FORMAT.md).

## The three groups

| folder | CASP group | name | what it is |
|---|---|---|---|
| `base/` | TS488 DASLAB_HHMI_BASE | Nucleo frozen | the CASP fleet with a fixed, confidence-based selection, frozen in May 2026 |
| `server/` | TS859 DASLAB_AI_HHMI_SRV | Nucleo dynamic | the automated Agentic Folding workflow, target by target |
| `expert/` | TS820 DASLAB_AI_HHMI | Nucleo + expert | the workflow iterated with feedback from RNA structure experts (human targets only) |

**Nucleo frozen** runs `fleet_predict.py` with the five fleet checkpoints on the target's MSA, templates and ligands
(seeds 101, 202 and 303), picks five models with at most one per checkpoint by confidence, relaxes them with OpenMM
and writes the CASP format. Each `base/RECIPE.md` lists the inputs and steps a target took beyond this policy.

**Nucleo dynamic** runs the Agentic Folding workflow: a research agent writes a brief on the target, the workflow
builds a larger pool (extra fleets, contacts, atom templates, specialist checkpoints) and selects five models by
target-specific gates and confidence.

**Nucleo + expert** usually starts from the server pool and revises it with expert feedback, which each target's
README summarises. Where TS820 holds the server models again (R2452, M2377), the folder has no `expert/` and
`server/models.tsv` records the copy.

## Targets

The folders cover 25 CASP17 target ids. An R target that CASP cut out of an M target shares the M folder.
Re-issued molecules have their own linked folders: M1377 and M2377, M1435 and M2435, M1439 and M2439.

| folder | CASP ids | molecule |
|---|---|---|
| [R2341](R2341/) | R2341 | HIV-1 RRE core in a tRNA scaffold, 186 nt |
| [R2350](R2350/) | R2350 | Tetrahymena ribozyme, C7.2 mutant, 389 nt |
| [R2351](R2351/) | R2351 | Tetrahymena ribozyme, R1 mutant, 389 nt |
| [R2352](R2352/) | R2352 | Tetrahymena ribozyme, IC3 mutant, 389 nt |
| [R2353](R2353/) | R2353 | Tetrahymena ribozyme, Vc2 mutant, 394 nt |
| [R2365](R2365/) | R2365 | GTP aptamer "10-10", 60 nt + GTP |
| [M1377](M1377/) | M1377 | VEGF165 dimer + 276-nt RNA origami |
| [M2377](M2377/) | M2377v1, M2377v2, R2377v1, R2377v2 | re-issue of M1377 as two RNA conformers |
| [R2387](R2387/) | R2387 | NAD+-II riboswitch, 43 nt + NAD+ |
| [R2390](R2390/) | R2390 | mini NAD+-II riboswitch, 34 nt + NMN |
| [M2415](M2415/) | M2415, R2415s0 | U1 snRNP + 5' splice-site RNA + splicing modulator |
| [M1439](M1439/) | M1439 | group I intron + LAGLIDADG maturase, 372 nt + 277 aa |
| [M2439](M2439/) | M2439, R2439 | re-issue of M1439 |
| [M1435](M1435/) | M1435 | METTL16 + MALAT1 triple helix |
| [M2435](M2435/) | M2435 | re-issue of M1435 |
| [R2429](R2429/) | R2429 | permuted intron-exon precursor of the T4 td group I intron, 345 nt |
| [A2445](A2445/) | A2445 | ensemble target: group IIC intron scaffold + SAMURI, 456 nt |
| [R2452](R2452/) | R2452 | drz-Mtgn-1 HDV-like ribozyme, 51 nt |
| [R2453](R2453/) | R2453 | Bcl-2 RNA G-quadruplex variant, 22 nt |
| [R2454](R2454/) | R2454 | Bcl-2 RNA G-quadruplex variant 2, 22 nt |

The paper scores 19 of these targets: R2341, R2350, R2351, R2352, R2353, R2365, R2377v1, R2377v2, R2387, R2390,
R2415s0, R2429, R2439, R2452, R2454, M2377v1, M2377v2, M2415 and M2439.

## Reading the records

| In the records | Meaning |
|---|---|
| RNAnix | the working name of Nucleo |
| `calibrated_20260424_re0512/A1_complex_no_tpl.pt` | CASP fleet member PDB-1 (`casp_fleet/PDB-1.pt`) |
| `calibrated_20260424_re0512/A4_rnaonly_tpl.pt` | CASP fleet member PDB-2 (`casp_fleet/PDB-2.pt`) |
| `exact_balanced_20260723/.../scgrid_rna_confidence_ema_s6999.pt` | Distilled-1 (`casp_fleet/Distilled-1.pt`) |
| `exact_balanced_20260723/.../shape_m2_confidence_ema_s999.pt` | Distilled-2 (`casp_fleet/Distilled-2.pt`) |
| `exact_balanced_20260723/.../distill_c5_confidence_ema_s3499.pt` | Distilled-3 (`casp_fleet/Distilled-3.pt`) |
| `RNAnix-contactspecialist-base_..._step@7999_ema_0.999.pt` ("contact specialist") | `specialists/contact.pt` |
| `RNAnix-ITT-base_..._step@23999_ema_0.999.pt` ("ITT base", "the atom-template / contact checkpoint") | `specialists/atom_template_contacts.pt` |
| JohnTBM, KamiTBM | the two automated PDB template searches of the campaign |
| environments `nucleo`, `nucleo_openmm`, `nucleo_ost` | the inference, OpenMM and OpenStructure environments |
| `$NUCLEO_REPO`, `$NUCLEO_DATA_ROOT` and other `$` names | placeholders for site paths and tools |
| research agent, critic agent | the agent that wrote a target brief; the agent that reviewed a bundle. Older records call them "expert analysis", "hints" or "the user" |
| expert | the human feedback of the TS820 group. In server and base file names, "expert" names a target-specific workflow run |

## Checking a CASP-format file

Run the validator against the official template from the target page before an upload:

```bash
python scripts/casp_format_check.py <file.pdb> --template <official_template.pdb> [--accepted <known_good.pdb>]
```

It checks the chain rule of the target type (R targets: numeric chains; M and A targets: alphabetic protein chains,
numeric RNA chains) and every atom against the template, and exits 0 on PASS. On a file from `submission/` it reports
the missing AUTHOR and METHOD records, which CASP removed.
