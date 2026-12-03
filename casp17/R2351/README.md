# R2351: Tetrahymena ribozyme, R1 receptor mutant (CASP17)

## Target

- One RNA chain, 389 nt (submitted as chain `0`). CASP: "Tetrahymena Ribozyme R1 mutant RNA", a human-category
  target (`h NucA`), entry date 2026-05-26. Sequence in `inputs/bare_input.json`.
- The construct is the Tetrahymena group I intron ribozyme with its tetraloop / tetraloop-receptor module swapped
  for a variant: the L5b tetraloop (residues 129-132, GGAA here) docks into a receptor built from residues
  203-208 and 226-231, here the R1 receptor. The rest of the scaffold is the conserved ribozyme fold, which every
  model reproduces.
- Siblings: R2350 (C7.2 receptor), R2352 (IC3), R2353 (Vc2). R2351 differs from R2350 at 20 positions (130 and
  206-228), all in the receptor region.
- The local question is U227 in the receptor. A published Rosetta SWM blind model of the R1 receptor (Das lab,
  2018) leaves it unpaired, and chemical probing (CMCT) shows its N3 is accessible. So the probed state is a
  "bulged" U227 that points out of the receptor.
- Experimental method of the target structure: not known to us. No ground truth was used.

## What CASP holds

| arm | group | models | folder |
|---|---|---|---|
| base | TS488 DASLAB_HHMI_BASE | 1-5 | `base/` |
| server | TS859 DASLAB_AI_HHMI_SRV | 1-5 | `server/` |
| expert | TS820 DASLAB_AI_HHMI | 1-5 | `expert/` |

- Base and server: ten Nucleo models (calibrated_20260424 fleet), relaxed with OpenMM except where Phenix
  arbitration kept the raw model.
- Expert: four Nucleo models and **one non-Nucleo model: TS820_4 is a MassiveFold (AlphaFold3) model**,
  relaxed and formatted by us (`expert/models.tsv`).
- The first-day campaign record says TS820 got a copy of the server bundle. The CASP download says TS820 is the
  later expert bundle of 2026-06-08, and the download wins.

## Inputs (`inputs/`)

- `bare_input.json`: the sequence, RNA only. It is the input of all three arms.
- `R2351_A.a3m`: rMSA, 4,531 sequences, taken from the AWS CASP-pipeline cache. Base and server used it; the
  expert arm's held models used no MSA.
- JohnTBM template search (cutoff 2026-05-27):
  - `concat_jtbm_submission.csv` and `johntbm_manifest.json`: the search output, 5 templates covering all 389
    residues;
  - `A.templates.csv`: the top 4 (6WLS, 7YG9_N, 7YCI, 7XD7, all public PDB entries), fed to the
    template checkpoints A2 and A4 in base and server.
- Fleet specs:
  - `calibrated_20260424.yaml`: the base fleet. Its training-path `description` fields are replaced by a
    note.
  - `calibrated_20260424_msa_both.yaml`: the server fleet, each checkpoint run with MSA on and off.
- `fleet_variant_json/{base,server}/`: the per-checkpoint JSONs fleet_predict wrote and used. Paths are cut to
  file names.
- `expert/`:
  - `R1_swm.cif`: the published SWM model of the R1 receptor, used as the token template, the atom template and
    the ITT supervision. `atom_template_mappings.json` holds the 16-residue map (target 129-132, 203-208,
    226-231 to SWM 150-153, 224-229, 247-252), checked by base identity.
  - `R2351_msa0_tok1_atom1.json`, `R2351_msa0_tok1_atom0.json`: the two permutation-sweep inputs behind models 2
    and 5.
  - `itt_seq.csv`, `itt_coords_motif.csv`: the ITT training example, the sequence plus the 16 SWM motif residues
    with all heavy atoms.
  - `itt_infer_atomtpl.json`: the ITT inference input behind models 1 and 3.

No contacts were used.

## Approach

**Base (TS488).** The frozen standard pipeline, kept as the control:
- MSA on, the JohnTBM 4-slot templates for the two template checkpoints;
- 75 predictions, top 5 by pLDDT with at most one per checkpoint, OpenMM relax, and Phenix clashscore
  arbitration per rank (OpenMM won all five).

The top model is template-free (A1). All five tuck U227 into the receptor.

**Server (TS859).** The same inputs, but the ten-id fleet that runs every checkpoint with MSA on and off:
- 150 predictions, the same top-5 rule;
- the spec's own notes call this the validated pooling strategy at the time.

It picked almost the same models as base (ranks 1-2 are the same checkpoint, seed and sample). Arbitration kept
the raw model at rank 5. At rank 2, OpenMM returned the input unchanged, so TS859_2 is unrelaxed in practice.

**Expert (TS820).** Built over 2026-06-02 to 06-08 around the U227 question.
- *A false start.* The first expert bundles (shared R2350-R2353 folder) scored models against the SWM receptor
  through a residue map that was off by two in the receptor. CASP holds none of them. After the map was fixed
  and checked by base identity, the fleet and all 8,040 MassiveFold (AlphaFold3) models were found to tuck U227
  in. Only models conditioned on the SWM motif flipped it out.
- *First feedback.* The expert favoured a template-conditioned model with the bulged U, as it matched the
  published CMCT probing data. They rejected a grafted model, and they found the tucked-U fleet models acceptable as diversity.
- *Two routes to the bulge.*
  - The atom-template checkpoint, run with the SWM motif as token template and atom template. It bulges U227,
    but further out than the SWM model.
  - Inference-time training (ITT): 20 steps of fine-tuning that checkpoint on the SWM motif, then sampling. It
    put U227 almost on the SWM position (receptor all-atom RMSD 0.77 A, 7/7 receptor pairs).
- *Second feedback.* We sent seven candidates. The expert asked us to keep at most two and to fill the rest
  with models that differ in base pairing, from the fleet or MassiveFold.
- *The final bundle.*
  - Models 1-2: the best ITT model and the best atom-template model, two bulge geometries.
  - Models 3-5: three unbulged models with distinct loop-receptor or stem registers. They were picked from a
    base-pair fingerprint clustering of 2,064 models (151 signatures). Model 3 is an ITT output, model 4 is
    MassiveFold, model 5 is from the atom-template sweep.
