# R2453 inputs

Files used by the held base (TS488) and server (TS859) models, and the two expert (TS820) inputs listed below;
`../expert/RECIPE.md` describes the other TS820 inputs.

| file | what | used by |
|---|---|---|
| `bare_input.json` | sequence-only input, one RNA chain `GGGCCAUGGGAUGGGGUCUGGG` | every fleet run (with the MSA and template directory set by environment) |
| `msa/R2453_A.a3m` | the rMSA placed with the target material (710 sequences), canonicalised: T to U, insert columns stripped, query checked against the sequence | MSA-on cells (base 2, 4, 5; server 2) |
| `templates/R2453_regA.templates.csv` | token-3D template, tract 3 = G13-G15; three slots = medoid frames of 7Q6L, 7Q48, 7QA2; core guanines only | base 1, 3; server 3 |
| `templates/R2453_regB.templates.csv` | the same for tract 3 = G14-G16 | base 2, 4 (see the base record note) |
| `templates/R2453_regC14.templates.csv` | the same for the bulged register, tract 3 = G13, G15, G16, G14 unpinned | server 5 |
| `atom_templates/atomtpl_input_R2453_regC14.json` | predict_rna input for the atom-template arm: atom templates plus the regC14 token-3D CSV | server 5 |
| `atom_templates/7Q6L_core.cif`, `7Q48_core.cif`, `7QA2_core.cif` | the twelve core guanines (273 heavy atoms) of each public NMR entry's medoid frame, as atom templates | server 5 |
| `atom_templates/atomtpl_input_R2453_regC15.json` | predict_rna input for the register-C15 atom-template arm: atom templates plus the regC15 token-3D CSV (`R2453_regC15.templates.csv`, not included) | expert 1 (likely source) |
| `atom_templates/input_R2453_regA_core12_nog16.json` | predict_rna input for the register-A ITT sampling: core-12 atom templates without G16 (`*_core_cap16_nog16_s0_full_all.cif`, not included) plus the regA token-3D CSV | expert 4 |
| `fleet_specs/calibrated_20260424_re0512_msa_both.yaml` | the 10-cell calibrated fleet, MSA on and off | base 1-5; server 1-3 |
| `fleet_specs/exact_balanced_20260723.yaml` | the 20-cell fleet (5 checkpoints x MSA x template) | server 4 |

Notes:
- Templates come from public PDB entries 7Q6L, 7Q48 and 7QA2 (same construct series, released 2022-11, 86.4 %
  identity to R2453, none with the target sequence). They are mapped by tetrad role, not by residue index, because the
  11A substitution shifts tract 2 from G9-G11 (templates) to G8-G10 (target). The loops are left blank. All three
  entries are in the v341 training index.
- The fleet specs are copied from commit `dev:60`, the commit the fleets ran at.
- In the atom-template JSON the absolute site paths were shortened to the file names in this folder; the content
  is otherwise as run. The campaign's per-arm copies (`fleet_inputs/<arm>/A.a3m`, `A.templates.csv`) are
  byte-identical to the files here.
- The full PDB entries and the source paper and thesis are not copied.
