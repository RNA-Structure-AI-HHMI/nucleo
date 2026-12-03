# R2454 inputs

| file | what | used by |
|---|---|---|
| `bare_input.json` | `fleet_predict.py` input: one RNA chain, 22 nt, no ligand, no ions | every pool cell |
| `msa/A.a3m` | the rMSA placed with the target material (1018 sequences including the query). Checked as a3m (query ungapped and equal to the target, width 22, no ragged rows); the check changed nothing, the file is byte-identical to the supplied one. | MSA-on cells: base 2 and 4, expert 1 (the server arm has no MSA-on model) |
| `templates/R2454_regA.templates.csv` | C1' token-3D template, 3 slots (7Q6L model 2, 7Q48 model 9, 7QA2 model 3: the medoid frame of each NMR ensemble), 13 of 22 residues mapped (the 12 core guanines and A16), loops left blank | base 1-4, server 4-5 |
| `atom_templates/atomtpl_input.json` | `predict_rna.py` input for the atom-template arm: the same sequence, `atom_template_cif` (3 slots, 12 core-guanine mappings each) and the token-3D CSV above. Paths rewritten to be relative to this folder; the original used absolute site paths. | server 4 |
| `atom_templates/7Q6L_core.cif`, `7Q48_core.cif`, `7QA2_core.cif` | heavy atoms of the 12 core guanines of each entry's medoid frame (original numbering), cut from the public PDB entries | server 4 |
| `fleet_specs/calibrated_20260424_re0512_msa_both.yaml` | the five re0512 checkpoints, each with MSA on and off (10 cells), as at commit `dev:60` | `calibrated` pool: base 1-5, server 5, expert 1-2 |
| `fleet_specs/exact_balanced_20260723.yaml` | the five exact_balanced_20260723 checkpoints in a 2x2 grid of MSA x template (20 cells), as at commit `dev:60` | `exact_balanced` pool: server 1-3, expert 3-4 |

## How the templates were built

Three NMR structures of the same construct series exist: 7Q6L, 7Q48 and 7QA2 (Sigel laboratory, released 2022-11).
None carries the R2454 sequence; each is 20/22 (90.9 %) identical to it. All three fold tract 2 as G9-G10-G11.
R2454 carries 11A, which removes G11 and forces tract 2 to G8-G9-G10, so a residue-index alignment would shift the
whole tract-2 column by one and import the wrong loop lengths (5/1/4 instead of 4/2/4). The templates were therefore
threaded by tetrad role (column and layer), not by sequence: template G9-G10-G11 maps to R2454 G8-G9-G10, and the
other tracts map by position (`build_register_template.py` and `build_atom_template.py` in `server/scripts/`).

Only measured positions were transferred. The 12 core guanines have an ensemble RMSF of 0.14-1.0 A in the
depositions, the loops (C5, A6, U7, U17, C18) 3-6.7 A, and the paper's restraint table leaves those loop torsions
unrestrained, so loop coordinates are force-field output, not measurement. A16 (RMSF 0.7-1.7 A) is kept in the
token-3D template as an anchor. Three entries, not three frames of one entry, fill the three slots: the core differs
by up to 1.8 A between entries but only 0.2 A between frames of one entry.

All three entries are in the v341 training index (absent from the 2021-09-30 cutoff index). None carries this
sequence, and no R2454 prediction forms all three of their G9-G10-G11 register tetrads; 29 of 990 raw predictions
form one of them, all two-tetrad models that fail the selection gate.

No contacts were used. No ions are modelled: the fold needs two K+ ions, but none of the three deposited
structures contains any heteroatom.
