# R2351 expert arm (TS820, DASLAB_AI_HHMI): recipe

CASP holds models 1-5 (`submission/R2351TS820_1..5`). Each one has the same atoms, coordinates and B-factors as
MODEL k of our local bundle `submission_top5_initial/R2351_DASLAB_final.pdb` (built 2026-06-08) and as the
per-model files listed in `models.tsv` (checked again for this record). The local bundle is not copied: it is one
multi-model file, not byte-identical to the per-model files CASP holds, and its header carries our registration
line. A root copy `R2351_DASLAB_final.pdb` in the same campaign has the same atoms and an older METHOD text.

The campaign records name three other bundles as "the submission" at various points (`submission/`,
`submission_hedge/`, and the first-day TS820 copy of the server bundle). CASP holds none of them, except that
hedge model 1 is the same file as TS820_2. The download wins.

Four of the five models are Nucleo. **Model 4 is not Nucleo: it is a MassiveFold (AlphaFold3) model.**

## Code

- No single commit produced this arm. The bundle and its scripts were committed afterwards in `dev:37`
  (2026-06-11, branch `dev`).
- Permutation sweep (models 2, 5): 2026-06-06, HEAD `dev:39` on branch `dev`
  (from the sweep's GITSTATE line). PARTIAL: whether the working tree had uncommitted changes is not recorded.
- ITT (models 1, 3): 2026-06-08 01:00-01:30, same branch. PARTIAL: it ran from the working tree; the ITT code
  (the `itt_motif` train set and its loader) was committed later that morning as `dev:38`.
- Envs: `nucleo` for inference and ITT; `nucleo_openmm` for the OpenMM relaxes.

## Checkpoints

- `release_data/checkpoints/RNAnix-ITT-base_MSA_3DT_atomT_contact_fromscratch_p@0.95_step@23999_ema_0.999.pt`:
  the atom-template / contact checkpoint (v341_3cond, template-leak p 0.95, step 23999, EMA). The jobs loaded it
  from its training folder (`23999_ema_0.999.pt`); the release copy has the same size and was
  made on 2026-06-08. Used directly for models 2 and 5, and as the ITT starting point for models 1 and 3.
- ITT checkpoints (not released): `itt_C_atomtpl_lr3e-4_20260608_010100/checkpoints/19.pt` (model 1) and
  `itt_C_atomtpl_lr1e-4_20260608_010105/checkpoints/14.pt` (model 3), 4.2 GB each, in the campaign folder.
- No fleet checkpoint produced a held model.

## Shared inputs

- Sequence: `inputs/bare_input.json` (389 nt). No MSA in any held model.
- Receptor reference: the published Rosetta SWM blind model of the R1 tetraloop receptor (model 1 of the R1 set
  in the 2018 Science Advances paper on blind prediction of noncanonical RNA structure, Das lab; data at the
  Stanford Digital Repository, purl fq893cm4516). It is a model, validated there by chemical mapping and
  compensatory mutations, not an experimental structure. Copied as `inputs/expert/R1_swm.cif`. Residue map, target -> SWM
  numbering, checked by base identity (16/16): loop 129-132 -> 150-153, receptor strand 1 203-208 -> 224-229,
  strand 2 226-231 -> 247-252 (`inputs/expert/atom_template_mappings.json`). The SWM model leaves U227 unpaired
  (the "bulged U").

## Steps, in order

### A. Atom-template permutation sweep (models 2 and 5)

1. Inputs. `scripts/build_permutation_inputs.py` wrote 8 JSONs (MSA x token template x atom template, on/off).
   The token template and the atom template are both the 16-residue SWM motif. The two cells that gave held
   models are in `inputs/expert/` (paths cut to file names): `R2351_msa0_tok1_atom1.json` (model 2) and
   `R2351_msa0_tok1_atom0.json` (model 5).
2. Inference. `scripts/submit_permutations.sh` -> `scripts/single_perm.sh`, one H200 job per cell (jobs
   150669570-150669578): `runner/predict_rna.py --model_name 23999_ema_0.999 --seeds 101,202,303
   --sample_diffusion.N_step 200 --sample_diffusion.N_sample 8 --max_atom_templates 3 --use_msa False
   --data.template.enable_3D True --data.template.enable_atom_template True
   --data.template.atom_template_inject_mode both --inference_dropout True --load_strict False` (contact, 2D, 1D
   off). 24 predictions per cell.
   - `--inference_dropout True` was a no-op at the time. A re-run drops the flag (refused since 2026-10-24).
   - A checkpoint id as `--model_name` meant 4 recycles. A matching re-run passes `--model.N_cycle 4`.
3. Screen. `scripts/screen_perm.py` (uses `scripts/screen_bulge.py`) scored every prediction: all-atom receptor
   RMSD to the SWM model, U227 pairing, U227 N3 solvent accessibility (the chemical-probing proxy), receptor
   pair recall. Only cells with the token template gave bulged models.
4. Model 2. The four best bulged models were staged to `atom_template/bulged_relax/relax_in/`; rank 1
   (msa0_tok1_atom1, seed 202 sample 2; receptor RMSD 1.95 A, N3 19.1 A^2) is model 2. `scripts/relax_bulged.sh`
   ran `run_openmm_variant.py --variant openmm_only --model-family v1 --openmm-iter 100` and
   `restore_pdb_atoms_and_bfactors.py`. PARTIAL: the staging command is not recorded, and the relax log shows the
   first restore attempt failing on a wrong path; the restored files were written a minute later, presumably by
   the corrected script that is on disk and copied here.

### B. Inference-time training (models 1 and 3)

5. Supervision. `scripts/build_corrected_motif.py` wrote `itt_seq.csv` (copied as `inputs/expert/itt_seq.csv`)
   and `coords_motif.csv` (copied as `inputs/expert/itt_coords_motif.csv`): the 16 SWM motif residues with all
   heavy atoms, including all 8 U227 base atoms.
6. Training. `scripts/submit_itt.sh` -> `scripts/train_itt.sh`, six H200 jobs (150881156-150881161). The held
   models come from candidate C: start from the p@0.95 checkpoint, motif atoms fed as atom-template input during
   training (`leak_atom_template_probability 1.0`, `atom_template_reveal_all true`, `atom_template_noise_std 0.0`,
   inject both, `max_atom_templates 3`). `runner/train_rna.py --model_name protenix_base_default_v1.0.0
   --load_params_only true --lr_scheduler constant --lr {3e-4, 1e-4} --warmup_steps 1 --max_steps 20
   --checkpoint_interval 5 --loss.weight.alpha_diffusion 4.0` (smooth lDDT, distogram, confidence weights 0),
   train set `itt_motif` only, crop 1024, EMA off, MSA / token template / chemical mapping off.
   Checkpoints at steps 4, 9, 14, 19.
7. Inference. `scripts/submit_infer.sh` -> `scripts/infer_itt.sh` (C runs with atom-template input: jobs
   150881183 lr 3e-4, 150881187 lr 1e-4): steps 9, 14, 19; `--seeds 101,202 --sample_diffusion.N_sample 3
   --inference_dropout False --use_msa False --data.template.enable_3D False
   --data.template.enable_atom_template True --max_atom_templates 3
   --data.template.atom_template_inject_mode both`, input `inputs/expert/itt_infer_atomtpl.json`. The step number
   as `--model_name` meant 4 recycles.
8. Score and relax. `scripts/score_itt.py` scored all 144 ITT predictions against the SWM model. The five best
   ITT models (four from candidate C, one from B) were OpenMM-relaxed (openmm_only, v1, 100 iterations) and restored into
   `expert_review/relaxed/restored/`; rank 1 (seed 202 sample 2; receptor RMSD 0.77 A, 7/7 receptor pairs, U227
   bulged) is model 1. PARTIAL: the relax and restore commands for this folder are not recorded.

### C. Expert review and the diversity picks (models 3, 4, 5)

9. Review. Seven relaxed candidates (2 ITT, 2 atom-template bulged, 3 unbulged fleet models) went to the expert.
   The expert asked to keep at most two and to fill the other three for diversity of base pairing, from the
   fleet or MassiveFold. We kept ITT rank 1 (model 1) and atom-template rank 1 (model 2).
10. Clustering. `scripts/bp_cluster.py` fingerprinted the receptor base pairs (base-atom contacts < 3.3 A among
    the 16 core residues) of 2,064 models: the permutation sweep, the ITT pool, the expert-folder diverse fleet
    pool, and every fifth of the 8,040 MassiveFold CIFs. 151 distinct signatures; each cluster's representative
    is its lowest receptor-RMSD member. Three representatives with distinct docking or stem registers were
    picked by hand: cluster 6 (model 3, an ITT C lr 1e-4 step 14 model), cluster 0 (model 4, MassiveFold) and
    cluster 11 (model 5, permutation cell msa0_tok1_atom0, seed 202 sample 5).
11. Relax. The three were staged into `diversity_review/relax_in/` (the MassiveFold CIF converted to PDB in the
    Nucleo atom order), OpenMM-relaxed (openmm_only, v1) and restored into `diversity_review/restored/`.
    PARTIAL: the staging, CIF conversion, relax and restore commands are not recorded.
12. Model 4 confidence. Relaxation lost the AlphaFold3 pLDDT; it was read back from the source CIF and written as
    B-factor (37.7-90.1) into `submission_top5_initial/model_4_unbulged_shiftedstem.pdb`. PARTIAL: the command is
    not recorded.
13. Formatting. `scripts/build_casp_submission.py` (the copy from an earlier CASP17 campaign; same file as the base and
    server arms' copy) with `submission_top5_initial/method.txt` wrote the 5-model bundle (chain `0`, 8,324
    atoms per model, 5'-phosphate, pLDDT in B-factor). PARTIAL: the command line is not recorded; the
    registration argument is left out here.
14. QA recorded: 0 backbone breaks and no heavy-atom pairs under 2.0 A in any model. PARTIAL: no Phenix
    clashscore was run on the final five, and whether the expert approved this exact composition before upload is
    not recorded (the bundle was matched to the CASP file on 2026-06-09).

## Notes

- The records call models 3 and 5 "fleet" models. Model 3 is an ITT checkpoint output and model 5 comes from the
  atom-template checkpoint's permutation sweep (audit; re-checked here at 0.000 A).
- A global-fold check added after the upload (kissing loop 56-60 / 326-330 formed, TM-score to the apo wild-type
  ribozyme 7EZ0 above 0.95) passes models 1, 2, 3 and 5 (TM 0.96-0.97). Model 4 has the kissing loop but TM
  0.873: its scaffold departs from the conserved fold.
