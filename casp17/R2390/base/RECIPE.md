# R2390 base arm (TS488, DASLAB_HHMI_BASE): recipe

The frozen automated policy: one run of the `calibrated_20260424` fleet (MSA on, two NAD+-II C1' templates, NMN given
to every checkpoint), the top 5 by pLDDT with one pick per checkpoint, OpenMM relax of the RNA, a holo relax of the
two models that carry NMN, then two fixes that graft the raw geometry back onto the relaxed 5'-phosphate and puckered
bases. A mixed bundle: models 1 and 4 are RNA + NMN (751 atoms), models 2, 3, 5 are RNA only (729 atoms); CASP
accepted it. Built 2026-06-18 in `projects/CAMPAIGN/`.

## Code

- Inference commit `dev:06` (branch `dev`), from the `gitstate.txt` the fleet script wrote at launch.
  PARTIAL: the gitstate holds only HEAD, branch and date, so any uncommitted diff at launch is not recorded. The
  PROVENANCE names only the branch.
- Campaign commit `dev:55` (same branch, first build) and `dev:56` (the stereochemistry fix that produced the
  held bundle). The scripts in `scripts/` are as of `dev:56`; no later commit changed them. The notes in the
  bundle header name a tag `casp17-r2390-final`; that tag does not exist.
- Environments: `nucleo` (inference, scoring, OpenMM, formatting), `nucleo_openmm` (GAFF holo relax), Phenix 2.0
  (clashscore), DSSR (in the mechanism score). site modules `cuda/12.8 gcc/12.3`, bf16, `H200` (job 151398580).
- Checkpoints: `release_data/checkpoints/calibrated_20260424/{A1_complex_no_tpl,A2_complex_tpl,A3_rnaonly_no_tpl,A3_rnaonly_no_tpl_wildcard,A4_rnaonly_tpl}.pt`.

## Steps

1. **Inputs** (see `../inputs/README.md`).
   - MSA: rMSA (`rmsa_job.sh`, 16 cores, from `inputs/msa/R2390.fasta`) gave `R2390.afa` with 20 sequences; T was
     changed to U to make `inputs/msa/A.a3m`. PARTIAL: the T-to-U conversion is not saved as a script.
   - Templates: a sequence and title search over PDB metadata, run in the agent session for the joint run instead of
     JohnTBM (`scripts/casp_template_search.py` in the repo, keywords
     on NMN / nicotinamide / riboswitch, entries before 2026-06-17) found the NAD+-II family.
     `scripts/build_manual_templates.py --input_json fleet_inputs/R2390/bare_input.json --template 8hb8_A:A:<8HB8.cif>
     --template 8hba_A:A:<8HBA.cif>` wrote `inputs/templates/A.templates.csv`. It imports the aligner from the repo's
     `scripts/kamitbm_search.py`.
2. **Pool (75 predictions).** `scripts/single_fleet.sh` runs `fleet_predict.py` with:
   - fleet spec `inputs/fleet_specs/calibrated_20260424.yaml` (5 checkpoints, MSA on);
   - input `inputs/bare_input_holo.json`, MSA and template CSV from `fleet_inputs/R2390/`;
   - seeds 101, 202, 303; `N_sample` 5; `--top_n 5 --rank_by plddt --max_per_ckpt 1 --postprocess none`.
   - PARTIAL: the `bsub` line is not saved. The `submit_all.sh` in the campaign is a stale copy from R2387 (it lists
     NAD+ specialist jobs), so it is not copied. The job log shows the spec, input and output above.
   - `fleet_predict.py` passed `--inference_dropout True` to `predict_rna.py` by default. That flag was a no-op
     before 2026-10-16, so no dropout was applied; a re-run drops it.
   - The checkpoint id was passed as `--model_name`, so the runs used 4 recycles, not 10 (`num_recycles: 4` in the
     confidence summaries).
3. **Scoring.** `scripts/mechanism_score.py` scored the pool (pseudoknot 7-11::30-34, A24-A28 triplex, P1, NMN
   nicotinamide pocket, chain breaks) into `analysis/mechanism_score.tsv`. The base rule uses only its `plddt_rna`
   column.
4. **Selection.** `scripts/select_top5_r2390.py` (`select_base`): from the base pool only, the highest-`plddt_rna`
   prediction of each checkpoint, ranked by `plddt_rna`. No validity gate. Result: A1 s101/2, A3-wildcard s303/0,
   A3 s202/0, A2 s101/0, A4 s101/0 (`models.tsv`). The same script also wrote a first server selection that was not
   used (see `../server/RECIPE.md`).
5. **RNA relax.** The picks were copied without HETATM lines into `openmm/base/rna_only_inputs/`.
   `scripts/run_openmm_submission.sh` runs `scripts/run_openmm_variant.py --variant openmm_only --model-family v1`
   (OpenMM amber14-all, unrestrained), then `scripts/restore_pdb_atoms_and_bfactors.py` restored the 5'-phosphate and
   the pLDDT B-factors into `openmm/base_full/`. Ranks whose clashscore did not drop were re-run with more
   iterations (`openmm_r2/`, `openmm_rescue/`).
   - The PROVENANCE gives 20 iterations for models 1 and 4 and 500 for models 2, 3 and 5.
   - PARTIAL: these runs were started in the agent session; no log or command line is saved. The copied
     `run_openmm_submission.sh` passes no iteration count, and its default for `--model-family v1` is 100, so the
     first pass was run some other way or with other arguments. Its comment line ("389 nt") is left over from another
     target.
6. **Clash arbitration.** `scripts/run_clash_arbitrate.sh` runs `scripts/clash_arbitrate.py` (Phenix clashscore of
   the raw and the relaxed RNA, keep the lower). The relaxed model won all five ranks (raw 27-56, relaxed 0.0-7.3;
   `clash/phenix_arbitration.tsv`).
7. **Holo relax (models 1 and 4).** `scripts/relax_holo_nmn_bb.py` (env `nucleo_openmm`) relaxed each holo model as a
   complex: the relaxed RNA plus the raw predicted NMN (`holo_relax/in/base_rank0{1,4}.pdb`); NMN parametrised with
   GAFF from its SMILES, bond orders from `inputs/ligand/nmn_template.pdb`; amber14 + GBN2 implicit solvent; RNA
   backbone restrained at 10 kcal/mol/A^2, bases free, NMN at 3 kcal/mol/A^2. The PROVENANCE says 3000
   iterations; the script's default is 1000, so a third argument of 3000 was presumably passed.
   NMN-RNA heavy-atom overlaps below 2.0 A went to 0. The holo relax strips the 5'-phosphate, so
   `restore_pdb_atoms_and_bfactors.py` was run again on each output RNA (`holo_relax/rna_restored/`).
   PARTIAL: the holo relax and the second restore ran in the agent session; no driver is saved.
8. **Stereochemistry fixes (all five models).** We found two problems in the pipeline's output after the first build,
   fixed them and rebuilt:
   - The restore step pastes the raw 5'-phosphate onto the moved residue 1, which stretches the G1 P-O5' bond far
     enough for the OpenStructure sterics check used in CASP lDDT to drop the residue.
     `scripts/idealize_5p_phosphate.py --refined <relaxed RNA> --raw <raw pick>` superposes the raw residue-1 sugar
     (O5', C5', C4') onto the relaxed one and carries the raw phosphate along.
   - The relax puckered some bases (one 0.26 A plane RMSD, several above 0.05 A; the raw predictions are planar).
     `scripts/planarize_bases.py --model <...> --raw <raw pick>` rigid-fits the raw base onto each base with full-base
     plane RMSD of 0.05 A or more.
   - Output: `submissions/casp_upload/ship/base/rank_0N_pdb.pdb`. Checked against the relaxed files, only residue-1
     phosphate atoms and base atoms moved.
   - PARTIAL: the loop that ran these two scripts is not saved. An earlier version of the phosphate fix (rebuild with
     a fixed dihedral) raised clashscores to about 11; it was replaced before the held build.
9. **Formatting.**
   - `scripts/build_casp_submission.py` wrote the RNA-only TS file (chain `0`, 5 models, METHOD from
     `scripts/method_base.txt`).
   - `scripts/add_nmn_to_ts.py` added the relaxed NMN of models 1 and 4 (`holo_relax/out/base_rank0{1,4}.pdb`) only:
     chain `1`, residue name `l01` (the CASP ligand id, confirmed before the build), prime-free names.
   - `scripts/restore_nmn_plddt.py` wrote each NMN atom's predicted pLDDT into its B-factor (the holo relax had set
     them to 0).
   - PARTIAL: the exact command lines of this step are not saved.
   - The local file `projects/CAMPAIGN/submissions/casp_upload/R2390_base.pdb` equals
     `submission/R2390TS488_1..5` atom line for atom line (checked; the audit agrees). It is not copied: it is a
     multi-model file with the registration code in its header.
10. **Checks on the final files** (not part of the build): the OpenStructure sterics check removed 0 atoms in all
    five models (`ost_stereocheck.py`, env `nucleo_ost`); full-base planarity showed no base at 0.05 A or more
    (`base_coplanarity_diag.py`); Phenix clashscore of the RNA 7.3, 4.6, 2.7, 7.3, 0.0; NMN-RNA overlaps 0. These
    numbers are from the PROVENANCE.

## Notes

- DSSR on the held files: models 1-3 have P1 as 2-5::17-20 and the pseudoknot as 11-14::31-34 (the model-preferred
  register, see `../README.md`). Models 4 and 5 (the template checkpoints A2 and A4, pLDDT 74) keep the 11-14::31-34
  helix but have no P1. No base model forms the research-agent-register pseudoknot.
- CASP holds no ligand-pose (LG) file for TS488 on R2390. It holds LG files for the server and expert groups (see
  their recipes).
