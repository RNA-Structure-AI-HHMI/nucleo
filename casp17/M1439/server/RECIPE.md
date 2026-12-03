# M1439 server arm (TS859, DASLAB_AI_HHMI_SRV): recipe

The same protein fold pin and RNA MSA as the base arm, plus three cross-chain contacts that steer the maturase
C-terminal basic patch onto the intron's P4-P6 domain, run on the contact-specialist checkpoint. Because the exact
register of the patch on that domain is unknown, five configurations each steer it to a different register, and
the five models are chosen to span them. Built 2026-07-14..15 in `projects/CAMPAIGN/` (bundle
"v5h"), uploaded 2026-07-15. CASP holds models 1-5; they match `submission/M1439_DASLAB_AI_HHMI_SRV_v5h.pdb`
atom for atom (audit: reproduced, same order). The unsuffixed `M1439_DASLAB_AI_HHMI_SRV.pdb` (v3) and the v4 / v5c
candidates were never held.

## Code

- Branch `dev`, same state as the base arm: HEAD `dev:12` plus an uncommitted working tree whose
  `nucleo/data/infer_data_pipeline_rna.py` matches `dev:13` by log line numbers; nearest commit `dev:14`.
  PARTIAL: no git state stamped at launch.
- Environments: `nucleo` (inference, selection), `nucleo_openmm` (relax).
- Checkpoint: `release_data/checkpoints/RNAnix-contactspecialist-base_MSA_3DT_atomT_contact_fromscratch_p@0.15_step@7999_ema_0.999.pt`
  (a base model trained from scratch with MSA, token-3D template, atom-template and contact inputs; contact
  dropout 0.15; EMA 0.999; step 7999). It is beyond the fleet and is released as the contact specialist. It loads through an
  unregistered `--model_name` (base config, non-strict load).

## Steps

1. **Sequences, RNA MSA, protein pin.** As base steps 1-3: `inputs/sequences/`, `inputs/msa/M1439_A.a3m`
   (3007 sequences, rMSA job 153076420), protein single-sequence, `inputs/templates/scaffold_prot_c1.cif` built by
   `scripts/build_protein_pin.py`.
2. **Interface target (from the literature, no co-structure exists).** The I-AniI RNA-binding surface is a
   C-terminal basic patch K236 / R239 / R243 (1P8K numbering; R239E uncouples splicing from DNA cleavage), and the
   maturase footprint on the intron is the P4-P6 domain. In our query numbering the patch is K258 / R261 / R265
   (offset +22, the N-terminal extension absent from 1P8K). The P4-P6 domain is our nt 82-181; the P5a A-rich
   bulge is nt 148-152.
3. **Checkpoint choice.** On a matched 30-sample test the contact specialist met at least 2 of 3 contacts in 97%
   of samples against 60% for the inference-time-trained (ITT) contact checkpoint, with R239 3.3 A from its target
   against 12.1 A. The cost: it locks onto one register per configuration, so a hedge needs several configurations.
4. **Five hedge configurations.** `inputs/json/server/M1439_hedge_reg{1..5}.json`: the protein pin plus three
   `contact_pairs` (RNA chain A to protein chain B, weights 1.0 / 0.6 / 0.6):

   | config | seed | R261 (R239) to | K258 (K236) to | R265 (R243) to | aimed at |
   |---|---|---|---|---|---|
   | hedge_reg1 | 6001 | nt 149 | nt 156 | nt 52 | P5a bulge |
   | hedge_reg2 | 6002 | nt 157 | nt 280 | nt 158 | P5b distal |
   | hedge_reg3 | 6003 | nt 86 | nt 87 | nt 178 | P4/P5 junction |
   | hedge_reg4 | 6004 | nt 152 | nt 177 | nt 152 | P5a shifted |
   | hedge_reg5 | 6005 | nt 86 | nt 87 | nt 62 | P4/P5 junction, variant |

   The registers were read off the five picks of the earlier v4 candidate bundle (nearest nucleotide to each patch
   residue). A single-contact test (R239 to nt 90 alone) had failed, which is why each configuration has three.
   - PARTIAL: the five JSONs were written inline; no script was saved.
   - The harness-injected `A.templates.csv` was dropped in favour of `template_cif`, as in the base arm: no RNA
     template reached the model. Logs: `1 slot(s), 254 mapped tokens`; `Contact map: 3 in-contact`.
5. **Inference.** Fleet spec `inputs/fleet_specs/m1439_contactspec.yaml` (MSA on, templates on, contacts on, atom
   templates off). `scripts/single_fleet_cond.sh` -> `fleet_predict.py` -> `runner/predict_rna.py`: `N_step 200`,
   `N_sample 30`, `gamma0 0.8`, bf16, one seed per configuration, LSF jobs 153099542-153099546 (H100). 150
   predictions.
   - 4 recycles, not 10 (checkpoint id passed as `--model_name`; `num_recycles 4` in the confidence JSONs).
   - `--inference_dropout True` was passed by `fleet_predict.py`; a no-op before 2026-10-16. A re-run drops it.
6. **Selection.** `scripts/select_m1439_v5h.py` (uses `descriptor` and `farthest_point` from
   `scripts/select_m1439_v4.py`), on the raw predictions:
   - gate 1: the mean over K258 / R261 / R265 of the minimum distance to the P4-P6 domain (nt 82-181) is < 15 A;
   - gate 2: at most 60 cross-chain heavy-atom pairs within 2.4 A;
   - pick: start from the highest-pLDDT survivor, then add the survivor farthest (max-min) from the picks in the
     3-number register vector (nearest nucleotide to each patch residue), until 5.
   - The picks came from configurations 1 (two), 4, 3 and 2. Models 1 and 5 share a register label but differ by
     7.2 A in RNA C1' RMSD at 1.1 A protein RMSD, so they are a second RNA conformer, not a duplicate.
7. **Relax.** `scripts/relax_bundle.sh` -> `scripts/relax_complex.py`, same settings as the base arm (K_BB 10,
   3000 iterations), job 153099569; then `scripts/restore_pdb_atoms_and_bfactors.py`.
8. **CASP format.** `scripts/build_casp_m1439.py` as in the base arm. METHOD text sent:

   ```
   DASLAB Nucleo: I-AniI maturase docked onto its group I (subgroup IB)
   intron core. Protein fold pinned to a token-3D template of the I-AniI
   LAGLIDADG homing endonuclease (PDB 1P8K chain Z, CA->C1'); the 372-nt
   intron core folded from a deep rMSA. The maturase C-terminal basic patch
   (K236/R239/R243) was docked onto the P4-P6 domain wedge (Caprara 2007
   footprint) with cross-chain contact restraints on a contact-specialist
   checkpoint, MSA on. Five distinct wedge registers/orientations were
   tightly steered and the 5 models chosen to span them, since the interface
   register is not experimentally resolved. OpenMM amber14-all relaxation.
   ```

## QC recorded at submission

- Format check: pass. Protein vs 1P8K chain Z (relaxed): TM 0.948-0.965, RMSD 1.2-1.4 A. RNA core pairs: 51 of 51.
- R261 within 2.9-4.9 A of the RNA in every model; registers span the P5a bulge (models 1, 2, 5), the P4/P5
  junction (3) and P5b distal (4). The P6 / P9 contacts that the literature also allows are not covered.
- Phenix clashscore 0.55 / 1.76 / 2.91 / 1.15 / 1.27. OST: no clashes; model 2 seven bad bonds and one bad angle
  (two RNA bases), model 3 two bad angles.
- Registers in `models.tsv` are the minimum heavy-atom recompute on the relaxed models; the bundle MANIFEST
  column is a C1'-centroid value on the raw models and differs for models 2 and 4.
