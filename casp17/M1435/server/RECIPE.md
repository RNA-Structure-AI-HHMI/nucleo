# M1435 server arm (TS859, DASLAB_AI_HHMI_SRV): recipe

The full automated pipeline: the same input foundation as the base arm, plus an eight-hypothesis contact-steered
docking grid on the contact-specialist checkpoint, a mechanism gate, ranking by the interface PDE, and a cover of
five docking modes that keeps two unsteered slots. Built 2026-07-17 in `projects/CAMPAIGN/`, uploaded
2026-07-17. CASP holds models 1-5; they match `submissions/casp_upload/M1435_DASLAB_AI_HHMI_SRV.pdb` atom for atom,
in order (audit: reproduced). That bundle is not copied (multi-model file with an AUTHOR line, not byte-identical
to the held per-model files).

The campaign record (`PROVENANCE_AI_HHMI_SRV.md`) says the same five models were also the DASLAB_AI_HHMI (TS820)
bundle. The CASP download says otherwise: TS820 holds the 2026-07-29 round-2 rebuild (see `../expert/`); the
07-17 AI_HHMI upload with these coordinates was replaced.

## Code

- Branch `dev`. Core jobs: HEAD `dev:09` plus the uncommitted `template_slot_groups` change to
  `nucleo/data/infer_data_pipeline_rna.py` (committed later as `dev:10`). Grid jobs (models 3-5): HEAD
  `dev:11`, which adds only LSF calibration scripts over `dev:09`.
  - PARTIAL: the `.gitstate.txt` files of the jobs behind all five models record the hash only, not the
    working-tree diff: the core seed-group jobs `sg204` and `sg210` (models 1-2) and the grid jobs (models 3-5).
    Only the single-seed core jobs `s101`, `s202`, `s303`, which feed no held model here, record the diff. The
    slot-groups change was not committed until 2026-07-20, and both the core logs (`logs/v2x_core_sg*.err`) and
    the grid logs print `3 slot(s), 459 mapped tokens`, so it was active.
- Environments: `nucleo` (inference, scoring, relax).
- Checkpoints:
  - `release_data/checkpoints/calibrated_20260424_re0512/A2_complex_tpl.pt` (models 1-2; `--model_name
    A2_complex_tpl`). The re0512 recalibration is reserved for this arm; base uses the original 0424.
  - `release_data/checkpoints/RNAnix-contactspecialist-base_MSA_3DT_atomT_contact_fromscratch_p@0.15_step@7999_ema_0.999.pt`
    (models 3-5): a base model trained from scratch with MSA, token-3D template, atom-template and contact inputs.
    It is beyond the fleet and is released as the contact specialist. It was the only checkpoint that obeyed cross-chain contacts with the
    MSA on.

## Steps

1. **Foundation.** Base `RECIPE.md` steps 1-5: sequences, the 6,571-sequence protein MSA, query-only RNA a3m, the
   combined template `inputs/templates/M1435_v2_template.cif` with three slots.
2. **Interface hypothesis.** `scripts/derive_ka1_rna_face_spatial.py` transferred the RNA-contacting face of four
   fission-yeast KA-1:RNA complexes (9M86 A and C, 9U47 A, 9U48 A) onto the human KA-1, giving the arginine-rich
   region (RRR, 382-388) and a VCR2 patch. Three of four human mutagenesis results it was not built from agree with
   it. On the RNA side, the competitor panel of Brown et al. 2016 (PNAS) points at the C+.G-C triple and the
   adjacent C-G doublet in the middle of the triplex.
3. **Docking grid.** `scripts/build_grid_v2.py --out-root fleet_inputs_v2 --template ... --protein-msa ...` writes
   eight arms, each the core input plus `conditioning.contact_pairs`. The `GRID` dict in the script is the
   authority; the arms used by held models are in `inputs/json/`:

   | arm | contacts (protein residue to RNA residue, weight) | held models |
   |---|---|---|
   | g3_rrr_3pstack | A382-B13, A383-B14, A385-B15, A386-B16 (1.0) | 3, 5 |
   | g4_rrr_5pstack | A382-B9, A383-B10, A385-B11, A386-B12 (1.0) | 4 |

4. **Inference.** Core: as base step 6, both checkpoints (fleet spec `inputs/fleet_specs/fleet_specs_v2_core.yaml`,
   690 predictions). Grid: `inputs/fleet_specs/fleet_specs_contact.yaml` (MSA, template and contacts on; atom
   templates off), `scripts/prod_v2_seeds.sh <arm> <seeds> fleet_specs_contact.yaml 20 <tag>` for 8 arms x seed
   groups 201-203 / 204-206 / 207-209, 1,440 predictions, plus 45 from three earlier hedge arms. Pool 2,175
   predictions, `N_step 200`, `gamma0 0.8`, bf16, H200.
   - 4 recycles, not 10 (`num_recycles 4` in the confidence JSONs).
   - `--inference_dropout True` was passed by `fleet_predict.py`; a no-op before 2026-10-16. A re-run drops it.
   - The grid jobs were submitted interactively. `scripts/launch_v2_expansion.sh` was reconstructed from the
     `.gitstate.txt` files on 2026-07-20. PARTIAL: original `-W` values not recorded; its header says all jobs
     ran at `dev:09`, but the grid jobs record `dev:11`.
5. **Score and gate.** `scripts/score_parallel.py --pool pool_v2_all --spec inputs/selection/scorer_spec.json
   --out-dir research/v2_full --jobs 24` (imports `score_pool_m1435.py`). Hard gate: at least 16/18 duplex pairs,
   at least 8/10 third-strand Hoogsteen contacts, no adenine base atom within 4.5 A of the NPPF motif 184-187
   (MALAT1 is bound but not methylated), no SAM/SAH. 2,106 of 2,175 pass.
6. **Domain obedience.** `scripts/compute_obedience.py --scored research/v2_full/scored.tsv --pool-root pool_v2_all
   --cif-dir templates/cif --rna-ref templates/src/M1435_rna_4plx.pdb --out research/v2_full/scored_obed.tsv`
   (MTD TM vs 6DU4, KA-1 TM vs 6M1U, RNA vs 4PLX). Then `scripts/compute_iplddt.py` adds interface-pLDDT columns
   (examined, not used).
7. **Interface confidence.** `ipde` = mean of `chain_pair_gpde[A][B]` and `chain_pair_gpde[A][C]` from each
   prediction's `*_summary_confidence_*.json`, lower is better, appended as the last column of
   `research/v2_full/scored_all_conf.tsv`. It replaced `iface_iptm`, which was nearly constant on these checkpoints.
   It is compared only within a cell or a docking mode.
   - PARTIAL: this join was an inline snippet; no saved script produced the column (a reconstruction,
     `scripts/extract_ipde.py` in the campaign, was written on 2026-07-20 and is not copied).
8. **Docking modes.** `scripts/cluster_docking_v2.py --scored research/v2_full/scored_all_conf.tsv --pool-root
   pool_v2_all --ref templates/src/M1435_rna_4plx.pdb --out research/v2_full/modes_km5 --kmeans 5 --jobs 24`:
   superpose each prediction on the RNA C1' of the 4PLX-derived reference (`inputs/templates/M1435_rna_4plx.pdb`),
   take the structured-protein centroid in that frame, KMeans k = 5 (`random_state 0`, deterministic), gate-passing
   rows only.
9. **Selection** (`picks_v2/expert` is the campaign's name for its target-specific server arm).
   `scripts/select_diverse_v2.py --scored research/v2_full/scored_all_conf.tsv --modes
   research/v2_full/modes_km5/file2mode.tsv --pool-root pool_v2_all --out picks_v2/expert --n 5 --free 2 --channel
   ipde`:
   - 2 free-core slots: the two lowest-`ipde` predictions of the unsteered re0512 core cell (models 1-2, mode 0);
   - 3 diverse slots: the lowest-`ipde` obedient representative of each docking mode not yet covered, preferring
     contact-steered arms (models 3-5, modes 3, 4, 2).
10. **Relax.** `scripts/relax_picks.py --picks picks_v2/expert --out picks_v2/expert_relaxed --max-iter 100`:
    amber14-all over the full complex, unrestrained, 100 iterations; 5 of 5 relaxed; relaxed wins every model.
11. **CASP format.** `scripts/build_casp_m1435.py picks_v2/expert_relaxed picks_v2/expert <AUTHOR>
    submissions/method.txt.ai_srv submissions/casp_upload/M1435_DASLAB_AI_HHMI_SRV.pdb`, as base step 10 (chains
    A/0/1, pLDDT B-factors, rebuilt 5'-phosphate, OP3 dropped). Same PARTIAL note on the builder's 07-20 edit.

## QC as shipped

Phenix clashscore 1.38 / 0.46 / 1.47 / 1.01 / 1.47; OST stereochemistry clean at the rebuilt phosphates; DSSR
18/18 duplex pairs and 9-10 of 10 Hoogsteen contacts; MTD TM 0.93, KA-1 TM 0.82-0.90 to their crystal domains.
Measured on 2026-07-29: none of the five forms both Hoogsteen H-bonds of the central C+.G-C triple, and none has
a protein atom within 4.5 A of a base atom of it. On the shipped coordinates four of the five reach exactly 8 of
10 (eight U.A-U triples, no C+.G-C), which the 8/10 gate accepts.
