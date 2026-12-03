# M1435 base arm (TS488, DASLAB_HHMI_BASE): recipe

The frozen base policy: the `calibrated_20260424` A2 template checkpoint, global-pLDDT top 5, no contacts and no
diversity logic. One lever it took through the joint run with the other arms is the input foundation (protein
MSA plus a combined template that pins the RNA triple helix and the two protein domains), because without it the
model folds neither the RNA triplex nor the KA-1 domain. Built 2026-07-17 in `projects/CAMPAIGN/`,
uploaded 2026-07-17. CASP holds models 1-5; they match the local bundle
`submissions/casp_upload/M1435_DASLAB_AI_HHMI_BASE.pdb` atom for atom, in order (audit: reproduced). That bundle is
not copied: it is one multi-model file with an AUTHOR line, so it is not byte-identical to the per-model files CASP
holds.

## Code

- Branch `dev`, HEAD `dev:09` (recorded per job in `pool_v2/M1435_v2_core_*.gitstate.txt`) plus
  an uncommitted change to `nucleo/data/infer_data_pipeline_rna.py` (81 insertions, 12 deletions) that adds
  `template_slot_groups`. The same change was committed afterwards as `dev:10` (2026-07-20). To re-run, check
  out `dev:09` and apply the `dev:10` diff to that one file.
  - PARTIAL: only the single-seed jobs `s101`, `s202`, `s303` record that diff (model 5 comes from `s202`). The
    seed-group jobs that produced models 1-4 (`sg201`, `sg207`, `sg210`) record the HEAD hash only. Their logs
    (`logs/v2x_core_sg*.err`) print `3 slot(s), 459 mapped tokens`, so the change was active.
- Environments: `nucleo` (inference, scoring, relax); Phenix 2.0 for clashscore (QC only).
- Checkpoint: `release_data/checkpoints/calibrated_20260424/A2_complex_tpl.pt` (`--model_name A2_complex_tpl`).
  The fleet spec also ran `calibrated_20260424_re0512/A2_complex_tpl.pt`; base selection excludes those predictions.

## Steps

1. **Sequences.** `inputs/sequences/M1435.fasta`: METTL16 562 aa (chain A), MALAT1 strand 1, 18 nt (chain B),
   strand 2, 42 nt (chain C). The two RNA strands are 4PLX chain A residues 1-18 and 35-76 exactly (the apical
   hairpin 19-34 is excised).
2. **Protein MSA.** `scripts/fetch_protein_msa.py`: ColabFold MSA server (env mode), uniref + bfd/mgnify merged,
   query first, de-duplicated -> `inputs/msa/M1435_A_protein.a3m` (6,571 sequences), passed as `unpairedMsaPath`.
3. **RNA MSA.** None: query-only `B.a3m` / `C.a3m` (`inputs/msa/*_query_only.a3m`). A real RNA MSA was measured to
   recover the duplex but not the Hoogsteen third strand, and to add nothing on the templated cells.
4. **Combined template.** `scripts/derive_rna_template.py` (4PLX chain A -> chains B, C; GTP -> G) and
   `scripts/build_protein_template.py --cif-dir templates/cif --rna templates/src/M1435_rna_4plx.pdb --out
   templates/src/M1435_v2_template.cif` -> `inputs/templates/M1435_v2_template.cif`:
   - RNA chains B, C from 4PLX chain A (the only complete copy), real C1' atoms;
   - protein residues 5-291 from 6DU4 chain A (277 pinned; gaps 96-102, 171-173 unresolved), CA written as C1';
   - protein residues 310-381 and 513-562 from 6M1U chain A (122 pinned); the RRR loop 382-388, the 389-410 loop,
     the disordered insert 411-508 and 509-512 are unpinned.
   - `template_slot_groups [["B","C"], [["A",[[1,291]]]], [["A",[[310,562]]]]]`: slot 0 = RNA triplex (the
     inter-strand register is conveyed), slot 1 = MTD, slot 2 = KA-1. The two domains are in separate slots, so
     their relative arrangement and the docking are left free. Log check: `3 slot(s), 459 mapped tokens`.
5. **Input JSON.** `scripts/build_inputs_v2.py --out-root fleet_inputs_v2 --template ... --protein-msa ...` ->
   `inputs/json/M1435_v2_core.json` (no contacts). The fleet harness also injected all-blank `B/C.templates.csv`;
   the featurizer ignored them because `template_cif` is set.
6. **Inference.** Fleet spec `inputs/fleet_specs/fleet_specs_v2_core.yaml`; `scripts/prod_v2.sh` (seeds 101, 202,
   303; `n_sample 15`) and `scripts/prod_v2_seeds.sh` (seed groups 201-203, 204-206, 207-209, 210-212, 213-215;
   `n_sample 20`) -> `fleet_predict.py` -> `runner/predict_rna.py`, `N_step 200`, `gamma0 0.8`, bf16, H200,
   `--postprocess none`. 345 predictions per checkpoint; 337 of the 0424 ones pass the scoring gate.
   - 4 recycles, not 10 (`num_recycles 4` in the confidence JSONs; a checkpoint id was passed as `--model_name`).
   - `--inference_dropout True` was passed by `fleet_predict.py` (its default then); a no-op before 2026-10-16.
     A re-run drops the flag.
   - `scripts/launch_v2_full.sh` fires the first wave only. `scripts/launch_v2_expansion.sh` was written on
     2026-07-20 from the `.gitstate.txt` files to reproduce the seed-group jobs, which were submitted
     in the agent session. PARTIAL: the original `bsub -W` values are not recorded.
7. **Scoring (reported, not used for ranking).** `scripts/score_parallel.py` (imports `score_pool_m1435.py`) with
   `inputs/selection/scorer_spec.json`: DSSR duplex / Hoogsteen counts, adenine near the NPPF pocket, ligand check.
   The TSV that selection read, `research/v2_full/scored_all_conf.tsv`, also carries the server arm's obedience,
   interface-pLDDT and `ipde` columns (server `RECIPE.md` steps 6-7); base ignores them.
8. **Selection.** `scripts/select_base_v2.py --scored research/v2_full/scored_all_conf.tsv --pool-root pool_v2_all
   --out picks_v2/base --n 5`: eligible = cell `A2_complex_tpl_msaon_0424` only; sort by global pLDDT; top 5
   (63.27, 63.09, 62.83, 62.71, 62.71). No gate is applied; all five pass it anyway (duplex 100%, Hoogsteen
   80-100%). All five sit in one docking mode.
9. **Relax.** `NUCLEO_POSTPROCESS_USE_LEGACY_ENV=1 python3 scripts/relax_picks.py --picks picks_v2/base --out
   picks_v2/base_relaxed --max-iter 100`: calls `runner.postprocess._run_openmm` directly (the standard path strips
   non-RNA chains), amber14-all + GBn2 over the whole complex, unrestrained, 100 iterations. 4 of 5 relaxed.
   - Model 2 blew up to NaN. `scripts/relax_rank02_restrained.py` (no arguments, run from the repo root) swept
     `k_rest` 100 / 1000 / 10000 at 200 iterations with non-clashing heavy atoms restrained; `k_rest 100` won
     (clashscore 56.5 -> 0.64) and `/tmp/rank02_k100.pdb` was copied over `picks_v2/base_relaxed/rank_02.pdb`.
   - Relaxed beats raw on every model (raw clashscore 52-56), so all five ship relaxed.
10. **CASP format.** `scripts/build_casp_m1435.py picks_v2/base_relaxed picks_v2/base <AUTHOR>
    submissions/method.txt.base submissions/casp_upload/M1435_DASLAB_AI_HHMI_BASE.pdb`: chains A -> `A`, B -> `0`,
    C -> `1`, protein first; per-atom pLDDT restored into the B-factor from the raw pick; the 5'-phosphate
    P/OP1/OP2 of each RNA chain rebuilt onto the relaxed sugar from the raw geometry
    (`scripts/phosphate_geom.py`), OP3 dropped; `PARENT N/A`. `casp_format_check.py` PASS against the official
    template.
    - PARTIAL: `build_casp_m1435.py` on disk was last edited on 2026-07-20, three days after this bundle was
      built. Its ATOM-writing helpers reproduced the round-1 ATOM records byte for byte when the expert arm
      reused them on 2026-07-29, so the coordinate path is unchanged; the 07-17 version itself is not saved.

## QC as shipped

Phenix clashscore 1.10 / 0.64 / 0.92 / 0.73 / 1.01. OST: the rebuilt 5'-phosphate is clean in all five; model 5
has one distorted ARG203 side chain from the relax. DSSR: 18/18 duplex pairs, 8-10 of 10 Hoogsteen contacts.
The central C+.G-C Hoogsteen pair is not formed in any of the five (measured later, on 2026-07-29).
