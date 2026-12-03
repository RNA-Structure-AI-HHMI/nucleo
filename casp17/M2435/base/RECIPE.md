# M2435 base arm (TS488, DASLAB_HHMI_BASE): recipe

The frozen checkpoints and selection rule, on the joint run's templated input: the standard calibrated fleet, top 5
by global pLDDT, no target biology in the selection. Built 2026-08-01; the local file
`submissions/M2435_DASLAB_AI_HHMI_BASE.pdb` equals TS488 1-5 atom for atom (the download adds nothing; our file also
has the AUTHOR / METHOD header CASP strips).

## Code

- Branch `dev`, commit `dev:25` (2026-08-01 00:25), clean working tree at launch (recorded in
  `pool/M2435_core__core_sg{A,B,C}/gitstate.txt`).
- PARTIAL: the relax and the CASP formatting ran later the same day with no gitstate; the relax used only
  `restrain_pairs` / `k_pair`, which `runner/postprocess.py` already had at `dev:25`.
- Environment `nucleo`.

## Checkpoints

- Fleet spec `../inputs/fleet_specs/m2435_tpl.yaml`: `release_data/checkpoints/calibrated_20260424/A2_complex_tpl.pt`
  and `release_data/checkpoints/calibrated_20260424_re0512/A2_complex_tpl.pt` (complex members only, so that no
  RNA-only model enters a pooled ranking). All five picks came from `calibrated_20260424`.

## Steps

1. Token-3D template `../inputs/templates/M2435_token3d.cif` (`scripts/build_template.py`): 4PLX chain A for the
   two RNA strands, 6DU4/A 5-301 (methyltransferase domain, MTD) and 6M1U/A 310-381 and 513-562 (VCR / KA-1);
   469 residues in all, residue identity checked against the target. Mapping in `M2435_token3d.mapping.tsv`.
2. Input cell `core` (`scripts/build_inputs.py`, `../inputs/json/base/M2435_core.bare_input.json`): protein MSA
   `../inputs/msa/M1435_A_protein.a3m` (6,571 sequences, ColabFold), query-only RNA a3m, `template_slot_groups`
   three slots, [B, C], [A 5-301] and [A 310-381, 513-562], so the two RNA strands share one slot (every third-strand
   contact is between chains) and the two protein domains, whose arrangement is unknown, get one slot each. The
   per-chain template CSVs are empty placeholders; `template_cif` takes precedence (log: `Template from
   M2435_token3d.cif: 3 slot(s), 469 mapped tokens`). The harness-written inputs that ran are
   `../inputs/json/base/M2435_core.*.run.json`.
3. Inference: `scripts/run_arm.sh M2435_core <seeds> m2435_tpl.yaml 15 <tag>` -> `fleet_predict.py --n_sample 15
   --top_n 5 --max_per_ckpt 1 --rank_by plddt --postprocess none`. Three LSF jobs on 2026-08-01 00:58: core_sgA
   (seeds 101, 202, 303, job 153238461), core_sgB (404, 505, 606, job 153238462), core_sgC (707, 808, 909, job
   153238463). 2 checkpoints x 9 seeds x 15 samples = 270 predictions.
   - `fleet_predict.py` passed `--inference_dropout True` (its default then); that was a no-op before 2026-10-16.
     A re-run drops the flag.
   - The checkpoint id was passed as `--model_name`, so every run used 4 recycles, not 10 (`num_recycles: 4` in
     the confidence JSONs).
4. Selection: `scripts/select_m2435.py` (BASE section): the pool of the three `core__core_sg*` cells, top 5 by
   global pLDDT (62.84-63.59), nothing else. Output `picks/base/` (raw PDBs, byte-identical to the pool files).
   PARTIAL: the copy here was edited after `picks/base/` was written (07:37 vs 01:43); per the campaign log the edit
   added only the assertions that refuse non-frozen checkpoints and exact_balanced arms. The pooled table it reads
   (`analysis/pool_joined.tsv`) was joined in the session; no script for that join is saved.
5. Relax: `scripts/relax_picks_cgc.py --picks picks/base --out picks/base_relaxed --max-iter 100 --k-pair 20000
   --pairs "B:12:N3-C:37:N7" "B:12:N4-C:37:O6" "B:12:O2-C:37:N7:3.10:3.70"` (OpenMM amber14 through
   `runner/postprocess.py::_run_openmm`, called directly so the 562-residue protein is not stripped; flat-bottom
   restraints on the C+.G-C pair only, k = 20,000 kJ/mol/nm2; retry if the model moved < 0.25 A). Drift from raw
   0.367-0.407 A (`picks/base_relaxed/relax_report.json`).
   - PARTIAL: no launcher or log for this call is saved. The pair list is read from `relax_report.json`. The copied
     script's default list was widened later (Watson-Crick pairs added after the critic agent's review), so pass
     `--pairs` as above.
6. Format: `scripts/build_casp_submissions.py` (BASE bundle): pLDDT restored into the B-factor column from the raw
   parent, the 5'-phosphate (P, OP1, OP2) of residue 1 of each RNA chain rebuilt on the relaxed frame
   (`scripts/rebuild_5p_phosphate.py` in the repo; no OP3), chains renamed protein A -> `A`, RNA B -> `0`,
   C -> `1`, 15 TER records, checked with `scripts/casp_format_check.py` against the official M1435 template
   (same molecule), exit 0. The AUTHOR code in the copy is withheld.
7. Uploaded as DASLAB_HHMI_BASE. PARTIAL: the upload time is not recorded (file written 2026-08-01 15:38; server
   deadline 2026-08-03).

## What the METHOD text said

"Top five of 270 predictions by pLDDT, fleet of two calibrated checkpoints, OpenMM AMBER14." This matches the
record. CASP strips METHOD, so the received text cannot be checked.

## Outcome on the shipped coordinates (from `picks/base_relaxed/qc.tsv` and the campaign result)

All five form the C+.G-C triple; one (model 1) also has the wrong C12-C38 pairing. None makes a protein contact to a
base atom of the Hoogsteen face (closest 5.5-7.1 A), so the campaign's own function-critical audit fails this
bundle (exit 1), disclosed at the time. All five share one docking mode. OST 0 bad bonds / angles / clashes;
Phenix clashscore 0.55-3.13. RNA obedience to 4PLX 0.60-0.65.
