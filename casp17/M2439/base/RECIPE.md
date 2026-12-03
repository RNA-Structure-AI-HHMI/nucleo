# M2439 base arm (TS488, DASLAB_HHMI_BASE): recipe

The five models are the M1439 BASE bundle (built 2026-07-13, uploaded for M1439 on 2026-07-15), re-headered from
`TARGET M1439` to `TARGET M2439` and uploaded on 2026-07-29. M2439 has the same two sequences as M1439, so nothing
was re-predicted. R2439 TS488 is CASP's extraction of RNA chain `0` from these five models; we uploaded nothing for
R2439.

Policy: frozen `calibrated_20260424` fleet checkpoints, models picked by pLDDT. No contacts, no inference-time
training, no curated RNA template. One addition, taken through the joint run with the other arms, is a token-3D
pin of the protein fold (step 3), because the model folds I-AniI wrongly from sequence alone (protein TM 0.33 to the
known fold).

## Code

- Branch `dev`.
- PARTIAL: no commit or gitstate was recorded for the runs (2026-07-13). The last commit on the branch before them
  is `dev:12` (2026-07-06); several code commits followed on 2026-07-15 (`dev:27` to `dev:14`), so the
  working tree at run time is unknown. The M1439 records were committed in `dev:15` and `dev:16` (2026-07-15).
- Environments: `nucleo` (inference, selection), `nucleo_openmm` (relax).

## Checkpoints

- `release_data/checkpoints/calibrated_20260424/A2_complex_tpl.pt` (all five picks)
- `release_data/checkpoints/calibrated_20260424_re0512/A2_complex_tpl.pt` (in the pool, not picked)

## Steps

1. **Input.** `../inputs/json/base/M1439_expert2_free.json` (written by `scripts/setup_expert2.py`): RNA (372 nt,
   chain A) then protein (277 aa, chain B), one copy each.
2. **MSA.** RNA: rMSA, 3,007 sequences (`../inputs/msa/M1439_A.a3m`, LSF job 153076420). Protein: query only
   (`../inputs/msa/M1439_B_query_only.a3m`).
3. **Protein fold pin.** `scripts/build_protein_pin.py` aligns PDB 1P8K chain Z (I-AniI bound to DNA) to the 277-aa
   query and writes one `C1'` pseudo-atom per residue (the CA), 254 of 277 residues (query 23-276):
   `../inputs/templates/scaffold_prot_c1.cif`. Conditioning: `template_cif` = that file, chain B to B, offset 0,
   `template_unified_slot: false` (pins the protein fold, leaves the docking free). The run log confirms
   `scaffold_prot_c1.cif: 1 slot(s), 254 mapped tokens`. The harness also passed the staged RNA `A.templates.csv`;
   `template_cif` took precedence and the CSV was ignored (warning in the log), so there was no RNA template.
4. **Inference.** `scripts/single_fleet_cond.sh` (`fleet_predict.py` then `runner/predict_rna.py`) with
   `../inputs/fleet_specs/m1439_expert2.yaml` (both A2 checkpoints, MSA on, template on, contacts off), `N_SAMPLE=5`,
   seeds 101, 202, 303: 30 predictions. LSF job 153083810 (H100, 2026-07-13).
   - `fleet_predict.py` passed `--inference_dropout True` by default, which was a no-op at the time (no dropout
     applied). A re-run drops the flag (it is refused since 2026-10-24).
   - `--model_name` was a checkpoint id, so the run used 4 recycles (the base default then), not 10.
   - PARTIAL: the `bsub` line is not saved; the job's environment is in its log.
   - A second pool with an automatic RNA template (input `M1439_base2_tpl`, job 153083825) entered the selection
     pool; none of its predictions was picked. Its input is not copied.
5. **Selection.** `scripts/select_m1439_v2.py` (base section): sort the pool by pLDDT and take the top five,
   skipping any candidate whose RNA C1' TM-score (USalign) to an already picked model is 0.85 or more. Picks:
   pLDDT 62.06, 61.76, 61.18, 61.07, 61.00, all `calibrated_20260424/A2_complex_tpl` from the 30-prediction pool.
   (The fallback to `base_policy_top5` from the workflow library is used only if fewer than five pass; it was not
   needed. The PROVENANCE text describes the rule as `base_policy_top5` with `max_per_ckpt=2`; the code above is
   what ran.)
6. **Relax.** `scripts/relax_bundle.sh` runs `scripts/relax_complex.py` per model: OpenMM amber14-all with GBn2
   implicit solvent, protein N/CA/C/O/OXT and RNA sugar-phosphate backbone restrained at 10 kcal/mol/A^2, bases and
   side chains free, RNA 5'-phosphate stripped, `minimizeEnergy(maxIterations=3000)`, CUDA. Then
   `scripts/restore_pdb_atoms_and_bfactors.py` puts back P/OP1/OP2/OP3 of RNA residue 1 and the per-atom pLDDT in the
   B-factor column. LSF job 153083831 (log name `relax_base_v2`; all five restored).
7. **Format.** `scripts/build_casp_m1439.py <relaxed_dir> <registration code> method_base.txt <out.pdb>`: protein
   becomes chain `A`, RNA chain `0`, protein first; keeps OP3 and OXT; element column; `PARENT N/A`. Output
   `M1439_DASLAB_BASE.pdb`; checked with `scripts/casp_format_check.py` (repo script) against a self-template.
8. **Re-header for M2439** (2026-07-29):
   `sed 's/^TARGET M1439$/TARGET M2439/' M1439_DASLAB_BASE.pdb > M2439_DASLAB_BASE.pdb`. The pattern is anchored
   because `1439` also appears as an atom serial in every model. One line differs from the source; the format check
   against the official M2439 template passed.

## Known defect shipped

Model 3 has one clash, one bad bond and one bad angle at the re-injected 5'-phosphate of RNA residue 1 (P-OP2
1.27 A). The frozen arm shipped as produced.

## Check against CASP

`submission/M2439TS488_1..5` equal the five relaxed models atom for atom (coordinates); `submission/R2439TS488_1..5`
equal their chain `0`. The local file `M2439_DASLAB_BASE.pdb` holds the same coordinates but is not copied: it is
one multi-model file and its header carries the registration code.
