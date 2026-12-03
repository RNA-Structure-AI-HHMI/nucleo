# M1377 base arm (TS488, DASLAB_HHMI_BASE): recipe

CASP holds five TS488 models. They are not the BASE bundle that the campaign built and documented. The documented
build (frozen `A2_complex_tpl` with a 2VPF protein token template, full A2R1 assembly, quality gate, top 5 by pLDDT,
OpenMM) was uploaded on 2026-06-13 with numeric chain labels and rejected; its chain-corrected copy was never held
either. The campaign PROVENANCE and SUBMIT files still call that build the BASE submission. The download wins.

## What the held models are

- Models 1, 2 and 4: RNA chain only (chain `0`, 276 nt, 5866 atoms, with the 5' OP3).
- Models 3 and 5: the full assembly (protein chains `A`, `B`, RNA chain `0`, 8850 atoms, with OXT and OP3).
- Mean B-factors 68.5, 65.2, 60.1, 58.8, 44.4 in model order (B appears to hold pLDDT, as in our other bundles).
- Local copies: `projects/CAMPAIGN/submissions/base_old_model/{1..5}.pdb`, saved 2026-06-12
  18:53-18:55, one model per file, with no AUTHOR or METHOD line. Their atom lines equal the held models; only trailing
  whitespace differs (checked line by line, and the audit agrees). They are not copied here, because they are not
  byte-identical to the held files.
- `scripts/compare_old_vs_new_base.py` in the campaign calls these the "old auto-BASE" predictions and compares
  models 3 and 5 with the planned agent-session BASE picks. That comparison is the only on-disk use of them.

## Steps

- PARTIAL: the run that produced these models is not recorded anywhere on disk: no inputs, checkpoint, seeds, log,
  selection table or relax record. The campaign folder has no fleet output that matches them (the audit matched every
  project PDB by coordinates; only `base_old_model/` matches).
  The automated run that made them is not on disk.
- PARTIAL (our inference, not a record): the pattern fits the frozen five-checkpoint BASE policy
  (`calibrated_20260424`: two complex checkpoints that keep the protein, three RNA-only checkpoints that drop it,
  one pick per checkpoint, ordered by pLDDT). The early campaign plan described that fleet, though it meant to strip
  the protein from every model (`lsf/submit_all.sh`, marked superseded; no log shows it ran from this folder). This
  would explain two full-assembly models and three RNA-only ones, in falling B-factor order.
- PARTIAL: the upload date and route are not recorded. The files lack AUTHOR and METHOD, as CASP serves held models,
  so they may be copies of an upload CASP already held on 2026-06-12.
- No scripts are copied: none on disk is known to have produced these models.

## Code and checkpoints

- PARTIAL: not recorded. The campaign itself ran on branch `dev` at `dev:05`.
- If the inference above is right, the checkpoints are
  `release_data/checkpoints/calibrated_20260424/{A1_complex_no_tpl,A2_complex_tpl,A3_rnaonly_no_tpl,A3_rnaonly_no_tpl_wildcard,A4_rnaonly_tpl}.pt`.
