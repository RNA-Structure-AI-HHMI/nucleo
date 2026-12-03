# R2452 inputs

| file | what | used by |
|---|---|---|
| `bare_input.json` | `fleet_predict.py` input: one RNA chain, 51 nt, no ligand | all arms |
| `msa/A.a3m` | rMSA supplied for the target (official rMSA pipeline output), canonicalised by `build_inputs.py` (T to U, insert columns dropped, width 51, query equals the target). Depth 13: the query plus 12 homologs (5 near-identical phage / metagenome hits, 6 RNAcentral homologs at 63-70 % identity, 1 fragment) | every MSA-on cell; all 15 held models are MSA-on |
| `templates/multi_core.templates.csv` | C1' token-3D template, 4 slots (1DRZ, 1CX0, 1VC7, 4PRF), 46 of 51 residues mapped (36-40 left free) | base 1-2, server 2-3 |
| `templates/multi_ext.templates.csv` | the same slots, 50 of 51 mapped: 36-39 also mapped onto the HDV positions that flank the deleted P4 domain | server 1 |
| `templates/multi_abl.templates.csv` | multi_core with both P1.1 strands (19-20, 34-35) removed, 42 of 51 mapped | server 4 |
| `fleet_specs/calibrated_20260424_re0512_msa_both.yaml` | the five re0512 checkpoints, each MSA on and MSA off (10 cells) | `core` pool: base 1-5, server 2-3 |
| `fleet_specs/exact_balanced_20260723.yaml` | the five exact_balanced_20260723 checkpoints in a 2x2 grid of MSA x template (20 cells) | `exact` pool: server 5 |
| `fleet_specs/ext_template_arm.yaml` | the template checkpoints of both fleets fed multi_ext (9 cells) | `ext` pool: server 1 |
| `fleet_specs/register_probe_arm.yaml` | A2_complex_tpl and A4_rnaonly_tpl (re0512), MSA on and off, fed multi_abl (and multi_alt, no held model) | `abl` pool: server 4 |

The token templates were built by the server arm's `scripts/build_inputs.py` (multi_core, multi_ext) and
`scripts/build_alt_register_template.py` (multi_abl) from public PDB entries 1DRZ, 1CX0, 1VC7 and 4PRF (genomic
HDV ribozyme crystal structures, deposited 1999-2014). R2452 and genomic HDV are about 30 % identical over unequal
lengths, so the residue map was built element by element from DSSR on the references, not with a sequence
aligner. It was checked by measuring the C1'-C1' distance of every intended pair in the built template (10.2-10.9
A; the catalytic C42 to G1 span 7.40 A; the four slots agree within 0.49 A). 1SJ3 was used only to validate the
geometry detectors. 1CX0 and 1VC7 are obsolete entries (superseded in 2014 by 4PR6 and 4PRF), so the four slots
cover two crystal forms, not four.

No contacts or atom templates went into any held model. Contact maps (`fleet_inputs/contact/` in the campaign)
were used only in a register test that produced no held model.
