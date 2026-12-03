# R2429 inputs

| file | what | used by |
|---|---|---|
| `R2429.fasta` | the 345-nt construct as given by CASP | all |
| `bare_input.json` | `predict_rna.py` / `fleet_predict.py` input: one RNA chain, no ligand | all |
| `msa/A.a3m` | rMSA on the construct as given (local rMSA databases, 16 CPU), depth 4962; homologs are *td*-locus regions of T-even phage genomes | all MSA-on cells (base 1-5, server 1-5, expert 1, 3, 4, 5) |
| `templates/t0_A.templates.csv` | C1' token template from 9KGG, blocks `22:188 -> 9KGG 101`, `230:322 -> 9KGG 3` (260 rows) | base, server, expert 2 |
| `templates/t1_A.templates.csv` | `22:188:101 227:229:1 237:322:10` (256 rows, linker 230-236 blanked) | expert 4, 5 |
| `templates/t2_A.templates.csv` | `22:188:101 227:229:1 231:322:4` (262 rows) | expert 1 |
| `templates/t3_A.templates.csv` | `22:188:101 231:322:4` (259 rows, no P1 rows) | expert 3 |
| `fleet_specs/fleet_specs_msaon.yaml` | all five calibrated_20260424_re0512 cells, MSA on | base 4, 5; server 2, 3 |
| `fleet_specs/fleet_specs_msaon_tplonly.yaml` | A2_complex_tpl + A4_rnaonly_tpl, MSA on (seed expansion) | base 1-3, server 1, expert 1, 3, 4, 5 |
| `fleet_specs/fleet_specs_strictdiv.yaml` | strict_diverse_20260703 m1, m2, m4 with MSA + template | server 4, 5 |
| `fleet_specs/fleet_specs_msaoff.yaml` | all five re0512 cells, MSA off | expert 2 (and the eligibility gate) |

Block syntax: `construct_start:construct_end:9KGG_start`, exact 1:1 runs. All rows assert that the template base
equals the target base.

Template source: PDB 9KGG, cryo-EM 3.12 A structure of the linear (excised) T4 *td* intron, released 2025-11-12,
after the training-set horizon (2025-07-01) and absent from the training library. It is the same molecule as the
construct's intron at 100 % identity. 9KGH (the circular intron) and four group I family structures were tried
in MSA-off arms that no held model came from.
