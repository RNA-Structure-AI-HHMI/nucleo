# M1435 inputs

Every input behind the 15 held models. Our model chains: A = METTL16 (562 aa), B = MALAT1 strand 1 (18 nt),
C = MALAT1 strand 2 (42 nt). CASP files use `A`, `0`, `1`.

| file | what | used by |
|---|---|---|
| `sequences/M1435.fasta` | the three CASP target sequences | all |
| `msa/M1435_A_protein.a3m` | protein MSA, 6,571 sequences (ColabFold MSA server, uniref + bfd/mgnify, merged and de-duplicated) | all |
| `msa/B_query_only.a3m`, `msa/C_query_only.a3m` | RNA query-only a3m (no RNA MSA) | all |
| `templates/M1435_v2_template.cif` | combined token-3D template: chains B, C from 4PLX chain A (C1' atoms); chain A residues 5-291 from 6DU4 and 310-381, 513-562 from 6M1U (CA written as C1') | all |
| `templates/M1435_v2_template.provenance.json` | pinned residue counts written by the builder (the `rna` path inside is relative to the campaign folder) | record |
| `templates/M1435_rna_4plx.pdb`, `templates/M1435_rna_4plx.mapping.tsv` | the RNA part alone, with its 4PLX-to-target residue map; used as the superposition frame for docking-mode clustering and obedience | server, expert (selection) |
| `json/M1435_v2_core.json` | core input: template + protein MSA, no contacts | base 1-5, server 1-2 |
| `json/M1435_grid_g3_rrr_3pstack.json`, `json/M1435_grid_g4_rrr_5pstack.json` | core input + four RRR-to-RNA contacts | server 3-5 |
| `json/M1435_grid_g5_rrr_blunt.json`, `json/M1435_grid_g6_rrr_linker_centre.json`, `json/M1435_grid_g2_clamp_ssA.json`, `json/M1435_grid_g8_rrr_P1junction.json` | core input + grid contacts (g2 adds four MTD-groove contacts at weight 0.6) | expert 1-5 |
| `fleet_specs/fleet_specs_v2_core.yaml` | `calibrated_20260424` and `calibrated_20260424_re0512` A2_complex_tpl, MSA and template on | base; server 1-2 |
| `fleet_specs/fleet_specs_contact.yaml` | contact-specialist checkpoint, MSA, template and contacts on, atom templates off | server 3-5; expert |
| `selection/scorer_spec.json` | the scoring and gate specification read by `score_pool_m1435.py` | all (scoring) |

- Absolute paths in the JSONs (`template_cif`, `unpairedMsaPath`) are rewritten to paths relative to this folder.
  Nothing else changed (re-serialised with indent 2).
- The `template_slot_groups` key in every JSON needs the inference change committed as `dev:10`.
- The fleet harness also passed all-blank `B.templates.csv` / `C.templates.csv`; the featurizer ignored them because
  `template_cif` is set, so they are not copied.
- No RNA MSA, atom template or secondary-structure constraint went into any held model. An rMSA of strand 2 was
  built and tested; it is not used.
- Template sources are public PDB entries: 4PLX (MALAT1 ENE+A triple helix, free RNA), 6DU4 (human METTL16 MTD),
  6M1U (human METTL16 KA-1, an engineered construct without residues 411-508). The KA-1 RNA face of step 2 of the
  server recipe was derived from 9M86, 9U47 and 9U48 (fission-yeast KA-1 with RNA); those are not inputs to the model.
