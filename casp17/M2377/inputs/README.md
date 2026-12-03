# M2377 inputs

M2377 has the same protein and RNA sequences as M1377 (checked against the CASP target pages), so every held model
comes from inputs built for M1377. Only the inputs of cells that supplied a held model are here. The `M1377_` names
are the original ones.

| file | what | used by |
|---|---|---|
| `json/M1377_cond_b_msa.json` | mode b: VEGF chains A, B + RNA chain C; RBD atom template; 1VGH HBD token template on both protomers (chain map A->A, B->A, offset 110); contacts C:67-A:137 and C:204-B:137 (weight 1.0); RNA MSA | server v1 models 1-4 |
| `json/M1377_cond_a_msa.json` | mode a: as mode b without the HBD token template; RNA MSA | server v1 model 5 |
| `json/M1377_cond_a.json` | mode a, no MSA | server v2 models 3-5 |
| `json/M1377_contact_free.json` | mode-b templates, no contacts, no MSA | server v2 model 1 |
| `json/M1377_shifted_reg.json` | mode-b templates, contacts C:69-A:137 and C:206-B:137 (shifted register), no MSA | server v2 model 2 |
| `json/M1377_base_tok.json` | VEGF x2 + RNA; 2VPF RBD dimer as a token template (`template_unified_slot`), no MSA, no contacts | all base models |
| `templates/vegf_dimer_2VPF_AB.cif` | atom template: PDB 2VPF chains A+B, residues 13-108 (VEGF receptor-binding domain dimer) | all server JSONs |
| `templates/hbd_1VGH_CAasC1.cif` | token template: PDB 1VGH chain A, residues 1-55 (VEGF heparin-binding domain, NMR), CA renamed C1' | mode b, contact_free, shifted_reg |
| `templates/vegf_dimer_CAasC1_2VPF_AB.cif` | token template: the 2VPF RBD dimer with CA renamed C1' | base |
| `msa/M1377_C.a3m` | rMSA of the 276-nt RNA (about 40 shallow hits; LSF job 151092099) | the `_msa` JSONs |

- TS820 used no inputs of its own: it re-partitions the server models (`../server/RECIPE.md`).
- Protein chains never had an MSA. No RNA template was used: searches found only unrelated RNAs, and an 8BTZ
  scaffold template tried for M1377 hurt the interface. 8BTZ (the bare paranemic-crossover triangle) was used only
  as a reference to sort models by fold.
- No fleet spec: every run called `runner/predict_rna.py` directly with one checkpoint.
- Absolute paths in the JSONs are rewritten to paths relative to `json/` (`../templates/...`, `../msa/...`). Nothing
  else in the JSONs changed.
- The template files are cut from public PDB entries (`../server/scripts/build_cond_diagnostics.py`,
  `../base/scripts/build_base_inputs.py`).
