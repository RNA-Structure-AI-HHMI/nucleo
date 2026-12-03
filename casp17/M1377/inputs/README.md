# M1377 inputs

All inputs of the two traced arms (server TS859, expert TS820). The base arm (TS488) has no recorded inputs.

| file | what | used by |
|---|---|---|
| `json/server_pool/M1377_cond_a.json`, `M1377_cond_a_msa.json` | mode a: 2 VEGF chains (A, B) + RNA (C); RBD atom template; contacts C:67-A:137, C:204-B:137; HBD free | server pool, expert pool part 1 |
| `json/server_pool/M1377_cond_b.json`, `M1377_cond_b_msa.json` | mode b: mode a + 1VGH HBD token template on both protomers | server pool, expert pool part 1 (expert models 1-3) |
| `json/expert_pool/M1377_{epitope_d,epitope_b,shifted_reg,contact_free}.json` | mode b with only the contacts changed (see `../expert/RECIPE.md` step 2) | expert pool part 2 (expert models 4, 5) |
| `templates/vegf_dimer_2VPF_AB.cif` | atom template: PDB 2VPF chains A+B, residues 13-108 (VEGF receptor-binding domain dimer) | all JSONs |
| `templates/hbd_1VGH_CAasC1.cif` | token template: PDB 1VGH chain A, residues 1-55 (VEGF heparin-binding domain, NMR), CA renamed C1' | mode b and expert-pool JSONs |
| `msa/M1377_C.a3m` | rMSA of the 276-nt RNA chain (about 40 shallow hits) | the `_msa` JSONs |

- The `_msa` JSONs differ from their partners only by `unpairedMsaPath`. Protein chains always ran without an MSA.
- No RNA template was used: template searches returned only unrelated RNAs. No fleet spec: all runs called
  `runner/predict_rna.py` directly with the ITT checkpoint.
- Absolute paths inside the JSON files are rewritten to paths relative to this folder (`templates/...`,
  `msa/...`).
- The two template files are cut from public PDB entries by `../server/scripts/build_cond_diagnostics.py`.
