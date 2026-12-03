# M1439 inputs

Every input behind the 15 held models. Our model chains: A = RNA (372 nt), B = protein (277 aa). CASP files use
`0` for the RNA and `A` for the protein.

| file | what | used by |
|---|---|---|
| `sequences/rna.seq`, `sequences/prot.seq` | the two CASP target sequences | all |
| `msa/M1439_A.a3m` | RNA rMSA, 3007 sequences (LSF job 153076420), canonicalised | all (passed as `A.a3m` by the fleet harness) |
| `msa/M1439_B_query_only.a3m` | protein query only: the protein ran without an MSA | all |
| `templates/scaffold_prot_c1.cif` | protein token-3D pin: PDB 1P8K chain Z aligned to the query, 254 residues (query 23-276), CA renamed `C1'` | all except expert model 3 |
| `templates/protein_pin_meta.json` | mapping summary written with the pin | record |
| `templates/critB_core_bulge_prot_c1.cif` | one CIF with two chains: A = 206 RNA `C1'` rows (nt 25-101, 151-156, 166-288) from the constructed CRIT-B model, B = the protein pin | expert model 3 |
| `templates/critB_atom_tight.cif` | atom template: nt 83, 84, 152, 153, 179, 180 of the constructed model (A152 / A153 placed from PDB 1GID) | expert model 3 |
| `json/base/M1439_expert2_free.json` | protein pin, no contacts | base 1-5 |
| `json/server/M1439_hedge_reg{1..5}.json` | protein pin + three cross-chain contacts, one register each | server 1-5; reg3 = expert 5; reg4 = expert 4 (iter02 `arm0_baseline` used a byte-identical copy) |
| `json/expert/iter04_cp_ab.json` | protein pin + contacts A153-A83, A297-A264, A312-B261 | expert 1, 2 |
| `json/expert/iter04_cb_p61.json` | combined token-3D CIF + atom template + contact A132-B261 | expert 3 |
| `fleet_specs/m1439_expert2.yaml` | calibrated_20260424 A2_complex_tpl and its re0512 fine-tune | base |
| `fleet_specs/m1439_contactspec.yaml` | contact-specialist checkpoint | server; expert 4, 5 |
| `fleet_specs/m1439_expert3_itt.yaml` | ITT contact checkpoint, atom templates off | expert 1, 2 |
| `fleet_specs/fleet_spec_atomtpl.yaml` | the same ITT checkpoint with `use_atom_template: true` | expert 3 |

- Absolute paths inside the JSON files are rewritten to paths relative to this folder (`templates/...`). Nothing
  else in the JSONs changed (re-serialised with indent 2).
- The fleet harness also passed each arm's `A.templates.csv` (JohnTBM RNA templates for base and server, an RNA
  core-pin CSV for the expert `cp_*` arms). Because every JSON sets `template_cif`, the featurizer dropped the CSV
  every time. No shipped model used a CSV template, so none is copied.
- No RNA secondary-structure or contact constraint beyond the `contact_pairs` in the JSONs was used.
- Template sources are public PDB entries (1P8K, 1GID). The constructed CRIT-B model also contains coordinates
  from one of our own predictions (iter04 `cp_b153` seed 5001 sample 4).
