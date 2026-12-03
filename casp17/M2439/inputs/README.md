# M2439 / R2439 inputs

Two chains, in CASP subunit order. Input chains are positional (A, B); CASP chains in brackets.

| input chain | CASP | molecule | length |
|---|---|---|---|
| A | 0 | Aspergillus nidulans mitochondrial cob group IB intron (AnCOB), with flanking exon sequence at both ends | 372 nt |
| B | A | I-AniI, LAGLIDADG homing endonuclease / RNA maturase (residues 1-22 are a mitochondrial leader) | 277 aa |

R2439 is the RNA chain alone; CASP extracted it from the M2439 models. M2439 has the same sequences as M1439
(`sequences/rna.seq`, `sequences/prot.seq` match the M2439 and R2439 target pages byte for byte).

| file | used by | what it is |
|---|---|---|
| `sequences/rna.seq`, `sequences/prot.seq` | all | The two target sequences. |
| `msa/M1439_A.a3m` | all | RNA rMSA, 3,007 sequences (rMSA over Rfam / RNAcentral / nt, LSF job 153076420), T to U, inserts stripped, query first. |
| `msa/M1439_B_query_only.a3m` | base, server, expert models 1-4 | The protein query alone (single-sequence protein). |
| `msa/M2439_prot_unpaired.a3m` | expert model 5 | Protein MSA, 7,812 sequences, from the public ColabFold MSA server (environmental and unfiltered sets merged). |
| `templates/scaffold_prot_c1.cif` | all | Token-3D protein fold pin: PDB 1P8K chain Z (I-AniI bound to DNA, 2003) aligned to the query, one `C1'` pseudo-atom per residue at the CA, 254 of 277 residues (query 23-276). Built by `build_protein_pin.py`; `protein_pin_meta.json` records the mapping. |
| `templates/critB_core_bulge_prot_c1.cif` | expert models 3 and 5 | One CIF with two chains: A = 206 RNA `C1'` rows (25-101, 151-156, 166-288) from the constructed CRIT-B model, B = the protein pin above. The RNA rows come from a Nucleo prediction (core from the pool, the 151-156 bulge grafted from 1GID); no deposited RNA coordinates of this intron were used. |
| `templates/critB_atom_tight.cif` | expert models 3 and 5 | Atom template, residues 83, 84, 152, 153, 179, 180 (130 atoms), of the same constructed model: A152/A153 stacked, A153 in the minor groove of G83:C180, as in 1GID (Tetrahymena P4-P6, A183/A184). |
| `json/base/M1439_expert2_free.json` | base | Bare input: both chains + the protein pin. |
| `json/server/M1439_hedge_reg{1..5}.json` | server | The protein pin + three cross-chain contacts per config (register hedge). |
| `json/expert/iter04_cp_ab.json` | expert models 1, 2 | Protein pin + contacts A153-A83, A297-A264 (RNA-RNA) and A312-B261 (RNA-protein), weight 0.8. |
| `json/expert/iter04_cb_p61.json` | expert model 3 | The CRIT-B CIF + atom template (identity mappings) + contact A132-B261, weight 0.8. |
| `json/expert/iter02_arm0_baseline.json` | expert model 4 | Identical to `M1439_hedge_reg4.json`. |
| `json/expert/gen2_cb_cspec__CB_ITT.json` | expert model 5 | The harness-rewritten input passed straight to `predict_rna.py`: CRIT-B CIF + atom template + contact A312-B261 (0.8), RNA and protein MSA paths. |
| `fleet_specs/m1439_expert2.yaml` | base | `calibrated_20260424` and `_re0512` A2_complex_tpl, MSA and template on. |
| `fleet_specs/m1439_contactspec.yaml` | server, expert model 4 | Contact-specialist checkpoint, MSA, template and contacts on. |
| `fleet_specs/m1439_expert3_itt.yaml` | expert models 1, 2 | ITT checkpoint, MSA, template and contacts on, atom template off. |
| `fleet_specs/fleet_spec_atomtpl.yaml` | expert model 3 | As above with atom template on. |
| `fleet_specs/m2439_gen2_cb_itt.yaml` | expert model 5 | Supplies the ITT model name for the direct run. |

Notes:
- Contacts in the JSONs are token-level (RNA C1' to protein CA). `chain_i`/`chain_j` A = RNA, B = protein.
- Every arm except the CRIT-B runs also had a staged RNA `A.templates.csv` that the harness added as
  `template_csv_files`; with `template_cif` present the featurizer ignored it (logged), so those runs had no RNA
  template. The CSVs are not copied. In `gen2_cb_cspec__CB_ITT.json` the ignored CSV path is left as a repo-relative
  path.
- Absolute paths to templates and MSAs were rewritten to the relative paths in this folder; nothing else was
  changed.
- All template donors are public PDB entries (1P8K, 1GID) released long before the target.
