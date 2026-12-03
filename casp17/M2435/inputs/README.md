# M2435 inputs

Only files that the held arms used. Chain letters are the prediction's: A = METTL16 (562 aa), B = MALAT1 18-nt
strand, C = MALAT1 42-nt strand (CASP chains A, 0, 1).

| path | what | used by |
|---|---|---|
| `sequences/M2435.fasta` | the three CASP sequences (identical to M1435) | all |
| `msa/M1435_A_protein.a3m` | protein MSA, 6,571 sequences (ColabFold), made for M1435 and reused unchanged (same file, same md5) | all |
| `msa/B.a3m`, `msa/C.a3m` | query-only RNA a3m (the RNA MSA was off on purpose) | all |
| `templates/M2435_token3d.cif`, `M2435_token3d.mapping.tsv` | token-3D template: 4PLX chain A for both RNA strands (one shared slot), 6DU4/A 5-301 (MTD), 6M1U/A 310-381 and 513-562 (VCR / KA-1); built by `base/scripts/build_template.py` | base, server, expert models 2-3 |
| `templates/atomtpl_roi.cif` | atom template, 9 RNA residues around the C+.G-C triple (B11-13, C7-9, C36-38), 4PLX coordinates | server models 1, 2, 4; expert models 2-3 |
| `templates/atomtpl_full.cif` | atom template, all 60 RNA residues, 4PLX coordinates | server models 3, 5 |
| `templates/M1435_v2_template.cif` | the M1435 combined token-3D template (4PLX RNA, 6DU4, 6M1U), same slot layout but MTD 1-291 and KA-1 310-562 | expert models 1, 4, 5 |
| `templates/M2435_rna_template.pdb` | the 4PLX RNA in target numbering; reference for RNA obedience and the docking frame in selection | server and expert selection |
| `json/base/` | `M2435_core.bare_input.json` and the per-checkpoint inputs the harness wrote and ran (`*.run.json`) | base |
| `json/server/` | bare inputs and run inputs of the three arms that produced picks (`atc_h3_rrr_doublet`, `atc_h4_crac_hoogsteen`, `atcfull_h4`); contacts and atom-template mappings are inside | server, expert models 2-3 |
| `json/expert_m1435_parents/` | run inputs of the three M1435 contact-grid cells that produced expert models 1, 4, 5 | expert |
| `fleet_specs/m2435_tpl.yaml` | base fleet: `calibrated_20260424` and `_re0512` A2_complex_tpl | base |
| `fleet_specs/m2435_atomtpl_contact.yaml` | contact specialist + ITT checkpoint, atom template and contacts on | server |
| `fleet_specs/m1435_fleet_specs_contact.yaml` | contact specialist, contacts on, atom template off | expert models 1, 4, 5 |
| `selection/scorer_spec.json` | the machine-readable target biology the selection and audit read (triplex map, readout face, pocket, gates) | server selection, audit |

Notes:
- Paths inside `json/` were rewritten; nothing else in those files changed. The originals (the pool `_inputs/*.json`
  and the cells' `bare_input.json`) held absolute site paths. MSA and template paths now
  point at the copies here, relative to the JSON file (`../../msa/`, `../../templates/`); every copy has the same
  md5 as the file the run read (the per-cell `B.a3m` / `C.a3m` are one query-only pair). The `*.templates.csv`
  paths read `<M2435 campaign>/...` or `<M1435 campaign>/...`, the two campaign folders (not included).
- The `*.templates.csv` files the inputs point to are empty placeholders; `template_cif` takes precedence, and the
  run logs confirm `3 slot(s), 469 mapped tokens`. They are not copied.
- The graft in the expert arm used 4PLX coordinates of B.C12, C.G37 and C.C8 (public PDB entry 4PLX, the free RNA,
  released 2014). The grafted coordinates are in the held models; the graft script is not saved.
- No CASP17 reference structure and no official CASP template file are included.
