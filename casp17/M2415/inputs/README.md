# M2415 inputs

Twelve chains plus one ligand, 1,231 residues, in CASP subunit order (input chains A-M; CASP chains in brackets):

| input chain | CASP | molecule | length |
|---|---|---|---|
| A | 0 | U1 snRNA | 166 nt |
| B | 1 | 5' splice-site RNA `AGAGUAAGUC` (the A at position 3 is the -1A) | 10 nt |
| C | A | U1-70K | 218 |
| D | B | U1-A | 113 |
| E | C | U1-C (zinc finger) | 63 |
| F | D | SmD1 | 85 |
| G | E | SmD2 | 108 |
| H | F | SmB | 97 |
| I | G | SmD3 | 126 |
| J | H | SmE | 94 |
| K | I | SmF | 75 |
| L | J | SmG | 76 |
| M | 2 | ligand `l01`, SMILES `CN(C1CC(C)(C)NC(C)(C)C1)c1ncc(nn1)-c1ccc(cc1O)-n1nccn1` | 1 |

The Sm identities above are by sequence (checked against the 6QX9 entity names). The comments in
`build_input.py` label chains F-I as SmD3, SmB, SmD1, SmD2; that is a labelling slip only, the sequences are right.

| file | used by | what it is |
|---|---|---|
| `complex_input.json` | all arms | The bare complex input written by `build_input.py`. |
| `base_contact_input.json` | base | The same plus the four ligand-pocket contacts; written in the agent session. |
| `msa/M2415_A.a3m` | base | rMSA of the U1 snRNA, 6,129 sequences, 166 columns, query first. The server and expert runs did not use an MSA. |
| `msa/M2415_B.a3m` | base | The 5'SS sequence alone. |
| `fleet_specs/smoke_fleet_contact.yaml` | base | A1_complex_no_tpl + A2_complex_tpl, MSA on, contacts on, templates off. |
| `templates/scaffold_6QX9_c1.cif` | server, expert | One `C1'` atom per residue (protein CA renamed) of the U1 snRNP from 6QX9 (cryo-EM pre-B spliceosome): all ten proteins and U1 residues 15-165. Built by `build_scaffold_template.py` + `make_c1_scaffold.py`. |
| `templates/scaffold_4PJO_c1.cif` | server, expert model 5 | The same from 4PJO (X-ray minimal U1 snRNP; no U1-A). |
| `templates/pocket_V3_pip_phen.cif` | server, expert | Atom template from 8R63 (solution NMR, branaplam on the U1:5'SS duplex): 5'SS 2-6, U1 9-12 and 17 ligand atoms shared with branaplam. Built by `build_atom_templates.py`. |
| `grid_inputs/grid_{off,off_Zn,6QX9,6QX9_Zn,4PJO,4PJO_Zn}.json` | server (selection pool) | The six selection cells. `off*` have no scaffold; `_Zn` add one Zn ion. The held picks come from 6QX9_Zn and 4PJO. |
| `grid_inputs/grid_freeA.json`, `grid_freeA_N4in.json` | expert models 3 and 4 | 6QX9_Zn without the -1A in the pocket template and without the R1 contact; `N4in` adds a U1 C11 to ligand N4 contact at weight 0.5. Written by hand. |

All template donors are public PDB entries released before the target's 2026-07-03 release. The raw donor files and
the intermediate heavy-atom scaffolds are not copied. Absolute template paths in the grid
inputs are rewritten to `../templates/`; nothing else in any input was changed.
