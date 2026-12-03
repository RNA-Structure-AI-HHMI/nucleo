# R2390 inputs

Sequence (34 nt): `GGUGGGUUCUUCCUCGCCACGGUAAAAACAAGGA`. Ligand: NMN, nicotinamide mononucleotide (`CCD_NMN`).

These are the inputs of the base and server arms. Expert models 4-5 are server models 4-5, so they used the same
inputs. Expert models 1-3 come from our ITT build; `../expert/RECIPE.md` and the builders in
`../expert/scripts/` describe its inputs (8HB8-derived motifs, supervision coordinates, atom templates, contacts),
which are not in this folder.

| file | used by | what it is, and where it came from |
|---|---|---|
| `bare_input_holo.json` | all fleet pools of both arms | Sequence plus one `CCD_NMN`. The complex checkpoints (A1, A2) predict the NMN with the RNA; the RNA-only checkpoints (A3, A3-wildcard, A4) drop it and predict the RNA alone. `fleet_predict.py` adds the MSA and template CSV per checkpoint. |
| `msa/A.a3m` | every MSA-on run (base models 1-5, server models 1-2) | 19 homologs plus the query, 34 columns. The output `R2390.afa` of an rMSA run from `msa/R2390.fasta` (blastn, nhmmer and cmsearch rounds over RNAcentral and nt), with T changed to U. The homologs are natural genomic copies of the same element; all keep the 3' `AAAAACAA` tract. Shallow, so the server arm ran each checkpoint with MSA on and off. |
| `templates/A.templates.csv` | the template checkpoints A2 and A4 (base models 4 and 5); also given to the server's 2-template pool | Two C1'-only template slots: slot 1 = 8HB8 chain A (NMN-bound NAD+-II crystal), slot 2 = 8HBA chain A (NAD+-bound). All 34 positions filled. Built by `build_manual_templates.py` (the repo's KamiTBM aligner) from the PDB CIFs, after a sequence and title search of PDB entries released before 2026-06-17 found the NAD+-II family through the shared `UAAAAACAA` tract. The crystal constructs carry a U1A crystallisation insert, which the alignment gaps out. Aligned-position identity 71% and 76%. JohnTBM put the family only in its weakest slot and KamiTBM found nothing related, so neither was used. |
| `templates/A.templates_1tpl.csv` | the server's 1-template pool (the pool of server model 2) | Slot 1 only (8HB8 chain A). Server model 2 came from A1, which takes no template, but the other checkpoints of that pool used this file and competed in the selection. |
| `specialist/contact_pkonly_nmn.json` | server models 4 and 5 (= expert models 4 and 5) | Sequence plus NMN plus five contact pairs that force the H-type pseudoknot in the register proposed by the research agent's brief: 7-34, 8-33, 9-32, 10-31, 11-30. Built by `server/scripts/build_specialist_pk_inputs.py`. The run log confirms 5 of 5 pairs mapped. |
| `fleet_specs/calibrated_20260424.yaml` (copy of the development repository's fleet spec) | base | The 5-checkpoint fleet, MSA on. |
| `fleet_specs/calibrated_20260424_msa_both.yaml` | server models 2 and 3 | The same 5 checkpoints, each run with MSA on and off (10 effective checkpoints). Server model 1 came from the base pool, which the server selection also used. |
| `fleet_specs/specialist_contact_msaoff.yaml` | server models 4 and 5 | One checkpoint, `RNAnix-ITT-base_MSA_3DT_atomT_contact_fromscratch_p@0.95_step@23999_ema_0.999`, with MSA off, C1' template off and contacts on. MSA is off because an MSA can override forced contacts. Its comment lines and `description` were copied from the R2387 campaign and still mention the NAD+ pocket and "MSA on"; the `use_msa: false` field is what ran (the log reads `msa=False tpl=False`). |
| `ligand/nmn_template.pdb` | the holo relax of every model with NMN (both arms) | The NMN of the 8HB8 crystal with CCD atom names. `relax_holo_nmn_bb.py` takes bond orders from it, and `restore_nmn_plddt.py` uses its atom order. The scripts expect it at `holo_relax/nmn_template.pdb` in the campaign folder. |

In the fleet specs, the training-run paths in the `description` fields are shortened to repo-relative `output/...`
paths.

Not included, because no held model used them: the 11-contact input `contact_pk_nmn.json` (pseudoknot plus P1; its
models stayed clashy after relax and were replaced by the 5-contact ones), the crystal-pose NMN atom template and its
input (`atomtpl_pose_nmn.json`, `nmn_pocket_8hb8.cif`; a tested arm that made the pocket worse), the sequence-only
`bare_input.json`, the JohnTBM and KamiTBM outputs, and the crystal reference PDBs used for TM-score tiebreaks. They
are not included.
