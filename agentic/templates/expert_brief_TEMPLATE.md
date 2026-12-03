# Expert brief: <TARGET> (<molecule, one line>)

<!-- One self-contained HTML page (plus an optional PDF from the same source). No structures in the brief: no embedded 3D
viewers and no structure images or renders; the structures are viewed in the ChimeraX scenes shipped beside it
(review-package). Data figures (plots, a secondary-structure diagram) are fine. Every number is recomputed from the files
in the bundle. Write for a structural biologist who has not seen the campaign. -->

Prepared <date> by <who> for <expert>. Bundle: `<bundle folder>`. ChimeraX scenes: `viz/` (open `viz/open_all.cxc`).

## 1. Summary
Three to five sentences: what the target is, what we predicted, how confident we are and where, and what we need from
the reviewer.

## 2. The target
- Identity, organism / origin, length, chains and stoichiometry, ligands or partners.
- What is known: related experimental structures (PDB ids and how related), secondary structure source, conserved or
  measured features (chemical mapping, covariation).
- What is not known or is low-prior.

## 3. What makes it hard
The specific modelling difficulty (for example a long-range tertiary contact, a ligand pocket, an assembly, a register
ambiguity), and why the model needs help with it.

## 4. How the models were made
One short paragraph each:
- inputs: MSA source and depth, templates and the search verdict (TRUST / SUSPECT), constraints used;
- prediction pool: checkpoints, seeds and samples, conditioning arms;
- selection: the physical-admissibility gate, the ranking, the diversity rule;
- post-processing: relax and its checks.

## 5. The submitted models
- Table, one row per model: rank, source (checkpoint / arm / seed / sample), pLDDT, pTM / gPDE where meaningful, the
  target-specific scores, clash and stereochemistry checks, TM to the nearest related structure if any.
- Up to three data figures (no structure images): the scores as a plot, a secondary-structure diagram with the model
  consensus, a per-residue confidence plot. The ChimeraX scene name next to each model.
- (Ligand or partner targets) The pocket or interface analysis: pose spread across the models, contacts, a per-moiety
  table.

## 6. Checks against independent evidence
Anything outside the model's own confidence: agreement with chemical mapping, comparative secondary structure, a related
structure, distances from the literature. Say plainly what was not checked.

## 7. Open questions for the reviewer
Four to eight concrete questions whose answers change the next iteration. Each names the alternatives and what we would
do under each answer, for example: "Should helix P5 pack against P4 (models 1-3) or against P6 (models 4-5)? If P6, we
re-weight the pool toward the contact-conditioned arm."

## 8. Files
The bundle layout, the run records (`RESULT.md`, `PROVENANCE.md`, `run_log.md`), the scripts that produced the
models, where the full pool lives.

<!-- When the reviewer answers: record each answer next to its question (summarised, with the date), audit any numbers
they give against the structures before acting on them, and start the next iteration from section 7. -->
