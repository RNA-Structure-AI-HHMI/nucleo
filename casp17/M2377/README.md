# M2377: VEGF165 dimer bound by a bivalent pegaptanib-display RNA origami, two conformers (CASP17)

Covers M2377v1, M2377v2, R2377v1 and R2377v2. M2377 is the re-release of M1377 (same protein and
RNA sequences), with the stoichiometry now given and the RNA said to be present in two conformers. M1377 has its own
record.

Related record: [`../M1377/`](../M1377/). CASP re-issued the molecule because the first round (M1377) asked
participants to guess the stoichiometry and the second (M2377) gave the true stoichiometry. Inputs duplicated in
`../M1377/inputs/` (the two protein template CIFs and the RNA MSA byte for byte; five input JSONs that differ only in
relative paths) are kept in both folders so each stands alone.

## Target

- CASP17 M2377v1 and M2377v2: human-category hybrid targets in the ensemble class, 462 residues, method EM, released
  2026-06-24; server deadline 2026-06-27, human deadline 2026-07-08. Stoichiometry A2B1. One bundle of five models per
  conformer.
- R2377v1 and R2377v2: the RNA alone (276 nt, ensemble class). We uploaded nothing for them; CASP filled them with
  chain `0` (the RNA) of each group's M2377 models, model for model (checked for all 30).
- Components:
  - two copies of VEGF-A165 (UniProt P15692-4), 186 residues with a C-terminal His tag: a disulfide-linked dimer of
    the receptor-binding domain (RBD; crystal structure 2VPF) plus a flexibly linked heparin-binding domain per
    protomer (HBD, residues 111-165; NMR structure 1VGH of the isolated domain);
  - one 276-nt designed RNA: a paranemic-crossover triangle origami (close to PDB 8BTZ) displaying two copies of the
    pegaptanib aptamer core (nt 57-79 and 194-216), one per protomer, C2 symmetric. No ligands.
- The one residue-level fact: pegaptanib U14 photo-crosslinks to VEGF Cys137 (here U67 to chain A and U204 to chain B).

## What CASP holds

All three groups, five models per conformer, chains `A`, `B` (VEGF) and `0` (RNA), 8850 atoms per model. Every model
is a Nucleo prediction; no external predictor is in any bundle. All 30 M2377 models reuse predictions made for M1377;
three TS820 models are near-copies of M1377 TS820 models (C1' RMSD 0.07-0.27 A, the same raw prediction relaxed
separately).

| arm | group | approach |
|---|---|---|
| `base/` | TS488 DASLAB_HHMI_BASE | Frozen fleet checkpoint `A2_complex_tpl`, RBD pinned by a 2VPF token template, no MSA, no contacts. Top ten by pLDDT among valid predictions, split 5/5 with no conformer logic. |
| `server/` | TS859 DASLAB_AI_HHMI_SRV | ITT checkpoint with the RBD pinned by a 2VPF atom template, the HBD guided by a 1VGH token template (6 of 10 models) and crosslink contacts. The pool split by RNA fold: v1 = native triangle, v2 = deviated; five per fold by an interface affinity score after threading and diversity screens. |
| (in `server/`) | TS820 DASLAB_AI_HHMI | The same ten models, re-partitioned after expert review so that each bundle spans both folds and both HBD spacings. Coordinates unchanged. |

TS820 is a re-partition of TS859, so there is no `expert/` folder: `server/RECIPE.md` ("Also held as TS820") records
the recut and its mapping, `server/models.tsv` gives each model's TS820 name, and the recut scripts
(`build_recut.py`, `score_sim.py`) are in `server/scripts/`.

Corrections the download forces on the records (one line each): R2377v1/v2 exist and hold our models although the
records say M2377 has no R counterpart; the held TS820 is the 2026-07-08 recut, not the 06-27 upload; the uploaded
METHOD texts say every server/expert model used the 1VGH template (four did not) and that BASE took at most two per
seed (it took three from two seeds).

## Why each arm

- **Base.** The frozen baseline. The frozen checkpoints misfold VEGF from sequence, and `A2_complex_tpl` is the
  only frozen one that follows a protein template, so the RBD dimer was pinned with it. The pool is low-confidence
  (pLDDT 52-54) and about half of it fails a break or C2 gate, so the gate matters more than the ranking. No attempt
  to model two conformers.
- **Server.** M1377 had shown what this complex needs: an atom template to fold the RBD dimer, a token template for
  the HBD, and contacts to place each aptamer on its protomer. Two conformers need a real difference in the
  RNA. A first idea, a crossed register (each aptamer on the opposite protomer), was dropped: the M1377 campaign's
  records had noted, and a test confirmed, that chain-permutation scoring makes crossed and uncrossed the
  same. The pool did contain two distinct global folds of the RNA scaffold (native triangle, TM to 8BTZ about 0.7,
  vs a deviated fold, about 0.4; RNA TM between them 0.35), so v1 took native models and v2 deviated ones. Within
  each, the M1377 campaign's affinity score (E_biv) ranks the aptamer-HBD interface, which by the workflow's reading of
  the CASP16 RNA-protein assessment carries about 40% of the score.
- **TS820 (expert recut).** The experts asked for:
  - bundles that cover the case where the true RNA takes neither state, or two states near the same model;
  - a split that fits the CASP16 two-state scoring and the scoring of the RNA alone as R targets.

  We simulated that scoring (greedy set-to-reference assignment, best of five per state, no distinctness penalty)
  over the pool: the uploaded split was the worst of all 126 ways to divide the ten models, because it also
  confounded fold with HBD spacing. The recut puts both folds and both spacings in each bundle, with a confident
  native model anchoring each, and moves existing models only, since re-relaxing would have changed locked
  coordinates.
