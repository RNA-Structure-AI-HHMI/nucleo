# M2435: human METTL16 bound to the MALAT1 3' triple helix (CASP17)

M2435 is CASP's re-issue of M1435 (same three sequences, now with the stoichiometry stated
as A1B1C1). We ran a new campaign for it from scratch, and the expert arm reuses three relaxed M1435 models.

Related record: [`../M1435/`](../M1435/). CASP re-issued the molecule because the first round (M1435) asked
participants to guess the stoichiometry and the second (M2435) gave the true stoichiometry. Inputs duplicated in
`../M1435/inputs/` (the protein MSA, the query-only RNA a3m as `B.a3m` / `C.a3m`, `M1435_v2_template.cif` and the
contact fleet spec as `m1435_fleet_specs_contact.yaml`, byte for byte) are kept in both folders so each stands alone.

## Target

- CASP17 M2435, all-group (human) protein-RNA target, 622 residues, cryo-EM, stoichiometry A1B1C1. Released
  2026-07-30; server deadline 2026-08-03, human deadline 2026-08-13.
- Protein (562 aa): human METTL16 (UniProt Q86W50): an N-terminal methyltransferase domain (MTD) with the NPPF
  catalytic motif, and a C-terminal VCR / KA-1 region with an arginine-rich loop (382-388, RRKKRER).
- RNA: the MALAT1 3' ENE+A element as two strands, 18 nt (chain `0`) and 42 nt (chain `1`), which together form
  a triple helix: the 42-mer folds back on itself into a duplex and the 18-mer lies in its major groove as the
  third strand. Twelve triples: nine U.A-U, two at the junction and one C+.G-C (C12 of the 18-mer with G37 and C8
  of the 42-mer), with a C-G "reset" doublet (G7-C38) next to it. No ligands.
- What was known: the free RNA is crystallised (PDB 4PLX, 2014) with exactly these sequences, and both protein
  domains have human crystal structures (6DU4, 6M1U) but never together. No METTL16-MALAT1 complex was public.
  Competition assays show that replacing the C+.G-C triple and its neighbour doublet with isosteric U.A-U abolishes
  binding, so METTL16 appears to read the chemistry of those bases; UV crosslinking puts contacts on the Hoogsteen
  (third) strand and the A-rich tract. Where the protein sits on the RNA was not known.

## What CASP holds

All three groups, models 1-5, all Nucleo models (no external predictor). Every held model matches a local relaxed
model exactly; the only extra atoms are the rebuilt 5'-phosphates.

| arm | group | approach |
|---|---|---|
| `base/` | TS488 DASLAB_HHMI_BASE | Frozen policy: `calibrated_20260424` A2_complex_tpl with the 4PLX / 6DU4 / 6M1U token-3D template (RNA strands in one shared slot) and the protein MSA, top 5 of 270 by pLDDT, OpenMM with flat-bottom restraints on the C+.G pair. |
| `server/` | TS859 DASLAB_AI_HHMI_SRV | Contact specialist with the same token template plus a 4PLX atom template and cross-chain contacts aimed at the KA-1 / RRR region; gated on relaxed coordinates (triple annotated by DSSR, protein contact to a base of the site, empty catalytic pocket, planarity) and spread over docking poses; OpenMM with the triple pinned in place. |
| `expert/` | TS820 DASLAB_AI_HHMI | The grafted interim: two server models and three M1435 expert models, with the C+.G-C triple replaced by 4PLX crystal coordinates and re-relaxed with those residues pinned; five of an eight-model menu, approved by the expert. |

Corrections the download forces on the campaign records (one line each):
- `PROGRESS.md` treats the 08-01 AI_HHMI file (a copy of the server bundle) as the AI_HHMI submission, and
  `RESULT.md` did not record the TS820 upload until its 2026-10-03 edit (commit `dev:24`); CASP holds the
  08-12 grafted bundle as TS820.
- The TS820 METHOD text says atom template only, no token template, no contacts; all five parents had the token
  template and contacts, and three had no atom template.

Expert models 1, 4 and 5 share raw predictions with M1435 TS820 models 1, 3 and 4. Every run used 4 recycles,
not 10 (the checkpoint id was passed as `--model_name`).

## Why each arm

- **Base.** The template does the RNA's work: templated runs formed the C+.G-C triple in about 77% of samples and
  template-free runs in none. With the template, all five base models form the triple, but none puts a protein side
  chain on a base of that site, and all five share one docking pose. This is the frozen checkpoints' answer on the
  joint run's template, kept to measure the others against.
- **Server.** The biochemistry says binding depends on the identity of the C+.G-C triple, so a model that folds the
  RNA but leaves that site unread is a model of something that does not bind. The arm aims the protein at the
  site (atom template for the local geometry, contacts for the pose) and then filters hard, because no confidence
  score tracked the triple (correlation with pLDDT 0.035 over 360 templated predictions; pTM read 0.355 on every
  model checked). The price
  is lower global RNA fidelity to 4PLX (0.51-0.61 against the base arm's 0.60-0.65), traded for the
  site being formed and read in all five.
- **Expert.** Review of the M1435 bundles (same molecule) showed that our triple was either broken or had C12 lying
  in the plane of the neighbouring doublet. Neither the model nor minimisation would produce a clean C+.G-C (the
  amber force field has no protonated cytosine), so the crystal triple was grafted in and held fixed while the rest
  relaxed. The five keep the M1435 poses the expert had liked plus two new server poses. Expert feedback, in our
  words:
  - M1435 round 1: the RNA looked good and converged; the C+.G-C triple should be formed, and at least four models
    should have a protein contact to a base atom of it. A 2:1 hedge was suggested, with 1:1 judged most likely.
  - M1435 round 2: the triple fix and the spread of binding modes were welcome, and 1:1 alone was accepted, but C12
    still paired in the plane of a different base pair rather than with G37.
  - M2435 iteration 2: the first five models of the candidate menu made a good set, and grafting the triple from the
    crystal and holding it during minimisation was a good strategy. The first five could mean menu models 01-05 or
    the five marked for upload (01, 07, 04, 02, 03); we uploaded the marked five.
