# R2341: HIV-1 RRE fragment in a tRNA scaffold (CASP17)

## Target

- CASP17 R2341, titled "RRE core". An all-groups RNA target (archetype A1): one chain of 186 nt, no ligands, no
  protein.
- Released 2026-05-18. The server deadline was 2026-05-20 and the all-groups deadline 2026-06-01.
- What the construct is:
  - residues 1-30 and 150-186 are a tRNA scaffold, identical to the tRNA arms of 8UO6 (an RRE SL-II crystal built in
    the same kind of scaffold);
  - residues 31-149 are the 3' region of the HIV-1 Rev response element (stem-loops III, IV and V; Rfam RF00036
    consensus positions about 125-248, 84% identity);
  - the Rev-binding SL-II three-way junction, the best-studied part of the RRE, is not in the construct.
- Experimental method: not known to us. No experimental structure of this construct was available to us; 8URJ (a
  cryo-EM structure of the full RRE) resolves only stem IIB, which this construct lacks.

## What CASP holds

All three groups, models 1-5 each. Every held model traces exactly to a local relaxed prediction, and all 15 are
Nucleo models (see each `models.tsv`).

| arm | group | approach |
|---|---|---|
| `base/` | TS488 DASLAB_HHMI_BASE | Frozen automated policy: one fleet run (`calibrated_20260424`, 10 effective checkpoints, MSA, template 8UO6), MSA-on predictions only, top 5 by pLDDT with one pick per checkpoint, OpenMM relax. |
| `server/` | TS859 DASLAB_AI_HHMI_SRV | The fleet pool plus 60 predictions from the two template checkpoints given four SL-II conformer structures (9C2K, 9E7G, 9E7D, 9E7E) as templates. Top 5 by pLDDT, one per effective checkpoint, with one rank swapped so that all five lie in distinct 3D basins of the RRE insert. OpenMM relax. |
| `expert/` | TS820 DASLAB_AI_HHMI | Expert-guided rebuild after a closer reading of the construct. Models 1-4 are four 5-stem-loop predictions from distinct insert basins, ranked by gPDE. Model 5 is forced into the documented 4-stem-loop alternative with a contact map, MSA off. OpenMM relax. |

The first campaign record says the AI_HHMI bundle equalled the server bundle. CASP holds the later expert bundle as
TS820, and these records follow the download.

## Why each arm

- **Base** shows what the frozen fleet does with the joint run's single template. 8UO6 was the top hit of both
  template searches and shares the scaffold. MSA and template look complementary: the template covers the scaffold
  and part of the insert, and the MSA is densest on the insert.
- **Server** added the RRE SL-II structures the research agent found, expecting them to add biologically relevant
  conformers. The later analysis showed that SL-II is not in R2341, so these templates align only to short stretches
  (32-45 positions). In practice they acted as a diversity source, not as the intended prior. The critic agent's
  diversity swap followed a check that showed ranks 1 and 4 shared one insert fold.
- **Expert** started from the research agent's brief, with guidance to model the two SL-II conformations described
  in recent literature, to check mutation-sensitive sites, to use published secondary structures as contacts, to
  look at older work on alternative RRE folds, and to keep the large MassiveFold pool as a fallback. Mapping the
  sequence showed that SL-II is absent, so the SL-II plan was dropped.
  - What remained: the scaffold is reliable, the insert's secondary structure is almost certainly 5-SL, and its 3D
    arrangement is very uncertain (the pool spreads 22 A on average on the insert).
  - So four slots spread over well-populated, confident 5-SL basins, and the fifth covers the one documented
    alternative fold, which no unconditioned model produced.

## Folder

- `inputs/`: sequence JSON, MSA, the two template CSVs (8UO6; the four SL-II structures), the 4-SL contact map and
  the fleet spec. Absolute paths inside the copied JSON files are rewritten to relative ones.
- `<arm>/RECIPE.md`, `<arm>/scripts/`, `<arm>/submission/` (the held model files) and `<arm>/models.tsv`.
