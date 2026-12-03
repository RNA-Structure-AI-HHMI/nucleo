# R2454: BCL2 5'-UTR RNA G-quadruplex, 6A/11A/17U mutant

CASP17 R2454, an all-group target: entry 2026-07-31, server deadline 2026-08-02, human deadline
2026-08-15. Its sibling R2453 (one base different) was released the same day and later
cancelled by CASP ("wrong sequence"); it has its own record, [`../R2453/`](../R2453/).

## Target

- **Molecule.** A 22-nt engineered construct of BCL2Q, the G-quadruplex element in the 5' UTR of human *BCL2* mRNA,
  from the Sigel laboratory (Zurich). CASP name `RNA_Bcl-2_6A11A17U`: the 22-nt wild type with 6A, 11A and 17U.
- **Chains, ligands, method.** One RNA chain (A1), no ligand; solution NMR. No ions modelled (see below).
- **Sequence.** `GGGCCAUGGGAUGGGAUCUGGG`
- **Fold.** An intramolecular, parallel, three-layer G-quadruplex with propeller loops. Three NMR structures of
  sibling constructs exist (7Q6L, 7Q48, 7QA2; 90.9 % identical, none with this sequence). They all build tract 2
  from G9-G10-G11. R2454 carries 11A, which removes G11 and forces tract 2 to G8-G9-G10, so R2454 has exactly four
  GGG tracts and one register: tetrads (1,8,13,20), (2,9,14,21), (3,10,15,22), loops of 4, 2 and 4 nt. The siblings'
  loops are poorly determined (ensemble RMSF 3-6.7 A); their cores are tight (0.1-1.0 A). The fold needs two K+
  ions, but none of the deposited structures contains any, so none was modelled.
- **Literature.** The 2025 Chem. Sci. paper on the siblings (mutant design, restraint table) and the public abstract
  of a 2026 Zurich dissertation, which reports a second conformation of the wild type with one syn guanine,
  several C2'-endo guanines and an unusual central tetrad. The full text is embargoed; it supplied no coordinates.

## Arms CASP holds

| arm | group | approach |
|---|---|---|
| `base/` | TS488 DASLAB_HHMI_BASE | frozen checkpoints and selection rule, on the joint run's register-threaded templates: the calibrated re0512 fleet's own top 5 by pLDDT (one per cell), relaxed and formatted, no structural filter |
| `server/` | TS859 DASLAB_AI_HHMI_SRV | three pools (two fleets and an atom-template arm, 990 predictions), all relaxed before selection; a gate on exact tetrad geometry and clashscore; 3 template-free and 2 template-fed models |
| `expert/` | TS820 DASLAB_AI_HHMI | our build after the server deadline, with expert review: four template-free pool predictions with the 12 core guanines frozen and the loops re-minimised (two in the siblings' conformation, two in the multi-C2'-endo second conformation), and one engineered hedge with an all-syn 5'-outer tetrad grafted from 6XRQ |

**Why.** Template-free Nucleo cells already form the correct register with all 24 Hoogsteen bonds, so the core was
never in doubt and templates were used only to sharpen it. Templates were threaded by tetrad role, not by sequence,
and carried only the 12 core guanines, because the loops are not measured in the siblings. The work went into
choosing well. Raw predictions are not shippable (median Phenix clashscore 33 over 40 sampled gate-passing raw predictions), so the
whole pool was relaxed first and then gated on the relaxed coordinates; this raised gate-passing R2454 predictions
from 556 to 745 of 990. The two fleets report pLDDT on different scales, so the server arm ranks within each fleet
and caps any one fleet at three models. All five server models pass the gate; BASE model 5 has 22 of 24 Hoogsteen
bonds. BASE model 1 and server model 5 are the same model.

We built TS820 from 2026-08-12 to 08-14 and uploaded it on 08-14, replacing an interim copy of the
server bundle. Models 1-2 take the siblings' conformation (opposite G10 pucker calls), models 3-4 the second
conformation; for all four we froze the 12 core guanines of a pool prediction and minimised the loops.
Model 5 grafts the all-syn tetrad of 6XRQ onto model 3 as a labelled hedge, as the expert asked. Steps:
`expert/RECIPE.md`.

## Research agent input (summarised)

Two research-agent analyses came with the target material, before modelling. Both read the target as a monomeric,
parallel, three-layer RNA G-quadruplex, advised submitting without ions, warned against copying the siblings' loop
coordinates, and judged the MSA uninformative for a fold with no Watson-Crick pairs. Both expected AF3-class models
to need heavy re-ranking on G-quadruplexes; we did not find that. They disagreed on whether R2454 takes the dissertation's
first or second conformation; we modelled both targets in the second, since 11A is a targeted substitution and not
part of the stepwise series that gave the first. One analysis predicted that G10 would not keep the C2'-endo pucker of the siblings' equivalent
G11; our models put C2'-endo at G10 in about 95 % of gate-passing template-free predictions. One analysis brought
7QA2, which turned out to be the most informative sibling; the other's loop-length argument shaped the threaded
templates, which BASE also took through the joint run.
