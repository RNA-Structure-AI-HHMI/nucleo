# CASP17 M1439: group I intron with its maturase (I-AniI)

CASP replaced M1439 with M2439 (and its RNA-only twin R2439, released 2026-07-27), which re-issue
the same two sequences with the stoichiometry given as A1B1, which is what we had assumed. CASP holds five models
from each of our three groups for M1439 (`$CASP17_ARCHIVE/ours/M1439/`). The re-issue is recorded separately
(campaign `20260729_CASP17_M2439_R2439`); its server and base bundles are these coordinates under a new header.

Related record: [`../M2439/`](../M2439/). CASP re-issued the molecule because the first round (M1439) asked
participants to guess the stoichiometry and the second (M2439) gave the true stoichiometry. Inputs duplicated in
`../M2439/inputs/` (sequences, both MSAs, the four template files, four fleet specs byte for byte; eight input JSONs
that differ only in relative paths) are kept in both folders so each stands alone.

## Target

- Hybrid all-group target, entry 2026-07-13, server deadline 2026-07-16, human deadline 2026-07-27. Method of
  the experimental structure: cryo-EM. 649 residues.
- RNA (our chain A, CASP chain `0`): 372 nt, a group I intron of subgroup IB, the *Aspergillus nidulans*
  mitochondrial cob intron in a form without its open reading frame.
- Protein (our chain B, CASP chain `A`): 277 aa, I-AniI, the LAGLIDADG homing endonuclease that the intron
  encodes and that also acts as its splicing maturase (about 99% identical to UniProt P03880). Residues 1-22
  are an N-terminal extension that the 1P8K crystal construct lacks, so 1P8K residue n is our n + 22.
- No ligands. No co-structure of I-AniI with RNA exists; the only I-AniI structure, PDB 1P8K, is bound to DNA.
- Both chains fold well from known information: the intron core from a deep RNA MSA (our secondary structure
  recovers all 51 core pairs of the comparative model), the protein from 1P8K. The hard part is the interface.

## Arms

| arm | folder | CASP model | approach |
|---|---|---|---|
| base | `base/` | TS488, DASLAB_HHMI_BASE | frozen fleet, top 5 by pLDDT, protein fold pinned |
| server | `server/` | TS859, DASLAB_AI_HHMI_SRV | contact-steered docking, five-register hedge |
| expert | `expert/` | TS820, DASLAB_AI_HHMI | re-built after two rounds of expert feedback |

All three arms share one foundation, which the workflow decided at the start and BASE took through the joint run:
pin the protein fold to 1P8K through a token-3D template (CA renamed C1'). From sequence alone the model misfolded
I-AniI (TM 0.33 to 1P8K); with the pin it reached 0.87 with the fleet and 0.95-0.97 with the contact checkpoints. A
wrong protein fold would cost points in every arm, and the pin fixes only the fold, not the docking.

**Base.** The frozen `calibrated_20260424` A2 (template) checkpoints, RNA MSA on, the protein pin, no contacts. Top
5 by pLDDT with an RNA-fold diversity filter, then a backbone-restrained OpenMM relax. Its docking is unsteered: the
maturase sits on its DNA-binding face, far from the intron domain the literature implicates.

**Server.** The literature places the maturase's RNA-binding surface on a C-terminal basic patch (K236 / R239 / R243
in 1P8K numbering; R239E uncouples splicing from DNA cleavage) and its footprint on the intron's P4-P6 domain. The
workflow steered the patch onto P4-P6 with three cross-chain contacts on the contact-specialist checkpoint, which
follows contacts much more tightly than the earlier ITT checkpoint. The exact register of the patch on that domain is
unknown, and CASP scores the best of five with no penalty for spread, so five configurations each steered it to a
different register and the five models were chosen to span them (P5a bulge three times, P4/P5 junction, P5b distal).
Four candidate bundles were built; the workflow shipped the fourth ("v5h") after its adversarial review.

**Expert.** The server bundle went to an RNA-structure expert, in two rounds. Summarised as the criteria we
applied, the first round asked for:
- more RNA conformational diversity where nothing holds the fold: the peripheral P9.1 helix, the 5'/3' helix and
  other docking sites of the A-rich bulge on P4;
- a protein pose that reaches more of the RNA elements implicated by binding studies.

After the second round we wrote the feedback and our own analysis of public structures down as four scored
structural criteria before any new generation (`expert/RECIPE.md`):
- CRIT-A: an H-bond from the P9.1 internal loop to P7;
- CRIT-B, a structural criterion modelled on the double A-minor of the Tetrahymena P4-P6 structure (PDB 1GID):
  A152 and A153 stacked, one making an A-minor into P4, preferably A153 into the G83-C180 pair;
- CRIT-C: the core and P1 kept near-invariant while the periphery flexes 20-30 A;
- CRIT-D: protein contact to P9.1 or P6.1, ideally through R261 (R239 in the conventional 1P8K numbering; the
  numbering was checked with the expert).

We generated about 2,000 new samples and hand-picked five models:
- two contact-steered models meeting the P9.1 / P7 and stacking criteria;
- one model built with an atom-level template that copies the double A-minor of the Tetrahymena P4-P6 crystal
  structure (PDB 1GID). This is the only one with the A153 / G83-C180 A-minor of CRIT-B;
- one model mined from an earlier pool that contacts both P9.1 and P6.1;
- one model kept from the server bundle.

The expert reviewed the final set and endorsed sending all five. The expert also judged the wildly different RNA
conformations of the earlier sets biochemically implausible, and found model 3's unexpected binding mode viable.
