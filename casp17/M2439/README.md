# M2439 / R2439: group I intron with its LAGLIDADG maturase I-AniI (CASP17)

M2439 is CASP's re-issue of M1439 with the stoichiometry given (A1B1); the
sequences are identical, so the base and server arms reuse the M1439 bundles; the expert arm's third round ran a new
pool of 1,440 predictions, one of which shipped as model 5. R2439 is CASP's own extraction of the RNA chain from every
M2439 model; we uploaded nothing for it, and its held models are chain `0` of ours.

Related record: [`../M1439/`](../M1439/). CASP re-issued the molecule because the first round (M1439) asked
participants to guess the stoichiometry and the second (M2439) gave the true stoichiometry. Inputs duplicated in
`../M1439/inputs/` (sequences, both M1439 MSAs, the four template files, four fleet specs byte for byte; eight input
JSONs that differ only in relative paths) are kept in both folders so each stands alone.

## Target

- CASP17 M2439, "Intron-protein complex", all-group (human) target, 649 residues, cryo-EM, stoichiometry A1B1.
  Released 2026-07-27; server deadline 2026-07-30, human deadline 2026-08-10. R2439 is the 372-nt RNA alone, same
  dates.
- RNA (372 nt): the Aspergillus nidulans mitochondrial cob intron (AnCOB), a subgroup IB group I intron with no
  open reading frame, with flanking exon sequence at both ends.
- Protein (277 aa): I-AniI, the intron-encoded LAGLIDADG homing endonuclease that also acts as the intron's
  splicing factor (maturase). About 99% identical to the I-AniI part of UniProt P03880; residues 1-22 are a
  mitochondrial leader. Its only structure, PDB 1P8K, is bound to DNA.
- What was known: the intron core folds like other group I introns, and the protein fold is known from 1P8K. How the
  protein sits on the RNA was not known: there was no protein-RNA structure, one residue (R239 in the 1P8K
  numbering, R261 here) is mutationally validated for RNA binding, and footprinting and deletion studies implicate
  several RNA elements (P4-P6 domain, P5a/P5b, P6/P6a, P9 and P9.1).

## What CASP holds

All three groups, models 1-5, for both M2439 and R2439, all Nucleo models. Every held model was matched atom for
atom to a local relaxed model, and its raw prediction to a pool file.

| arm | group | approach |
|---|---|---|
| `base/` | TS488 DASLAB_HHMI_BASE | The M1439 base bundle: frozen `calibrated_20260424` A2 checkpoint, RNA rMSA, protein fold pinned to 1P8K by a token-3D template, docking free; top 5 by pLDDT with an RNA-diversity filter; backbone-restrained OpenMM. |
| `server/` | TS859 DASLAB_AI_HHMI_SRV | The M1439 server bundle (v5h): same pin, plus three cross-chain contacts that steer the protein's basic patch onto the P4-P6 domain, on the contact-specialist checkpoint; five configs hedge the unknown register; farthest-point selection over registers. |
| `expert/` | TS820 DASLAB_AI_HHMI | Expert round 3: the four round-2 models that meet the expert's criteria (ITT and contact-specialist checkpoints, contacts, one with a 1GID-derived atom template), plus one new model with protein contacts on two domains, chosen by the expert. |

Corrections the download forces on the campaign records (one line each):
- The README says round 3 was "ready to upload" and the interim still held; CASP holds round 3 as TS820.
- The server-arms PROVENANCE says R2439 is not filled from M2439; it is, for all three groups.
- The round-3 PROVENANCE names the contact-specialist checkpoint for model 5; the job ran the ITT checkpoint.

## Why each arm

- **Base.** It shows what the frozen fleet does with the joint run's protein pin. From sequence alone the model
  folds I-AniI wrongly (TM 0.33 to 1P8K), so the known fold was pinned (TM 0.81-0.88 in the picks) and the docking
  left to the model. The intron fold is right in all five (51 of 51 core pairs of the comparative model), but the
  protein docks with its DNA-binding face, 42-59 A from the P4-P6 domain.
- **Server.** The pose is the weak axis, so the protein's basic patch was steered onto the P4-P6 domain with three
  contacts. The contact-specialist checkpoint followed contacts much more tightly than the ITT checkpoint (two of three
  satisfied in 97% against 60% of samples), but locked onto one register, so five configs aimed the patch at five
  registers and the picks spread over four of them. Under best-of-5 scoring with no penalty for diversity, spreading
  beats committing when no register has more than about 40% support.
- **Expert.** Built with outside RNA experts, who asked for:
  - more RNA diversity where the fold is uncertain: core and P1 nearly fixed, P9.1, P5a/P5b and the end helix free
    to move by 20-30 A, with a P9.1-loop to P7 hydrogen bond and A152/A153 stacked with an A-minor into P4 (A153 on
    G83:C180);
  - protein contacts on the elements that the binding studies implicate, to P9.1 and to 118-147, ideally by R261;
  - in round 3, the new model whose protein touches both P9.1 and the P6 region, in place of round-2 model 5.

  We scored these features and generated for them. Token contacts set the register of the A-minor but never formed
  the requested pair; an atom template that we built from the 1GID double A-minor did (16 of 200 samples against 0
  of 440). The held bundle has the four round-2 models that meet these criteria and the new model as model 5, which
  misses the P9.1-P7 contact; dropping round-2 model 5 removed the expert arm's only P5a contact, which the server
  and base arms still cover.
