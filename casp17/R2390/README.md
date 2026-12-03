# R2390: mini NAD+-II riboswitch with NMN (CASP17)

## Target

- CASP17 R2390, "RNA-NMN complex". One RNA chain of 34 nt (stoichiometry A1 in the CASP target list) plus one NMN
  (nicotinamide mononucleotide, `CCD_NMN`, 22 heavy atoms); ligand task P. A human ("h") target: released
  2026-06-17, server deadline 2026-06-19, human deadline 2026-07-01.
- Sequence: `GGUGGGUUCUUCCUCGCCACGGUAAAAACAAGGA`.
- Experimental method: X-ray (target metadata). No experimental structure of this construct was available to us.
- What it is: the aptamer of a mini NAD+-II riboswitch (pnuC motif, Rfam RF04326), a natural bacterial element and
  a shorter sibling of R2387 (about 85% identical). NMN is the nicotinamide half of NAD+, the part the NAD+-II class
  reads. A sequence and title search over PDB metadata found the family through the 9-nt `UAAAAACAA` tract shared
  with every NAD+-II crystal (8GXB, 8GXC, 8HBA, 8HB8, 8HB1, 8HB3, 8I3Z; all older than the target). JohnTBM put the
  family only in its weakest slot, and KamiTBM found nothing related.
- Expected architecture: P1 stem 1-6::13-18; an H-type pseudoknot that pairs the P1 loop with the 3' end and so
  hides the ribosome-binding site `AAGGA` (30-34); an A-tract (A24-A28) minor-groove triplex; the nicotinamide pocket
  at the junction. The homolog MSA is shallow (20 sequences). The parent crystals are longer, carry a U1A
  crystallisation insert, and several are two-strand constructs, so they fix the family and the pocket better than
  the global fold of this 34-mer.
- R2390 lacks the base quartet of R2387: its short construct drops the quartet's G and the adenine partner of U8.
  DSSR on our models finds A-minor triples and no quartet.

## What CASP holds

All three groups, models 1-5 each. The server and expert groups also have a ligand-pose (LG) file per model, with the
same coordinates as the TS file; we made the LG files as a format conversion. Base and server models
trace to local files atom for atom and are all Nucleo models.
The expert group holds our v40f bundle, traced atom for atom to the campaign files:
models 1-3 are an engineered build of the 8HB8 binding hypothesis, and models 4-5 are server models 4-5 without the
5'-OP3.

| arm | group | approach |
|---|---|---|
| `base/` | TS488 DASLAB_HHMI_BASE | Frozen checkpoints and selection rule, on the joint run's inputs: one `calibrated_20260424` fleet run (MSA on, C1' templates 8HB8 + 8HBA from the agent session's search, NMN given to all checkpoints), top 5 by pLDDT with one pick per checkpoint, OpenMM relax, holo relax of the two models with NMN, then a graft of the raw 5'-phosphate and planar bases onto the relaxed models (a stereochemistry fix we made after the first build and re-ran). Mixed bundle: 2 models with NMN, 3 RNA only. |
| `server/` | TS859 DASLAB_AI_HHMI_SRV | Pseudoknot-register and NMN-pose hedge from a scored pool of 405 predictions. Models 1-3 are unconditioned predictions chosen by TM-score to the insert-free core of the 8HB8 crystal and by distinct NMN poses; models 4-5 come from the contact specialist checkpoint with five contacts forcing the pseudoknot 7-11::30-34 (MSA off). All five with NMN. Same relax and graft as base. |
| `expert/` | TS820 DASLAB_AI_HHMI | Our build with Nucleo code (bundle v40f). Models 1-3: an inference-time trained (ITT) model supervised on 8HB8-derived P1, pseudoknot and NMN motifs, then a transplant of the 8HB8 pocket and NMN, break closing, an NMN shift, G6-C15 coplanarity repairs and declashing; model 2 is a local variant of model 1 and model 3 a second prediction of the same fold. Models 4-5 = server models 4-5. All five with NMN. |

Records that disagree with the download, which these files follow: the PROVENANCE says the AI_HHMI arm was "not
built" (CASP holds TS820 1-5), and the bundle notes name a git tag `casp17-r2390-final` that does not exist. Earlier
campaign notes name v40d as the final bundle and the later index calls v40f the latest build; CASP holds v40f.

## Why each arm

- **Base** shows what the frozen fleet does with the family MSA and the two closest parents, found by the agent
  session's search, as C1' templates.
  Every checkpoint got the NMN; the RNA-only checkpoints drop it, so the bundle mixes holo and apo models.
- **Server.** The mechanism score showed that the unconditioned pool never formed the pseudoknot in the register the
  research agent's brief proposed (0 of 75 base predictions). Reading the pairs showed that the confident
  predictions do hide the ribosome-binding site, but in a shifted register: by DSSR, P1 2-5::17-20 with the
  pseudoknot 11-14::31-34. That register had the higher pLDDT and the higher TM-score to the 8HB8 core (mean 0.35
  against 0.26 for the forced models). The proposed register 7-11::30-34 is the insert-free analogue of the 8HB8
  pseudoknot and fits the MSA (U8 with G33 in 17 of 17 sequences), but the MSA is shallow. Neither won, so the arm
  hedged the register, and spread the NMN poses (2.5-7.0 A apart) because the pose was the least determined feature.
  - Forcing the register with contacts worked (14 of 15 forced predictions formed all five pairs). The 11-contact
    variant (P1 plus pseudoknot) stayed clashy after relax, so the 5-contact models were used.
  - A further run that also pinned the NMN to its 8HB8 crystal pose with an atom template made the pocket worse (2 of
    15 seated the NMN well, against 20 of 30 unconditioned holo models) and was not used.
  - By DSSR, server model 3, labelled "natural register" by the selection, is in the forced register less its
    terminal pair, so the held bundle is two model-preferred and three forced-register models.
- **Expert.** We built models 1-3 around the 8HB8 crystal: we mapped its P1, pseudoknot and NMN
  pocket onto R2390, trained a checkpoint on that motif, and repaired the prediction with targeted scripts
  (transplant, break closing, NMN shift, G6-C15 coplanarity, declash). Models 1-3 share the register our
  unconditioned checkpoints prefer; server models 4-5 take the forced register, a 3 to 2 register hedge. Models
  1-2 carry pLDDT copied from another prediction of the same fold. Steps and gaps: `expert/RECIPE.md`.
- **Research agent brief, in summary:** before modelling, a research agent's brief placed the target in the mini
  NAD+-II class, proposed the P1 stem, the pseudoknot 7-11::30-34 that hides the ribosome-binding site, the A-tract
  triplex and a single nicotinamide pocket, and suggested the NMN-bound crystals for the pocket and preQ1-I aptamers
  as a global-fold analogue. The agent session's review of that brief agreed with the class call, flagged the chain
  stoichiometry as the main unknown (several parent crystals are two-strand or dimeric), and warned that 20
  conserved sequences give consistency rather than strong covariation. No later expert feedback on the models is
  recorded.

## Folder

- `inputs/`: input JSON, MSA, C1' template CSVs, the forced-pseudoknot contact input, fleet specs, the NMN reference
  used by the relax scripts.
- `<arm>/RECIPE.md`, `<arm>/submission/` (the held files), `<arm>/models.tsv` and `<arm>/scripts/`.
