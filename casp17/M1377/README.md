# M1377: VEGF165 dimer bound by a bivalent pegaptanib-display RNA origami (CASP17)

CASP re-released the same molecule on 2026-06-24 as M2377v1 and M2377v2 (two RNA
conformers, stoichiometry given as A2B1); those targets have their own record.

Related record: [`../M2377/`](../M2377/). CASP re-issued the molecule because the first round (M1377) asked
participants to guess the stoichiometry and the second (M2377) gave the true stoichiometry. Inputs duplicated in
`../M2377/inputs/` (the two protein template CIFs and the RNA MSA byte for byte; five input JSONs that differ only in
relative paths) are kept in both folders so each stands alone.

## Target

- CASP17 M1377, a human-category hybrid (protein-RNA) assembly target: 462 residues (one protein copy plus the
  RNA), method EM. Released 2026-06-10; server deadline 2026-06-13, human deadline 2026-06-24. Stoichiometry was not given.
- Components (our reading; the 2:1 ratio was later confirmed by the M2377 stoichiometry):
  - two copies of VEGF-A165 (UniProt P15692-4), a 186-residue construct: mature residues 1-165 plus a C-terminal
    His tag. A disulfide-linked homodimer with two domains per protomer: the receptor-binding domain (RBD, crystal
    structures such as 2VPF) and the flexibly linked heparin-binding domain (HBD, residues 111-165, NMR structure
    1VGH of the isolated domain);
  - one 276-nt designed RNA, a paranemic-crossover triangle origami (close to PDB 8BTZ) that displays two copies of
    the pegaptanib aptamer core (nt 57-79 and 194-216).
- Assembly A2R1 with C2 symmetry: one aptamer arm per protomer. No ligands.
- The one residue-level fact: pegaptanib U14 photo-crosslinks to VEGF Cys137 in the HBD. Here that is RNA U67 to
  chain A Cys137 and U204 to chain B Cys137.
- No experimental structure of a pegaptanib-VEGF complex existed; this target would be the first.

## What CASP holds

All three groups, models 1-5 each, chains `A`, `B` (protein) and `0` (RNA), except base models 1, 2 and 4, which
are RNA only. The server and expert models are Nucleo models; the base models are DASLAB server output, assumed
Nucleo but not traced (see each `models.tsv`). No external predictor is in any bundle.

| arm | group | approach |
|---|---|---|
| `base/` | TS488 DASLAB_HHMI_BASE | An automated BASE run whose inputs and settings are not recorded. Two full-assembly models and three RNA-only ones. |
| `server/` | TS859 DASLAB_AI_HHMI_SRV | ITT checkpoint with the RBD pinned by a 2VPF atom template, the HBD guided by a 1VGH token template (4 of 5 models) and U67/U204-Cys137 contacts. 150 predictions, gated for breaks, C2 symmetry and the crosslink anchor, top 5 by gPDE with one interface-diversity swap, OpenMM, then a restrained base-stack steer on 4 models. |
| `expert/` | TS820 DASLAB_AI_HHMI | Same checkpoint and protein pinning, but the interface sampled under four contact hypotheses (310 predictions). Gated for topology, breaks and C2, ranked by gPDE plus a basic-patch affinity score, and composed as a pose hedge: 3 crosslink-region models, 1 epitope-only, 1 shifted register. |

Corrections the download forces on the campaign records (one line each):
- All three uploads of 2026-06-13 were rejected for numeric protein chain labels, although the records say
  "submitted".
- The documented BASE build made in the agent session was never held; TS488 is a different automated set, saved on
  2026-06-12.
- TS859 is the chain-relabelled copy of the steered server bundle, uploaded after the server deadline.
- TS820 is expert iteration 2 (2026-06-21), not iteration 1.

Server models 1, 2 and 5 have a protein chain threaded through a closed RNA ring (Gauss linking number, checked
after the fact); the expert models are all free of threading and arm links.

Expert model 1 and server model 4 come from the same raw prediction (mode b, MSA on, seed 505, sample 2), processed by
different steers.

## Why each arm

- **Base.** Whatever produced it, it shows the unattended baseline. Its models 1, 2 and 4 carry no protein, so they
  cannot score on the protein or the interface.
- **Server.** The RNA-trained checkpoints did not fold VEGF from sequence (RBD TM about 0.27, even with the RNA
  removed). Pinning the RBD dimer with an atom template gave RBD TM 0.99. The HBD needed its own token template (HBD
  TM 0.25-0.33 without, 0.69-0.81 with). The contacts lock the crosslink register. The unconditioned model already
  built a C2-symmetric clamp of both arms on both protomers, so conditioning worked with the model's prior, not
  against it. One HBD-free model was kept as a diversity slot. The steer pulled each U14 base onto its Cys137 to
  model the crosslink contact.
- **Expert.** Built with outside RNA experts, who asked for:
  - no protein domain passing through closed RNA loops near the interface, as in two models, since an aptamer
    cannot dock that way onto a folded protein and relaxation cannot undo it;
  - alternative poses ranked by an affinity-aware score, with the HBD basic surface as the binding site and U14 near
    Cys137 as a likely contact, since the exact U14-Cys137 stack rests on one crosslink experiment;
  - a distinct fifth pose in place of one of the two similar models 3 and 4, or failing that another
    crosslink-guided model from the better-scoring batch.

  The held bundle (iteration 2) is a pose hedge free of threading: 3 crosslink-region models, 1 epitope-only, 1
  shifted register. No good distinct pose existed, so we replaced model 3 with a crosslink-region model.

## Folder

- `inputs/`: input JSONs of both pools, the two protein template files and the RNA MSA (see `inputs/README.md`).
- `<arm>/RECIPE.md`, `<arm>/scripts/` (none for base), `<arm>/submission/` (the held model files) and
  `<arm>/models.tsv`.
