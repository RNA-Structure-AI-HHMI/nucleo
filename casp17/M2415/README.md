# M2415: human U1 snRNP with a 5' splice-site RNA and a splicing modulator (CASP17)

R2415s0 is CASP's own extraction of the U1 snRNA chain from every M2415 model; we
uploaded nothing for it separately, and its held models are chain `0` of ours.

## Target

- CASP17 M2415, a human-category hybrid target (protein, RNA and ligand), 1,231 residues, cryo-EM. Released
  2026-07-03; server deadline 2026-07-07, human deadline 2026-07-25. Stoichiometry A1B1...L1 (twelve chains).
- Components: U1 snRNA (166 nt), a 10-nt 5' splice-site (5'SS) RNA `AGAGUAAGUC`, U1-70K, U1-A, U1-C and the seven
  Sm proteins, plus one small-molecule splicing modulator (a branaplam-class 1,2,4-triazine; an analog, not
  branaplam itself). Chain table in `inputs/README.md`.
- The modulator binds the minor groove of the U1:5'SS duplex at an unpaired adenine (the -1A) and stabilises the
  duplex. That pocket and the ligand pose are the new content. The rest of the particle is well known: the exact U1
  snRNA sequence is in several earlier PDB entries (3PGW, 6QX9 and others), so the assembly is largely recall.

## What CASP holds

All three groups, models 1-5, for both M2415 and R2415s0. The server and expert groups also have an M2415
ligand-pose (LG) file per model (`M2415LG859_*`, `M2415LG820_*`, in `submission/`), with the same coordinates as the
TS file; who built or uploaded them is not recorded. Every held model is a Nucleo model, traced to a raw
prediction by coordinates (C1' RMSD 0.13-0.17 A after relaxation); no external predictor is in any bundle.

| arm | group | approach |
|---|---|---|
| `base/` | TS488 DASLAB_HHMI_BASE | Frozen checkpoints and selection rule, on the joint run's inputs: two `calibrated_20260424` complex checkpoints, U1 rMSA, four ligand-pocket contacts, no templates; 200 predictions; top 5 by pLDDT behind a ligand-burial gate; backbone-restrained OpenMM. |
| `server/` | TS859 DASLAB_AI_HHMI_SRV | ITT-base checkpoint, sequence only, with the assembly as a C1' template (6QX9 or 4PJO), the drug pocket as an 8R63 atom template and the three anchors as contacts; 600 predictions; gates, gPDE ranking, one isolated-particle hedge; relax with the docked ligand grafted back. |
| `expert/` | TS820 DASLAB_AI_HHMI | Iteration 2 after expert review: three server picks plus two extrahelical -1A hedges from a new run with the -1A untemplated; all re-minimised with pocket and register restraints. |

Corrections the download forces on the campaign records (one line each):
- The server project's PROVENANCE, STATE and target.md say the expert arm was not submitted; CASP holds the
  iteration-2 bundle as TS820 (uploaded 2026-07-23).
- Expert model 4 comes from freeA_N4in seed 771 sample 32, not seed 772 sample 1 as every record says (found here by
  coordinates; not in the audit).

## Why each arm

- **Base.** It shows what the frozen fleet does with the joint run's pocket contacts and burial gate. The fleet did
  not follow the ligand contacts: in all five models the ligand sits about 38 A from its pocket. All five picks are
  from the template-trained checkpoint A2, whose pLDDT (68-70) was well above A1's (49-55).
- **Server.** The work split the geometry by scale. The whole-assembly arrangement went in as a per-residue C1'
  template, because an atom-level template of the full assembly was out of distribution (pLDDT 51, chains 29 A
  off) while the C1' template was followed (arrangement error 35 to 2 A, pLDDT 65 to 82). The pocket went in as an
  8R63 atom template (followed to about 1.1 A); the anchors went in as contacts. U1 residues 1-14 and the 5'SS were
  left untemplated so that the duplex is predicted, not copied. Two particle arrangements were possible (U1 inside
  a spliceosome, 6QX9, or alone, 4PJO), so one 4PJO model was kept as a hedge. A free relax pushed the ligand out of
  the pocket, so the docked pose was grafted back.
- **Expert.** Built with outside RNA experts, who asked for:
  - a second triazine orientation, in which another ring nitrogen points at the -1A and hydrogen-bonds it (every
    model had one ring nitrogen in, two out);
  - at least one model with the -1A extrahelical, since the in-helix position could come from the NMR template;
  - the ligand moved off the RNA, where it sat too close in most models after the first rebuild.

  Freeing the -1A let 60% of a new run place it outside the helix. A restrained minimisation removed the 12-32
  ligand-RNA clashes per model while keeping the anchors and the G(-2):C11 pair. No in-helix model with the flipped
  triazine was both docked and clash-free in 809 predictions. The bundle covers the -1A state (in: models 1, 2, 5;
  out: 3, 4), the triazine orientation (flipped in model 4) and both arrangements (isolated: model 5).
