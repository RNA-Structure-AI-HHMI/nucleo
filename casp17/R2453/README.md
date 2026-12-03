# R2453: BCL2 5'-UTR RNA G-quadruplex, variant 6A17U (cancelled)

**CASP cancelled this target.** The CASP17 target list marks R2453 "Canceled - wrong sequence". The posted name
(RNA_Bcl-2_6A17U) does not describe the posted sequence, which also carries 11A and 16G; the campaign noticed the
mismatch and modelled the posted sequence. CASP still holds all three of our bundles, but they will not be assessed.
This folder is kept as a record of the method. The sister target R2454 (same campaign, one base different) was not
cancelled.

All-group target: entry 2026-07-31, server deadline 2026-08-02, human deadline 2026-08-15.

## Target

- **Molecule.** A 22-nt engineered construct of the human BCL2 5'-UTR RNA G-quadruplex. Solution NMR. One RNA chain
  (A1), no protein, no ligand, no ions modelled.
- **Sequence.** `GGGCCAUGGGAUGGGGUCUGGG`. R2454 is the same sequence with A at position 16.
- **Fold.** An intramolecular, parallel, three-layer G-quadruplex with propeller loops. Three earlier NMR structures of
  the same construct series (PDB 7Q6L, 7Q48, 7QA2, released 2022-11, 86.4 % identity to R2453, none with the target
  sequence) all use guanine tract 2 = G9-G10-G11. The 11A substitution removes G11, so tract 2 must be G8-G9-G10 here.
  The open question is tract 3, a run of four guanines (G13-G16) of which three can sit in the tetrads:
  - register A: G13-G14-G15, G16 left in the loop (the workflow's prior about 60 %);
  - register C (bulged): G16 recruited and G14 or G15 turned out of the stack (about 22 %);
  - register B: G14-G15-G16, G13 left out (about 18 %).

## Arms CASP holds

| arm | group | approach |
|---|---|---|
| `base/` | TS488 DASLAB_HHMI_BASE | frozen checkpoints and selection rule, on the joint run's register-threaded templates: the calibrated re0512 fleet's own top 5 by pLDDT, one per fleet cell, no structural filter; then a light OpenMM relax per model |
| `server/` | TS859 DASLAB_AI_HHMI_SRV | the whole 2,100-prediction pool relaxed first, then a G-quadruplex admissibility gate, then confidence ranking within each fleet; three register-A models plus one register-B and one bulged-register hedge |
| `expert/` | TS820 DASLAB_AI_HHMI | our bundle after expert review, uploaded 2026-08-14 in place of an interim copy of the server set: two models for the expert's syn-G16 reading (a sampled bulged-register model, and a register-A model whose stacked G16 base we turned to syn), then three plain all-anti models (register A with G16 at the rim, register A with G16 capping from an ITT checkpoint, register B) |

(The campaign calls the TS859 set "EXPERT", its name for the target-specific server arm; it is the server arm here.)

**Why.** The models form the G-quadruplex core easily, with or without templates, so the target is decided by the
tract-3 register and the loops. The templates were threaded by tetrad role, not by residue index, and only the twelve
core guanines were transferred, because the deposited loops are poorly determined (3-6.7 A per-residue spread across
the NMR ensembles). The register is not settled by the data, so the server arm spends one slot each on the two
alternatives and keeps the leading hypothesis at rank 1. Register B never formed through a C1'-only token template;
an atom-level template on the conditioning specialist built it reliably, and the same route gave the bulged model.
BASE is shipped unchanged as the automated comparison. Three of its five models fail the campaign's QC: model 1 is
shipped unrelaxed at Phenix clashscore 72, model 4 has no tetrads, and model 5 is one Hoogsteen bond short.

We built the held TS820 set with Nucleo code over rounds of review with an RNA structure expert (2026-08-03 to
2026-08-14). The expert's last reading treats R2453 as a lock mutant of a parent construct whose bulged residue 16 is
syn and stacks on the 3'-outer tetrad. Model 1 (register C15, G15 bulged, G16 syn inside the 3'-outer tetrad) is a
sampled prediction. For model 2 we took a register-A prediction with G16 stacked in anti and turned the G16 base 180
degrees to syn, because none of 4,159 register-A pool models had G16 both syn and stacked. Models 3-5 are plain
all-anti quadruplexes; model 4 comes from an ITT checkpoint trained to cap G16 on the 3'-outer tetrad. All five match
our upload file atom for atom. `expert/RECIPE.md` gives the steps and marks the ones the campaign files leave open.

Base models 2, 4 and 5 are not the predictions its frozen manifest names: the selector matched picks by (cell,
seed, sample) across both register arms, and the register-B rows won. Models 2 and 4 are template-fed with the
register-B template (heavy-atom RMSD 0.56 and 0.46 A to the register-B predictions, 2.43 and 3.30 A to the
register-A ones); model 5 is template-free, so the swap does not change its inputs.

## Research agent input (summarised)

Two research-agent analyses came with the target material, before the run. They agreed with us that the targets are
monomeric parallel three-layer quadruplexes, that no ions should be submitted, that the sibling structures are
legitimate templates, that loop coordinates should not be transferred, and that the MSA carries no register signal.
They disagreed with each other about which target matches the second conformation described in the structure
provider's thesis. One gave the bulged and the register-A hypotheses about equal weight. The other brought 7QA2 and
had already measured the loop-stacking geometry we later reproduced. Both expected AF3-class models to struggle with
G-quadruplexes; our template-free cells did not. One predicted that the last guanine of tract 2 would change sugar
pucker in these constructs; our models keep it C2'-endo. A review package was built on 2026-08-01; the expert
feedback that followed shaped the TS820 set above.
