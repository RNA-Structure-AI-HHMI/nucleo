# R2452: drz-Mtgn-1, a minimal HDV-like ribozyme

CASP17 R2452, an all-group target: entry 2026-07-29, server deadline 2026-07-31, human deadline
2026-08-12.

## Target

- **Molecule.** drz-Mtgn-1, a 51-nt minimal HDV-like (delta) self-cleaving ribozyme. It was found in a human gut
  metagenome and later assigned to Caudoviricetes phages, so "human" in the CASP entry is the sample, not the
  organism. Identified by an exact sequence match to the published drz-Mtgn-1 query (Nat Commun 2024, theta
  ribozymes).
- **Chains, ligands, method.** One RNA chain (A1), no protein or ligand; NMR structure.
- **Sequence.** `GGUAGCACACCUAUGCGUUCCCGUCGCGCUACUGAUUUAGACUAAAUAGGU`
- **Fold.** A nested double pseudoknot without the P4 domain: P1 1-6:28-33, P2 9-14:46-51, P3 15-17:25-27, P1.1
  19-20:34-35, catalytic cytosine C42, and a U18-G23 trans pair in L3. We derived this from covariation over the 12
  MSA homologs, a RibonanzaNet secondary-structure prediction and homology to the genomic HDV crystal structures.
  We then found that the published family descriptor (Zenodo 10.5281/zenodo.10299930) and the paper's figure give
  the same register. The sequence starts at G1, the nucleotide after the cleavage site, so the molecule is the
  cleavage product and has a 5'-OH.

## Arms CASP holds

| arm | group | approach |
|---|---|---|
| `base/` | TS488 DASLAB_HHMI_BASE | frozen checkpoints and selection rule, on the joint run's inputs: one model per re0512 checkpoint, picked by that checkpoint's own confidence, then ordered by pLDDT |
| `server/` | TS859 DASLAB_AI_HHMI_SRV | structure-aware selection from 1030 predictions on exact DSSR pair calls and the measured catalytic hydrogen bond, measured after relax; a graded set: three full models, one without P1.1, one template-free control |
| (in `server/`) | TS820 DASLAB_AI_HHMI | the server bundle uploaded again: `R2452TS820_k` is byte-identical to `R2452TS859_k`; no expert-curated replacement was uploaded |

CASP also holds the server models as TS820, byte for byte, so there is no `expert/` folder; `server/RECIPE.md` and
`server/models.tsv` record the TS820 copy.

**Why.** Every cell of both fleets forms P1, P2 and P3 with or without a template. P1.1, the defining second
pseudoknot, formed in 1 of 470 template-free predictions and in 52 % of template-fed ones. So the tertiary fold
depends on the template, and the template map had to be built element by element in the agent session (BASE's
template cells took it through the joint run): at about 30 % identity, a sequence aligner mis-registers every
element. Four of the five exact_balanced_20260723 checkpoints never turned the template into P1.1, even at higher
pLDDT than the re0512 A2 checkpoint that always did, so confidence could not rank the template arm. The server arm
therefore selected on exact geometry. BASE is shipped as the automated comparison: three of its five models are
template-free and lack P1.1, and none forms the catalytic contact.

The server set is a ladder. Models 1-3 are one tertiary structure (1.2-1.4 A apart) and span both template maps
for the segment that replaces P4. Model 4 is built from the same template with the P1.1 strands left out, and the
model did not pair them. Model 5 has no template. The workflow hedged on whether P1.1 is present, not on its register.
The only other Watson-Crick-viable register never formed when forced through a template or through contacts, while
positive controls in both channels recovered the published one.

**5'-phosphate.** The official template requires P, OP1 and OP2 on residue 1, but a cleavage product carries a
5'-OH. The phosphate was rebuilt on every model, which leaves a small clash with C42 in two models (Phenix
clashscore 0.61 and 1.23). OST stereochemistry is clean on all 15 models.

## Expert feedback (summarised)

An external expert's independent analysis arrived after the server deadline and was not acted on. It agreed with
our four-helix topology, the catalytic C42 and the product-state reading. It suggested 4PR6 instead of the obsolete
1CX0 as the product-state template, and the CPEB3 ribozyme structures (7QR3 / 7QR4) as references for the local
core only. It flagged a possible decoy: residues 35-47 could form a six-pair helix that pairs C42. It advised
against forcing explicit Mg2+ ions or an exact catalytic hydrogen-bond network, and expected an NMR ensemble with a
partly dynamic core rather than one rigid model. It listed P3 as two pairs (15-27, 16-26), where we model three.
