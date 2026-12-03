# R2350: Tetrahymena ribozyme, C7.2 receptor mutant (CASP17)

## Target

- One RNA chain, 389 nt, submitted as chain `0`. No ligands, no protein.
- CASP described it as a Tetrahymena ribozyme C7.2 mutant, modified from a natural *Tetrahymena thermophila*
  variant. It was a human target (`h NucA`), entry date 2026-05-25.
- The construct is a group I intron ribozyme. The L5b GAAA tetraloop / J6-6a tetraloop-receptor module carries
  the C7.2 receptor sequence; the rest of the ribozyme is the conserved scaffold.
- It is the first of four sibling targets (R2350-R2353, one receptor variant each).
- We assumed that the tetraloop-receptor docking interface separates good from bad models; the scaffold folds
  confidently (TM about 0.97 to a near-native cryo-EM homolog).
- Experimental method of the target structure: not known to us.

Sequence:
```
GGAGGGAAAAGUUAUCAGGCAUGCACCUGGUAGCUAGUCUUUAAACCAAUAGAUUGCAUCGGUUUAAAAGGCAAGACCGUCAAAUUGCGGGAAAGGGGUCAACAGCCGUUCAGUACCAAGUCUCAGGGGAAACUUUGAGAUGGCCUUGCAAAGGGUAUGGUAAUAAGCUGACGGACAUGGUCCUAACCACGCAGCCAAGUCCUGUACUCAACAGAUCUUCUGUUGAGAUGGAUGCAGUUCACAGACUAAAUGUCGGUCGGGGAAGAUGUAUUCUUCUCAUAAGAUAUAGUCGGACCUCUCCUUAAUGGGAGCUAGCGGAUGAAGUGAUGCAACACUGGAGCCGCUGGGAACUAAUUUGUAUGCGAAAGUAUAUUGAUUAGUUUUGGAGU
```

## What CASP holds

| arm | group | models | built | folder |
|---|---|---|---|---|
| base | TS488 DASLAB_HHMI_BASE | 1-5 | 2026-05-27 | `base/` |
| server | TS859 DASLAB_AI_HHMI_SRV | 1-5 | 2026-05-27 | `server/` |
| expert | TS820 DASLAB_AI_HHMI | 1-5 | 2026-06-08 | `expert/` |

- Base and server: all ten models are Nucleo predictions (calibrated_20260424 fleet).
- Expert: model 2 is an AlphaFold3 prediction (MassiveFold), not Nucleo. Models 4 and 5 come from checkpoints
  outside the fleet: an inference-time-trained checkpoint (not released) and the atom-template checkpoint (released as the atom template and contacts specialist).
- `models.tsv` in each arm gives the source of every model.

## Inputs (`inputs/`)

- `bare_input.json`: the sequence alone.
- `R2350_A.a3m`: the MSA, 4,611 sequences. It is the rMSA run on the AWS CASP pipeline before prediction
  started (as for R2351 and R2352), an aligned FASTA converted to a3m.
- `A.templates.csv` and `johntbm_manifest.json`: the JohnTBM template search, cutoff 2026-05-27.
  - Per-residue coordinates from the top 4 hits: 6WLS, 7YG9_N, 7YCI, 7XD7.
  - Read by the template checkpoints A2 and A4 only.
- `fleet_spec/`: `calibrated_20260424.yaml` (base) and `calibrated_20260424_msa_both.yaml` (server).
  - In the first, the training-path `description` fields are replaced by a note.
  - `fleet_variant_json/{base,server}/` holds the per-checkpoint JSONs that `fleet_predict.py` wrote and used, with
    paths cut to file names.
- `expert/atom_template/`:
  - `swm_c72.cif`: the SWM model of the C7.2 receptor, a published Rosetta prediction, not an experimental structure;
  - `R2350_msa1_tok0_atom1.json`: the input of expert model 5, with 16 atom-template residue mappings.
- `expert/itt/`:
  - `seq.csv` and `coords_motif.csv`: the ITT supervision, SWM atoms for 16 loop and receptor residues;
  - `infer_atomtpl.json`: the input of expert model 4;
  - `infer.json`: the sequence-only ITT input (not used by the held model).

No contacts were used. Near-native templates (9CBU / 9CBW) picked in the agent session were tried in the base
campaign and dropped (below).

## Approach

**Base (TS488).** The standard automated pipeline:
- the 5-checkpoint calibrated fleet with MSA on and JohnTBM templates;
- 75 predictions; top 5 by pLDDT, one per checkpoint;
- OpenMM relax, keeping raw or relaxed per model by Phenix clashscore.

The target is homolog-rich, so MSA and templates were used. A template ablation with near-native templates picked in
the agent session (98.7% identity cryo-EM structures) raised pLDDT by 1-2 but did not change accuracy against them,
so they were left out. One model (rank 4) shipped raw because OpenMM failed on it.

**Server (TS859).** The same pipeline on the "MSA both" fleet: each checkpoint with and without the MSA, 150
predictions, top 5 by pLDDT, one per cell. The MSA-off runs add some diversity, mostly from the template
checkpoints. The pool turned out to be one tight, confident basin.

**Expert (TS820).** Built by hand with outside RNA experts.
- An earlier expert-arm campaign (bundles of 06-02 and 06-05, never held) used a hard-coded residue map that
  shifted one receptor strand by +2. That made the fleet's own models look receptor-wrong and a grafted model look
  right. With the corrected map the fleet models were already receptor-correct.
- The final bundle is a best-of-5 hedge on one local question, whether U229 pairs inside the receptor or bulges out:
  - models 1-3 keep U229 paired: the confident fleet model, an AlphaFold3 model for an independent method and a
    different non-canonical pairing pattern, and the most diverse receptor-correct fleet model;
  - models 4-5 bulge U229, as chemical probing suggests: an inference-time-trained (ITT) model and an
    atom-template-conditioned model, both steered toward the SWM receptor model.
- A C1' token template cannot flip a base (0 of 360 such predictions bulged U229). The atom template can, and
  ITT on the atom-template checkpoint brought the receptor to 0.71 A of the SWM model.

## Expert requests

- Keep the confident model, add an AlphaFold3 model, drop the grafted model (it had a hole at the graft junction),
  and replace the two near-copies of model 1 with models chosen from a plot of gPDE against RMSD to model 1.
- Submit some models with U229 bulged, as published CMCT probing data mark it, and try ITT again with the corrected
  residue map.
- Remove the model with a non-planar U205 base.

The held bundle keeps the confident fleet model as model 1, has the AlphaFold3 model as model 2 and bulges U229 in
models 4 and 5; the model with the non-planar U205 base is not in it.
