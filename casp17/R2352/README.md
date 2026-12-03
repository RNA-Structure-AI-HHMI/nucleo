# R2352: Tetrahymena ribozyme, IC3 receptor mutant (CASP17)

## Target

- One RNA chain, 389 nt (submitted as chain `0`). CASP: "Tetrahymena Ribozyme IC3 mutant RNA", a human-category
  target (`h NucA`), entry date 2026-05-27. Sequence in `inputs/bare_input.json`.
- The construct is the Tetrahymena group I intron ribozyme with its tetraloop receptor replaced by the IC3
  receptor: the L5b GAAA tetraloop (residues 129-132) docks into a receptor built from residues 201-207 and
  227-231. The IC3 receptor has one more nucleotide than the wild-type 11-nt receptor (R2352 203). The rest of
  the scaffold is the conserved ribozyme fold.
- Siblings: R2350 (C7.2 receptor, 4 differences: 203, 204, 205, 229), R2351 (R1, 24 differences), R2353 (Vc2).
- The local question is the docking register: whether the loop sits on the IC3 receptor the way it does in the
  public cryo-EM structure 9K9G (an Anabaena group I intron with a native IC3 receptor; not the R2352 molecule),
  or in another register.
- Experimental method of the target structure: not known to us. No ground truth was used.

## What CASP holds

| arm | group | models | folder |
|---|---|---|---|
| base | TS488 DASLAB_HHMI_BASE | 1-5 | `base/` |
| server | TS859 DASLAB_AI_HHMI_SRV | 1-5 | `server/` |
| expert | TS820 DASLAB_AI_HHMI | 1-5 | `expert/` |

- All 15 models are Nucleo. No non-Nucleo model is in any held bundle.
- The first-day campaign record says TS820 got a copy of the server bundle. The CASP download says TS820 is the
  corrected expert bundle uploaded 2026-06-09, and the download wins.

## Inputs (`inputs/`)

- `bare_input.json`: the sequence, RNA only, the input of all three arms.
- `R2352_A.a3m`: rMSA, 4,508 sequences, from the AWS CASP-pipeline cache. Base, server and expert models 2-4 used
  it; expert models 1 and 5 used no MSA.
- JohnTBM template search (cutoff 2026-05-27): `concat_jtbm_submission.csv` and `johntbm_manifest.json` (5
  templates covering all 389 residues); `A.templates.csv`, the top 4 (6WLS, 7YG9_N, 7YCI, 7XD7, all public PDB
  entries), fed to the template checkpoints A2 and A4 in base and server.
- `fleet_spec/`: `calibrated_20260424.yaml` (base), `calibrated_20260424_msa_both.yaml` (server, each checkpoint
  with MSA on and off), `f0424_msaon_notpl.yaml` (the expert native pool, MSA on, templates off). Training-path
  `description` fields are replaced by a note.
- `fleet_variant_json/{base,server}/`: the per-checkpoint JSONs fleet_predict wrote and used (paths cut to file
  names).
- `expert/`:
  - `9K9G_motif.cif`: the 24-residue crop of 9K9G around the docked IC3 loop and receptor, the token template of
    model 2 and the source of the model 1 supervision.
  - `itt/`: the model 1 ITT example (`seq.csv`, `coords_motif.csv` with the 16 mapped 9K9G residues, all heavy
    atoms) and its sequence-only inference input.
  - `perm/`: the 8-cell permutation table and the cell behind model 2 (`R2352_msa1_tok1_atom0.json`).
  - `native_pool/`: the per-checkpoint JSONs behind models 3 and 4.
  - `hedge_itt/`: the model 5 ITT example (backbone-only loop and receptor in the wild-type 11-nt receptor
    register, built from public 9CBU as `template_11ntR_register.pdb`) and its inference input.

No contacts were used.

## Approach

**Base (TS488).** The frozen standard pipeline, kept as the control: MSA on, JohnTBM 4-slot templates for the two
template checkpoints, 75 predictions, top 5 by pLDDT with at most one per checkpoint, OpenMM relax, and Phenix
clashscore arbitration per rank. Ranks 1, 3, 5 shipped relaxed; rank 2 shipped raw (relaxation raised the
clashscore) and rank 4's relaxed file equals the raw model, so two of five are unrelaxed. The top model (A1) is
template-free.

**Server (TS859).** The same inputs with the ten-id fleet (every checkpoint with MSA on and off): 150 predictions,
the same top-5 rule. All five shipped relaxed.

**Expert (TS820).** Built 2026-06-02 to 06-09 around the register question.
- *Premise check.* The campaign expected the fleet to dock the loop about 5 A off the IC3 register. Scored
  against 9K9G with a register metric that reads about 5.5 A for a one-base-pair shift, every native prediction
  was already within 1.5-2.2 A. There was no register to fix. MassiveFold (AlphaFold3) models agreed.
- *First feedback* (on bundles from the shared R2350-R2353 folder, never held). The expert saw that the native
  models already share the IC3 base pairing of 9K9G, rejected a grafted model for its holes, and asked for a
  clean model close to the reference plus more diversity.
- *Three pools.* Inference-time training (ITT) on the 9K9G loop and receptor (20 steps, sequence-only sampling)
  tightened the register to 1.0-1.1 A. A permutation sweep used the 9K9G motif as token template. A new MSA-on
  native pool gave more fleet samples. Ten picks went to the expert.
- *Second feedback.* The expert liked the set, noted that the three kinds of model differ in global fold while
  sharing the base pairing, suggested one of each and at most one MassiveFold model, and asked again for more
  diversity. The pool had a single register, so we built one hedge: an ITT run on a backbone-only motif in the
  wild-type 11-nt receptor register (from 9CBU). It moved the loop to the other register (dock 130-204, about
  4 A from the IC3 dock). The expert asked whether the loop adenine stacks on the receptor in the hedge; it does,
  as in the wild-type structure.
- *Third feedback, after the hedge bundle was uploaded.* The expert saw deviations outside the receptor and a
  missing long-range kissing loop. Our top ITT model had that loop open (TM 0.888 to the apo wild-type ribozyme
  7EZ0), and the MassiveFold model was globally off (TM 0.884). We had selected on the receptor alone.
- *The final bundle.* Every model now passes a global-fold gate (kissing loop 56-60 / 326-330 formed, TM to 7EZ0
  about 0.95 or higher). Models 1-4 dock the IC3 register: the cleanest ITT model (model 1), the token-template
  model (2) and two fleet natives (3, 4). Model 5 is the 11-nt-register hedge, re-picked from the hedge pool for
  an intact fold.
