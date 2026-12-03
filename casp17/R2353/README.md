# R2353: Tetrahymena ribozyme, Vc2 receptor mutant (CASP17)

## Target

- One RNA chain, 394 nt, submitted as chain `0`. No ligands, no protein.
- CASP described it as a Tetrahymena ribozyme Vc2 mutant, modified from a natural *Tetrahymena thermophila*
  variant. Human target (`h NucA`), entry date 2026-05-28.
- A group I intron ribozyme. The GAAA tetraloop / tetraloop-receptor (TL/TR) module carries the receptor of the
  Vc2 c-di-GMP riboswitch; the rest is the conserved ribozyme scaffold.
- The fourth of four sibling targets (R2350-R2353, one receptor variant each). Unlike the other three it is the
  longer L-16 construct: five extra 5' nucleotides (GGUUU), so its numbering is shifted by +5. Against R2350 it is
  99.0% identical (the 5' extension plus 4 substitutions, all in the receptor loop region); against R2352 it
  differs at the 4 receptor positions only.
- Reference for the receptor: the crystal structure 3MXH, which carries the Vc2 TL/TR natively.
- Experimental method of the target structure: not known to us.

Sequence:
```
GGUUUGGAGGGAAAAGUUAUCAGGCAUGCACCUGGUAGCUAGUCUUUAAACCAAUAGAUUGCAUCGGUUUAAAAGGCAAGACCGUCAAAUUGCGGGAAAGGGGUCAACAGCCGUUCAGUACCAAGUCUCAGGGGAAACUUUGAGAUGGCCUUGCAAAGGGUAUGGUAAUAAGCUGACGGACAUGGUCCUAACCACGCAGCCAAGUCCUAAACUCAACAGAUCUUCUGUUGAGUAGGAUGCAGUUCACAGACUAAAUGUCGGUCGGGGAAGAUGUAUUCUUCUCAUAAGAUAUAGUCGGACCUCUCCUUAAUGGGAGCUAGCGGAUGAAGUGAUGCAACACUGGAGCCGCUGGGAACUAAUUUGUAUGCGAAAGUAUAUUGAUUAGUUUUGGAGU
```

## What CASP holds

| arm | group | models | built | folder |
|---|---|---|---|---|
| base | TS488 DASLAB_HHMI_BASE | 1-5 | 2026-05-28 | `base/` |
| server | TS859 DASLAB_AI_HHMI_SRV | 1-5 | 2026-05-29 | `server/` |
| expert | TS820 DASLAB_AI_HHMI | 1-5 | 2026-06-09 | `expert/` |

- Base: all five are Nucleo predictions (calibrated_20260424 fleet).
- Server: models 1-3 are Nucleo. **Model 4 is the AlphaFold3 server and model 5 is Protenix v1**, both relaxed and
  reformatted by us.
- Expert: all five are Nucleo. Four come from target-specific inference-time-trained (ITT) checkpoints, which are
  not released; two of those (models 3, 4) were deliberately forced into alternative receptor registers.
- `models.tsv` in each arm gives the source of every model. The held files were matched atom for atom to our local
  bundles and per-model files for this record.

## Inputs (`inputs/`)

- `bare_input.json`: the sequence alone.
- `R2353_A.a3m`: the MSA, 4,809 sequences, from the cluster rMSA pipeline (2.0 MB).
- `A.templates.csv` and `johntbm_manifest.json`: the JohnTBM template search, cutoff 2026-05-27; 4 slots from
  7YC8, 7YCI_N, 7YCI, 7XD7 (Tetrahymena ribozyme cryo-EM structures). Read by the template checkpoints A2 and A4.
- `fleet_spec/`: `calibrated_20260424.yaml` (base), `calibrated_20260424_msa_both.yaml` (server),
  `f0424_msaon_notpl.yaml` (the expert's diverse native pool, templates off). Training-path `description` fields
  are replaced by a note.
- `fleet_variant_json/{base,server,expert}/`: the per-checkpoint JSONs that `fleet_predict.py` wrote and used, paths
  cut to file names.
- `external/af3_server_job_request.json`: the AlphaFold3 server job behind server model 4.
- `expert/itt/`: `3MXH_motif.cif` (the Vc2 receptor cropped from 3MXH), `seq.csv` and `coords_motif_3MXH.csv` (the
  ITT supervision: 16 loop and receptor residues, all heavy atoms) and `infer.json` (the sequence-only inference
  input of every expert ITT model).
- `expert/forcing/`: the backbone-only supervision of the two forced registers, from the 11ntR receptor of 9CBU and
  the IC3 receptor of 9K9G, superposed on the receptor frame of expert model 1.

No contacts were used, and no held model used an atom template as input.

## Approach

**Base (TS488).** The standard automated pipeline:
- the 5-checkpoint calibrated fleet with the MSA on and JohnTBM templates; 75 predictions;
- top 5 by pLDDT, one per checkpoint; rank 1 is template-free A1 at pLDDT 91.6;
- OpenMM relax, keeping raw or relaxed per model by Phenix clashscore (relaxed won on all five).

The target is homolog-rich and the sibling R2350 had already shown that MSA and templates help and that
near-native templates add confidence but not accuracy, so no ablations were run.

**Server (TS859).** The same pipeline on the "MSA both" fleet (each checkpoint with and without the MSA, 150
predictions). After the fleet finished, we ran the AlphaFold Server and Protenix v1 on the same sequence and
supplied their models as an extra pool for the workflow, which compared them with its pool. Both agreed on the
global fold; AlphaFold3 put the 3'-proximal region 7-11 A away from the tight Nucleo pool, and Protenix placed the
5' end differently. The workflow used them to replace two redundant fleet picks (an MSA-off twin at TM 0.995, and
the lowest-pLDDT pick) to cover those mobile ends.

**Expert (TS820).** Built by hand with outside RNA experts.
- An earlier expert campaign for all four siblings (bundles of 06-02 and 06-05, none held) used a residue map with
  a +2 shift. With a map checked by base identity against 3MXH, the plain fleet predictions were already in the
  correct docking register (median 0.99 A, all below 2 A). MassiveFold (8,040 AlphaFold3 models) agreed: every one
  docked the receptor within 1.5 A of 3MXH.
- ITT on the 3MXH receptor tightened the best model to 0.50 A (model 1). With the receptor settled, the genuine
  uncertainty was the added 5' end, which spreads over 4-36 A across the five models.
- The bundle hedges two axes at once, since scoring may judge the 5' domain and the receptor domain separately:
  - models 1, 2 and 5 keep the confident Vc2 register with different 5' ends;
  - model 3 is forced into the wild-type 11ntR register (2.19 A away), the only alternative at 2 A or more that kept
    the global fold;
  - model 4 is forced toward an IC3-like register (1.19 A away); IC3 forcing never reached 2 A.
- Every model passed a global-fold gate: the conserved kissing loop (61-65 / 331-335) formed and TM-score to the apo
  wild-type ribozyme 7EZ0 between 0.926 and 0.951.
- A more conservative bundle (five confident-register models, spread over the 5' end) was built the same day and
  not submitted.

## Expert requests

- Keep one of the fleet models that superpose on the Vc2 receptor of 3MXH and drop the motif-grafted model.
- Add receptor-correct diversity, for example from other checkpoints or MassiveFold models passed through Nucleo,
  with alternatives at least about 2 A from the reference and from each other.

The bundle holds one alternative register at 2 A or more (model 3), one subtle one (model 4) and three 5' end
conformations in the confident register (models 1, 2 and 5).
