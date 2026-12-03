# Known issues

Behaviour of the tools to know before you train or compare numbers. Where a fix would change the behaviour that the
released checkpoints or the published numbers were built with, the code keeps the behaviour.

## 1. A resumed training run replays the data order from the start

On a resume (`train_rna.py` from a step checkpoint), the weights, EMA, optimizer, scheduler and step are restored, but
the training sampler restarts at epoch 0 with the run's seed (`nucleo/data/pipeline/dataloader.py`, the sampler's
epoch; `runner/train_rna.py` `init_data`), so the crops seen after the resume repeat those seen from step 0.

- Affected: every crash-resumed training run. Size of the effect unmeasured; the mixture weights and the crops
  themselves are unchanged.
- Fix: set the sampler's epoch (or seed) from the restored step.

## 2. `tm` can come from one USalign mode without a flag

`benchmark/scoring/tools.py` runs USalign in `-TMscore 6` and `-TMscore 2` and reports the larger TM. A mode whose
`Seq_ID` is not 1.000 is dropped; when one mode passes and the other fails, `tm` is that mode's TM with no flag
(`tm_tmscore<mode>` carries the failure).

- Affected: rare targets in every scored set (evals, Agentic Folding benchmark, blind sets). The published numbers
  keep this behaviour. Check `tm_tmscore6` / `tm_tmscore2` in a per-model score row when a target looks off.
- Fix (if wanted): a flag column, or withhold `tm` when either mode fails (a change of the published numbers).

## 3. The two inference paths are not interchangeable per target

`runner/inference_rna.py` (the evals) and `runner/predict_rna.py` / `fleet_predict.py` (the prediction path, Agentic
Folding) feed the model the same tensors apart from chain order, reference conformers, kernels and random streams,
and give the same mean over tens of targets, but per target their distributions of structures can differ. They
differ in numerics, not only in the triangle-attention kernel: `predict_rna.py` runs bf16 autocast (diffusion and
confidence head fp32 up to 2,560 tokens) with `enable_efficient_fusion` and `enable_diffusion_shared_vars_cache` on
and `cuequivariance`; `inference_rna.py` runs fp32 (bf16 only above 2,560 tokens or 20,000 atoms) with both off and
`triattention` ([inference.md](inference.md), section 5a). Putting the prediction path on the evals numerics does not
reproduce the evals path per target either, and GPU type is not the cause.

- Compare a result of the prediction path with a baseline run on the prediction path, not with an evals row.
- **Run-to-run nondeterminism.** The same input, seed and GPU type do not give the same structures on the prediction
  path: atoms can move by tenths of an angstrom on a confident structure and by tens of angstroms on a low-confidence
  one, and best-of-5 moves with them.
- **Same-protocol noise.** Best-of-5 TM moves by up to about 0.06 on single targets between two runs of the same
  seeds on the same GPU type, while means over tens of targets agree to about 0.001. Read single-target
  differences below about 0.05 as noise.
- **Reference conformers.** The evaluation pkls carry nucleotide and ligand conformers from the Protenix CCD
  (`components.v20240608`); training read a newer CCD, and the prediction path reads whichever
  CCD it finds ([install.md](install.md), section 4).

## 4. Identical chains: one entity in training, set per checkpoint at inference

- The key is `data.split_identical_entities`, an inference-only setting carried by each checkpoint's config
  ([checkpoints.md](checkpoints.md), section 4):
  - true (the default; Nucleo post-CASP): every protein, RNA and DNA chain is its own entity, identical copies
    included. `predict_rna.py` / `fleet_predict.py` split a `count: N` entry, and `runner/inference_rna.py` relabels
    the eval pkls' features the same way (`nucleo/data/inference/entity_split.py`);
  - false (every CASP fleet member, both specialists and `configs/ckpt_profiles/protenix_v1.yaml`): one entity per
    identical set.
- Training and its pkls keep one entity per identical set, as do `train_rna.py`'s in-training evaluations.
- Only the relative position encoding reads `entity_id` / `sym_id`: split copies no longer share the same-entity bit
  nor get a relative chain index. `entity_mol_id` stays grouped in the evaluation runner, so its chain permutation
  still matches copies.
- A checkpoint with no config runs on the default (true). This includes a training run's own files and any
  `inference_rna.py --eval_checkpoint_dir` sweep, which reads no sidecar. Pass `--data.split_identical_entities false`
  (or the legacy profile) to run a Protenix v1 checkpoint as it ran.
- Protein copies are untested (the evaluation set holds no protein homomer). Ligand and ion copies are unchanged.

## 5. Chain assignment with identical chains on only one side depends on file order

`benchmark/scoring/align.py` applies its geometric tiebreak only when both the model and the reference have more than
one chain. N identical model chains against a single reference chain (or the reverse) are therefore assigned by the
order of the chains in the file: if one copy is a good match and another is distorted, reordering the chains can
change TM and the correspondence-based RMSD. The published numbers keep this behaviour.

- Not exposed: the evaluation set as the harness predicts it. The crystal-copy targets (9M6C, 9M6D, 9G4Q, 9HRD) are
  scored as one-chain monomers, 1 vs 1, and the targets with one reference chain and several model chains have
  different RNA sequences on the model side, so only one pairing is possible.
- Exposed: any other input whose model has several identical chains and whose reference has one (for example a homodimer
  predicted against a monomer reference), in `benchmark/scoring` and the vendored evals scorer.
- Fix (next scorer change): run the geometric tiebreak whenever a side has more than one candidate tied within the
  tolerance, not only when both sides have more than one chain.
