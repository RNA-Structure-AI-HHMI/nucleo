# structure_internal: accuracy on eval_internal (33 targets)

The internal targets of the evaluation set: RNA-containing structures solved by cryo-EM, selected to be challenging
for structure prediction. Five of the 33 references ship, built from their released PDB entries
(`benchmark/data/gt/internal/`: mol9 = 10ZT, mol14 = 10ZU, mol13 = 11EH, mol11bamhidimer = 11AG, tc19z = 37SO). The
references of the other 28 are not released; `targets.tsv` gives each one's sha256, and a private folder named by
`NUCLEO_INTERNAL_EVAL_DIR` supplies them where they are available (`../lib/targets.py`).

## Method

- **Targets:** `targets.tsv` (target, deposit, reference, reference_sha256), pinned by the protocol's
  `targets_sha256`. A changed reference stops the run; a target without a reference is predicted when its inputs
  exist and left out of every table (`integrity.json` `not_scored`).
- **Inputs:** the loader cell `eval_internal` (`configs/configs_data.py`) under `$NUCLEO_DATA_ROOT`. Single-atom
  ions and crystallisation additives are dropped from inputs and references; biological ligands stay.
- **Checkpoint route** (`../scoring/pipeline.py`): `runner/inference_rna.py`, one job per seed, seeds 101-115 x 5
  samples = 75 structures per target. The card gives its conditioning, its input type and its template source
  (default the loader's MMseqs2 templates; `john_tbm` where the protocol has loader-format JohnTBM templates).
- **Fleet route** (`../scoring/fleet.py`): `fleet_predict.py`, one job per target, 5 members x seeds 101-103 x 5
  samples = 75 structures per target, on the target's input folder with its JohnTBM template CSVs.
- **Relax:** every structure, OpenMM (`runner/postprocess.py`, Amber14, 100 iterations, no Phenix). An OpenMM failure
  keeps the raw structure, scored as relaxed (`n_relax_fallback`): an outcome.
- **Ship rule** on the raw pLDDT, ties by (seed, sample): a checkpoint ships its top five; a fleet each member's top
  structure, then the five with the highest pLDDT.
- **Metrics** (`benchmark/scoring` through `evals.scoring`), every one after relax: `best5_tm`, `best5_lddt`,
  `best5_gdtts`, `best5_rmsd` (lower is better) over the shipped five, and `top1_tm`; `best5_tm_raw` before relax.
- **Required scores:** raw TM and the four relaxed metrics of every scored structure; a failure is refused (the
  failure policy, `../README.md`).

## Failure modes

| failure | what happens |
|---|---|
| a reference missing or changed | the run stops before any GPU work (`../lib/targets.py`) |
| a structure count short of `expected.json` (a target with no structure included) | `integrity.json` not ok; `run --stage rerun` |
| a structure file rewritten after collect | `integrity.json` not ok; collect and score again |
| a failed score or relax | `aggregate` refuses; `run --stage rerun` once, then the run is void |
| JSON pLDDT different from the mean B-factor | `integrity.json` not ok (a file / JSON mis-pairing) |
| a task on another GPU than its queue's | `integrity.json` not ok |

## Published numbers

`python -m evals compare structure_internal --card C` sets a run beside the published per-target rows of the same system
(`../paper_results/per_target.tsv`) on the targets both hold. The shipped references of mol9, mol13 and mol14 were
rebuilt from the released PDB entries and scores against them differ slightly; for those three, compare reads the
published structures rescored against the shipped references (`../compare_baseline/`). The paper reports the 60
targets as one set (`../README.md`).
