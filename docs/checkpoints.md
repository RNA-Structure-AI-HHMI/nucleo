# Checkpoints

The released checkpoints, how each one carries its settings, how to load it, and the rules the runners apply when
they load it. The model cards hold each checkpoint's training, inputs and results. Paths are relative to the
repository root. `scripts/fetch_weights.sh` places the weights under `release_data/checkpoints/` ([install.md](install.md),
section 3); the configs and model cards beside them are in git.

## 1. Which one to use

| You want to | Use | Spec or command |
|---|---|---|
| predict a structure with one checkpoint | Nucleo post-CASP | `fleet_specs/nucleo_post_casp.yaml` (MSA and MMseqs2 templates), `nucleo_post_casp_tplfree.yaml` (MSA, no templates) |
| ship five structures from five checkpoints | the Nucleo CASP fleet | `fleet_specs/nucleo_casp_fleet.yaml` (JohnTBM templates) |
| predict a target that has no template | Nucleo post-CASP without templates | `nucleo_post_casp_tplfree.yaml`; `smoke.yaml` (PDB-1 alone) for a quick check |
| make the prediction follow contacts you supply | the contact specialist, or Nucleo post-CASP with `conditioning.contact_pairs` | `contact_specialist_msaon.yaml`, `contact_specialist_msaoff.yaml`; `nucleo_post_casp_contact.yaml` |
| predict from contacts alone, MSA off | the atom template and contacts specialist | `atom_template_contacts_specialist_de_novo_contact_msaoff.yaml` |
| feed 3D templates of a close molecule to a template-obedient checkpoint | the atom template and contacts specialist | `atom_template_contacts_specialist_template_forward.yaml` |
| pin chosen residues to the atoms of a reference structure | the atom template and contacts specialist | `runner/predict_rna.py` (section 7) |
| predict DMS / 2A3 reactivity and 2D chemical mapping profiles | Nucleo post-CASP | `nucleo_post_casp.yaml` (its runner writes `*_chemmap.npz`; section 5) |
| train a new model | the Protenix v1.0.0 weights | [training.md](training.md) |

## 2. The release files

| Model | Weights file | Model card | Architecture |
|---|---|---|---|
| Nucleo post-CASP | `nucleo_post_casp.pt` | `nucleo_post_casp.MODEL_CARD.md` | conditioning |
| Nucleo CASP fleet | `casp_fleet/PDB-1.pt`, `PDB-2.pt`, `Distilled-1.pt`, `Distilled-2.pt`, `Distilled-3.pt` | `casp_fleet/MODEL_CARD.md` | Protenix v1 |
| contact specialist | `specialists/contact.pt` | `specialists/contact.MODEL_CARD.md` | Protenix v1 |
| atom template and contacts specialist | `specialists/atom_template_contacts.pt` | `specialists/atom_template_contacts.MODEL_CARD.md` | Protenix v1 |
| Protenix v1.0.0 base (upstream) | `protenix_base_20250630_v1.0.0.pt` | none | Protenix v1, upstream template embedder |

- **Conditioning architecture:** the Protenix v1.0.0 trunk (10 recycles, 200 diffusion steps) with the RNA template
  module and a contact map module (its own four Pairformer blocks; contacts and secondary structure reach the model
  only through it), `model.template_embedder.empty_returns_zero true`, chemical mapping 1D channels 0 and 1 and 2D
  channels 2, 3 and 6. The default training recipe builds this architecture.
- **Protenix v1 architecture:** the same trunk and RNA template module with no contact map module; contacts enter the
  template module as one more input, and `empty_returns_zero false` (an empty template sample returns the pair
  representation, which the caller adds to itself; these checkpoints trained that way and must keep it).
- Each release file holds one set of weights (the EMA weights, or for Nucleo post-CASP the raw confidence head on its
  EMA trunk), its config (`nucleo_config`) and a `nucleo_meta` record. It holds no optimizer state.
- `SHA256SUMS` lists the digest of every weights file, of the prebuilt layer-norm kernel and of the Protenix base;
  `scripts/fetch_weights.sh` checks them.
- The Protenix base comes from upstream Protenix ([install.md](install.md), section 3). It is the start of every
  training run and carries no config (section 4).

## 3. Load a checkpoint

### With `fleet_predict.py`

A fleet spec names each member's `ckpt_dir` and `model_name`; the weights are `<ckpt_dir>/<model_name>.pt`.
`fleet_predict.py` builds one `predict_rna.py` command per member. Commands and flags:
[inference.md](inference.md), section 5b; the spec schema: `fleet_specs/README.md`.

```bash
export INPUT_MSA_DIR=<dir with A.a3m, B.a3m, ...>
export INPUT_TEMPLATES_DIR=<dir with A.templates.csv, ...>
export OUTPUT_DIR=<output dir>
python fleet_predict.py --fleet_spec fleet_specs/nucleo_post_casp.yaml --input_json my_target.json \
  --seeds 101,102,103,104,105,106,107,108,109,110,111,112,113,114,115 --n_sample 5 \
  --max_per_ckpt 5 --top_n 5 --rank_by plddt --postprocess openmm
```

### With `predict_rna.py`

`--load_checkpoint_dir <dir> --model_name <stem>` loads `<dir>/<stem>.pt` and applies its config.

| Checkpoint | `--load_checkpoint_dir` | `--model_name` |
|---|---|---|
| Nucleo post-CASP | `release_data/checkpoints` | `nucleo_post_casp` |
| a CASP fleet member | `release_data/checkpoints/casp_fleet` | `PDB-1`, `PDB-2`, `Distilled-1`, `Distilled-2` or `Distilled-3` |
| contact specialist | `release_data/checkpoints/specialists` | `contact` |
| atom template and contacts specialist | `release_data/checkpoints/specialists` | `atom_template_contacts` |
| Protenix base | `release_data/checkpoints` | `protenix_base_20250630_v1.0.0`, with `--ckpt_config configs/ckpt_profiles/protenix_v1.yaml` |

```bash
python runner/predict_rna.py --input_json_path my_target.json --dump_dir output/my_target \
  --load_checkpoint_dir release_data/checkpoints --model_name nucleo_post_casp \
  --seeds 101,102,103 --sample_diffusion.N_sample 5 --use_wandb False \
  --ranking.top_n 5 --ranking.rank_by plddt
```

Give on the command line only the choices of this run (seeds, samples, MSA and templates on or off); the config sets
the architecture and the features.

### With `inference_rna.py` and `train_rna.py`

Both take `--load_checkpoint_path <file>` (and `--load_ema_checkpoint_path` for an EMA file) and need an architecture
name in `--model_name` (`protenix_base_default_v1.0.0`; a file stem raises `KeyError`). They apply the config of the
file they load (section 4). Evaluation: [evaluation.md](evaluation.md); fine-tuning: [training.md](training.md).

### Check the log

1. `Checkpoint config: embedded: <n> of <m> flags applied, the rest set on the command line` (or `sidecar <path>`).
   `WARNING: checkpoint ... carries no config` means the run used the repo defaults: stop and fix the path, or pass a
   profile (section 4).
2. `Architecture: N_cycle=10, N_step=200 (model_configs override NOT applied)` (`predict_rna.py`). `NOT applied` is
   expected for a release file: its name is not a registered architecture, and its config sets the architecture.
3. `Checkpoint load: missing=0, unexpected=0`. A release file must load exactly (section 4).

## 4. Checkpoint configs and the rules of loading

### The config

A checkpoint config is a small document of the settings a checkpoint must run with (schema in
`scripts/ckpt_config_flags.py`):

```yaml
version: 2
source: <where the values came from>
flags: {<dotted.config.key>: value, ...}   # applied like command-line flags
```

`flags` holds the forward-pass and featurisation settings: every `model.*` key, the template, chemical mapping, MSA
and sampler switches, and the inference settings below. It leaves out training-only knobs, GPU kernel switches, memory
chunking, paths and per-run choices such as seeds and `N_sample`.

The runners look for it in this order:

1. the config embedded in the file (`checkpoint["nucleo_config"]`); every release file carries one;
2. else the sidecar `<file stem>.nucleo_config.yaml` beside the `.pt` path the runner was given. Each release file has
   a sidecar with the same flags, for reading without loading the weights;
3. then `--ckpt_config <yaml>`, laid over it.

A file with neither (the Protenix base, a training run's own checkpoints) runs on the repo defaults, with a WARNING.
Pass a family profile for it: `configs/ckpt_profiles/protenix_v1.yaml` (Protenix v1 architecture: the base, the
CASP fleet and the specialists) or `configs/ckpt_profiles/conditioning_arch.yaml` (the conditioning architecture: the
default training recipe). Pass no profile to a release file: it lays over the file's own config, and one that
conflicts with it on an architecture key is refused.

### Inference settings that differ by checkpoint

| Setting | Nucleo post-CASP | CASP fleet, specialists, `protenix_v1.yaml` | Default |
|---|---|---|---|
| `data.split_identical_entities` | true: each copy of an identical protein, RNA or DNA chain is its own entity | false: one entity of N copies | true |
| `data.merge_single_protein_paired_msa` | true: with one distinct protein sequence, its paired MSA is appended to its unpaired MSA | false: that paired MSA is dropped | true |
| `data.global_allowed_mol_types` | all molecules | `[rna]` for PDB-2 and Distilled-1 | all molecules |

Training groups identical chains into one entity and never merges the paired MSA. `predict_rna.py` does not read
`data.global_allowed_mol_types`; for a JSON input the RNA-only step is `fleet_predict.py`'s `rnaonly: true`, so run
PDB-2 or Distilled-1 directly with `predict_rna.py` only on an RNA-only input.

### Precedence

`runner/ckpt_config.py` applies the checkpoint's config, then `--ckpt_config`, then the explicit command line:

- **A command-line value wins** over the config, except on an architecture key: `model.N_cycle`,
  `model.contact_map_module.enable`, `model.template_embedder.empty_returns_zero`. A value there that differs from
  the config is refused unless `--override_ckpt_config true`.
- **A config key this code does not have is refused, in every runner.** A config written by another version of the
  code stops the run with one message that names the keys and the checkpoint; nothing is applied. `train_rna.py`
  checks the whole config of its init checkpoint this way before it takes the architecture keys. One key is skipped
  instead: `use_msa` belongs to the prediction runner, and `inference_rna.py` and `train_rna.py` read
  `data.msa.enable`.
- **`model_name` is never applied from a config.** It names the `.pt` file on the prediction path and selects a block
  of `configs/configs_model_type.py` when it is a registered architecture name. A registered name (for example
  `protenix_base_default_v1.0.0`) applies its block after the command line and overrides `model.N_cycle`,
  `sample_diffusion.N_step` and `model.template_embedder.n_blocks` from it. The release stems (`nucleo_post_casp`,
  `PDB-1` ... `Distilled-3`, `contact`, `atom_template_contacts`) are not registered names, so on `predict_rna.py`
  and `fleet_predict.py` a command-line `--sample_diffusion.N_step` takes effect, `--model.N_cycle` follows the
  architecture-key rule, and a template block count other than the file's leaves weights unloaded, which the load
  check below refuses.
- **`train_rna.py`** takes only the architecture keys of its init checkpoint's config, then a full `--ckpt_config`,
  then the command line: the training and featurisation flags stay the run's.

| Runner | Config applied |
|---|---|
| `predict_rna.py`, `scripts/predict_with_chemmap.py` | the full config of `<load_checkpoint_dir>/<model_name>.pt` |
| `fleet_predict.py` | the same, per member. It always passes `--use_msa`, `--data.template.enable_3D` and `--load_strict False` from the spec; `enable_contact` takes the spec's `use_contact` when set, else the config's value, else false |
| `inference_rna.py` | the config of `--load_checkpoint_path` (else `--load_ema_checkpoint_path`); with `--eval_checkpoint_dir`, only `--ckpt_config` |
| `train_rna.py` | the architecture keys of the init checkpoint's config, then `--ckpt_config`, then the command line |

### The load checks

- **Release files load exactly.** A file that carries `nucleo_meta` (every release file) must load with no missing,
  unexpected or shape-mismatched key on `predict_rna.py`, `fleet_predict.py` and `inference_rna.py`, whatever
  `--load_strict` says. A mismatch stops the run (`a release file must load exactly`) unless
  `--override_ckpt_config true`; it means the command line changed the architecture the config pins. Training does not
  apply this check, because a fine-tune adds fresh modules on purpose.
- **The module guard.** `predict_rna.py` and `inference_rna.py` refuse a run that does not build a contact map module
  or atom template module the checkpoint has weights for, or builds one the checkpoint has no weights for. In `train_rna.py` a built module
  with no weights is a fresh start (log: `start from fresh initialisation`).
- Neither check catches a wrong `empty_returns_zero`: the weights cannot show it, only the config.

### A copied `.pt`

A release file keeps its embedded config wherever it goes. A training run's checkpoint carries no config: when you
copy a fine-tuned file, pass its family profile, or write a sidecar beside it (the template of section 7 shows one).

### Check the configs after a code change

All three run on CPU in seconds.

1. **Drift test:** `python tests/test_ckpt_config_records.py`. For every record `fleet_specs/resolved/<spec>/<member>.yaml`
   it resolves the member with the current code, its config included, and compares the forward-pass and featurisation
   keys. The records cover `nucleo_casp_fleet`, `nucleo_post_casp` and `nucleo_post_casp_tplfree`. A member whose
   weights are missing on the machine is skipped.
2. **One member's full config:** `python scripts/resolve_ckpt_config.py check <spec> <record> [<member>]` exits 1
   and lists every forward-pass setting that now resolves differently:
   ```bash
   python scripts/resolve_ckpt_config.py check fleet_specs/nucleo_casp_fleet.yaml \
     fleet_specs/resolved/nucleo_casp_fleet/Distilled-2.yaml Distilled-2
   ```
3. **The runtime rules** (precedence, refusals, the guards): `python -m pytest tests/test_ckpt_config_runtime.py`.

### Add a checkpoint to a fleet spec

Write a new spec rather than editing a shipped one: the records and the evals cards pin the shipped specs by sha256.

1. Freeze its record while the code runs it the way you validated it:
   ```bash
   mkdir -p fleet_specs/resolved/<spec name>
   python scripts/resolve_ckpt_config.py write <spec> fleet_specs/resolved/<spec name>/<member>.yaml <member>
   ```
   Pass `<member>`: the drift test reads the spec and member from the record's header.
2. Write its sidecar: `python scripts/ckpt_config_flags.py sidecars fleet_specs/resolved --write` (without `--write`
   it prints; it never overwrites an existing sidecar).
3. Run the drift test.

## 5. Nucleo post-CASP

The single checkpoint of the release: the default training recipe, then a confidence stage on the frozen trunk
(model card: `release_data/checkpoints/nucleo_post_casp.MODEL_CARD.md`).

- **Run it** through `fleet_specs/nucleo_post_casp.yaml` (MSA and MMseqs2 templates through `template_gate: eval`)
  or `nucleo_post_casp_tplfree.yaml`, with the protocol the model card reports: 15 seeds (101-115) x 5 samples, the
  five structures with the highest pLDDT, OpenMM relax (`--max_per_ckpt 5 --top_n 5 --rank_by plddt --postprocess
  openmm`). A one-member spec ships one structure unless `--max_per_ckpt` is at least `--top_n`. The specs repeat the
  architecture flags in `extra_args`, pass `--load_strict true`, and run `scripts/predict_with_chemmap.py`, which also
  writes the chemical mapping head's 1D and 2D profiles (`*_chemmap.npz`).
- **Inputs:** an rMSA alignment per RNA chain; MMseqs2 template CSVs with `local_identity_k` / `n_aligned_k` columns
  (a JohnTBM CSV gets no template under the gate; the card does not cover JohnTBM templates); optionally
  `conditioning.contact_pairs` or `conditioning.secondary_structure` ([conditioning.md](conditioning.md)). No atom
  templates: the file carries atom-level template weights, but it trained with atom templates off. MMseqs2 CSVs for a
  new sequence: `scripts/templates/mmseqs_one.py` ([inference.md](inference.md), section 4).
- **The evaluation path.** The evals run it through `runner/inference_rna.py`, which runs fp32 with triangle attention
  `triattention`; the specs run bf16 autocast with `cuequivariance`. The spec reproduces the protocol, not the
  coordinates of the evaluation structures ([known_issues.md](known_issues.md), section 3).
- **Confidence.** Rank the structures of one target by pLDDT. Judge the global fold of a prediction, and compare
  predictions across targets, by `ptm_rna` (RNA pTM), not by `ptm` (the card's confidence table).

## 6. The Nucleo CASP fleet

Five checkpoints that each predict a target; the fleet ships each member's top structure by pLDDT
(model card: `release_data/checkpoints/casp_fleet/MODEL_CARD.md`).

| Member | `use_msa` | `use_template` | `rnaonly` | 1D chemical mapping head |
|---|---|---|---|---|
| PDB-1 | yes | no | no | untrained |
| PDB-2 | yes | yes (JohnTBM) | yes | untrained |
| Distilled-1 | yes | yes (JohnTBM) | yes | trained |
| Distilled-2 | yes | yes (JohnTBM) | no | trained |
| Distilled-3 | yes | yes (JohnTBM) | no | trained |

- **Inputs:** an rMSA alignment for every member, a per-chain JohnTBM template CSV for the four template members, and
  RNA chains only for PDB-2 and Distilled-1 (`fleet_predict.py` drops other molecules from their copy of the input).
  Contacts, atom templates and chemical mapping input are off; the configs pin these switches.
- **Ranking:** pool by pLDDT with `--max_per_ckpt 1`. The members' confidence scales differ, so pTM, ipTM and
  `ranking_score` pick one member when pooled.
- **Template obedience** differs between members: PDB-2 follows a given template closely; Distilled-2 and Distilled-1
  often ignore a template's tertiary geometry, and confidence does not show which. When a template should decide the
  fold, use PDB-2 and check that the motif the template carries forms.
- **Do not edit `fleet_specs/nucleo_casp_fleet.yaml`:** the evals card pins its sha256.

## 7. The specialists

### Contact specialist

Predicts structures that satisfy residue contacts given in `conditioning.contact_pairs` (training contacts: residue
pairs with C1' atoms closer than 12 A). Format and options: [conditioning.md](conditioning.md), section 4. Specs:
`contact_specialist_msaon.yaml` and `contact_specialist_msaoff.yaml` (contacts on, templates off). Directly:

```bash
python runner/predict_rna.py --input_json_path my_target.json --dump_dir output/my_target \
  --load_checkpoint_dir release_data/checkpoints/specialists --model_name contact \
  --seeds 101,102,103 --sample_diffusion.N_sample 5 --use_wandb False \
  --ranking.top_n 5 --ranking.rank_by plddt
```

- Its config turns contacts on and 3D templates off; add `--data.template.enable_3D True` when the JSON has template
  CSVs. MSA is on (`--use_msa False` for the MSA-off arm).
- Before you rely on it for a target, run contacts on and off on the same seeds and check that the contacts move the
  structure (`scripts/conditioning/contact_satisfaction.py` counts the satisfied pairs).

### Atom template and contacts specialist

Conditions chosen residues of the prediction on the all-atom coordinates of a reference structure
(`conditioning.atom_template_cif` and its mappings, up to 3 references; [conditioning.md](conditioning.md), section 5);
the model predicts the rest. Donor CIFs and mappings: `scripts/conditioning/build_atom_template_donor.py` or
`scripts/conditioning/build_conditioned_inputs.py --atom-template`.

```bash
python runner/predict_rna.py --input_json_path my_target.json --dump_dir output/my_target \
  --load_checkpoint_dir release_data/checkpoints/specialists --model_name atom_template_contacts \
  --use_msa True --data.template.enable_3D False --data.template.enable_contact False \
  --data.template.atom_template_inject_mode both \
  --seeds 101,102,103 --sample_diffusion.N_sample 5 --use_wandb False \
  --ranking.top_n 5 --ranking.rank_by plddt
```

- **Its config records the de novo contact arm:** MSA off, contacts on, 3D templates off, inject mode `input`. The
  command above sets the atom-template run on top of it. None of these flags is an architecture key.
- **The atom template input** switches on whenever the JSON carries `conditioning.atom_template_cif`. For a
  control, omit the field.
- **Inject mode.** Pass `--data.template.atom_template_inject_mode both`, the mode the checkpoint trained with.
- `fleet_predict.py` never sets the inject mode: run atom templates through `predict_rna.py`, or put the flag in the
  member's `extra_args`.
- Turn `enable_3D` / `enable_contact` on only when the JSON has template CSVs / contact pairs.
- **De novo contact arm:** `fleet_specs/atom_template_contacts_specialist_de_novo_contact_msaoff.yaml`, with
  RibonanzaNet-SS pseudoknot pairs from `scripts/conditioning/rnet_pk.py` as `contact_pairs`.
- **Template-forward arm:** `fleet_specs/atom_template_contacts_specialist_template_forward.yaml` (3D templates of a
  close molecule, MSA on, no contacts).
- **Inference-time training** starts from this file: `scripts/conditioning/build_itt_motif.py` builds the inputs and
  `tutorial/launchers/itt_train.sh` carries the recipe ([training.md](training.md), section 10). To predict from the
  fitted checkpoint, copy `release_data/checkpoints/specialists/atom_template_contacts.nucleo_config.yaml` beside it
  as `<stem>.nucleo_config.yaml` and pass the inject mode you mean.

## 8. Protenix base

`protenix_base_20250630_v1.0.0.pt`, ByteDance's Protenix v1.0.0 release (training cutoff 30 June 2025): the starting
point of every released checkpoint and of the default training recipe. It has no config: predict with
`--model_name protenix_base_20250630_v1.0.0 --ckpt_config configs/ckpt_profiles/protenix_v1.yaml` (the defaults
build a contact map module it has no weights for, which the module guard refuses). The log then shows
`WARNING: checkpoint weights not used by this model` naming `template_embedder`: its own template embedder, which the
RNA template module replaces. This path is not stock Protenix: for a Protenix baseline, run upstream Protenix
([baselines.md](baselines.md)).

## Rules and pitfalls

- **Load a release file by its stem and directory** (section 3). Another name for the same weights, or a registered
  architecture name on `predict_rna.py`, runs other settings.
- **Pass a family profile for any checkpoint without a config, and none to a release file.** A training run's own
  checkpoints carry no config and run on whatever the defaults are.
- **Do not override an architecture refusal to make a run go.** The refusal means the command line contradicts how
  the checkpoint was trained: fix the flag.
- **Give each checkpoint the inputs it trained with.** A model does not degrade gracefully when an input it saw on
  every training sample (MSA, templates, RNA-only chains) is missing at prediction time.
- **Keep unused template channels off on a Protenix v1 checkpoint.** With `enable_3D False` and `enable_contact`,
  `enable_1D` or `enable_2D` on but empty, the template embedder adds the pair representation to itself; the configs
  pin these, so override them only when you supply that input.
- **Use a specialist for contacts or atom templates on the Protenix v1 architecture.** The fleet members run with
  contacts off, and a checkpoint that saw contacts on few training samples may ignore them.
- **If a contact run ignores the contacts, try MSA off.** A strong MSA can override contact input.
- **Do not pool pLDDT across checkpoints whose confidence heads were trained separately.** Pick within each
  checkpoint (`--max_per_ckpt`), or keep a fixed number from each.
- **Never pass `--inference_dropout True`.** It applies training-rate dropout at inference, which no released
  checkpoint was evaluated with; the runners refuse it unless `NUCLEO_ALLOW_INFERENCE_DROPOUT=1`.
