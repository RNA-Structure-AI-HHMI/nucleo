# Fleet specs

A fleet spec is a YAML file that lists the checkpoints `fleet_predict.py` (at the repo root) runs for every target.
Each checkpoint's weights, model card and config sit under `release_data/checkpoints/` (`scripts/fetch_weights.sh`
places the weights).

## Specs

| Spec | Checkpoint | Members | Runs |
|---|---|---|---|
| `nucleo_post_casp.yaml` | Nucleo post-CASP | `nucleo_post_casp` | MSA and MMseqs2 templates through the identity gate; contacts accepted |
| `nucleo_post_casp_tplfree.yaml` | Nucleo post-CASP | `nucleo_post_casp` | MSA, no templates; contacts accepted |
| `nucleo_post_casp_contact.yaml` | Nucleo post-CASP | `latest_contact` | as `nucleo_post_casp.yaml`, with contacts from the input |
| `nucleo_post_casp_curtpl.yaml` | Nucleo post-CASP | `nucleo_post_casp_curtpl` | MSA and curated template CSVs, `template_gate: none` |
| `nucleo_casp_fleet.yaml` | Nucleo CASP fleet | `PDB-1`, `PDB-2`, `Distilled-1`, `Distilled-2`, `Distilled-3` | MSA; JohnTBM templates for the four template members |
| `smoke.yaml` | Nucleo CASP fleet | `PDB-1` | MSA, no templates: a quick end-to-end check |
| `contact_specialist_msaon.yaml`, `contact_specialist_msaoff.yaml` | contact specialist | `contactspecialist` | contacts, no templates, MSA on / off |
| `atom_template_contacts_specialist_template_forward.yaml` | atom template and contacts specialist | `ITT_3dtoken` | 3D templates of a close molecule, MSA on, no contacts (the template-forward arm) |
| `atom_template_contacts_specialist_de_novo_contact_msaoff.yaml` | atom template and contacts specialist | `itt_contact` | contacts, MSA off, no templates (the de novo contact arm) |

The model cards give each checkpoint's training, inputs and results: `release_data/checkpoints/nucleo_post_casp.MODEL_CARD.md`,
`release_data/checkpoints/casp_fleet/MODEL_CARD.md`, `release_data/checkpoints/specialists/contact.MODEL_CARD.md`
and `release_data/checkpoints/specialists/atom_template_contacts.MODEL_CARD.md`.

## Running a spec

Run from the repo root: every `ckpt_dir` is relative to it. `fleet_predict.py` reads its input and output folders
from the environment: `INPUT_MSA_DIR` (per-RNA-chain alignments) for members with `use_msa`, `INPUT_TEMPLATES_DIR`
(per-RNA-chain template CSVs) for members with `use_template`, and `OUTPUT_DIR` always. It exits with status 2 when one
it needs is missing.

Nucleo post-CASP, the evaluated protocol (15 seeds x 5 samples; the five structures with the highest pLDDT, relaxed):

```bash
export INPUT_MSA_DIR=<dir> INPUT_TEMPLATES_DIR=<dir> OUTPUT_DIR=<out>
python fleet_predict.py --fleet_spec fleet_specs/nucleo_post_casp.yaml --input_json <path> \
  --seeds 101,102,103,104,105,106,107,108,109,110,111,112,113,114,115 --n_sample 5 \
  --max_per_ckpt 5 --top_n 5 --rank_by plddt --postprocess openmm
```

A one-member spec needs `--max_per_ckpt 5`: at the default of 1 it keeps one structure.

The Nucleo CASP fleet, the evaluated protocol (3 seeds x 5 samples per member, 75 structures per target; the top
structure of each member by pLDDT, five in all, relaxed):

```bash
export INPUT_MSA_DIR=<dir> INPUT_TEMPLATES_DIR=<dir> OUTPUT_DIR=<out>
python fleet_predict.py --fleet_spec fleet_specs/nucleo_casp_fleet.yaml --input_json <path> \
  --seeds 101,102,103 --n_sample 5 --top_n 5 --max_per_ckpt 1 --rank_by plddt --postprocess openmm
```

- `--postprocess openmm` relaxes each structure by OpenMM energy minimisation (family v1, 100 iterations), the
  recipe the evaluation scored.
- Every fleet member ranks by pLDDT under the global `--rank_by`; the spec sets no per-member `rank_by`.
- When every RNA chain's template CSV is blank, `fleet_predict.py` logs a warning and runs the template members with
  `use_template: false`.
- Each member writes under `$OUTPUT_DIR/<member id>/`; the pooled manifest names the member in its `ckpt_id` column.

## Schema

```yaml
name: <string>                 # short identifier; used in logs only
description: <string>          # free text; used in logs only

checkpoints:
  - id: <string>               # unique within the spec; names the member's output folder and its ckpt_id rows
    ckpt_dir: <path>           # directory passed to predict_rna.py --load_checkpoint_dir, relative to the repo root
    model_name: <string>       # stem of the .pt file (no extension)
    use_msa: <bool>            # true: attach unpairedMsaPath to each RNA chain
    use_template: <bool>       # true: attach conditioning.template_csv_files for the RNA chains
    rnaonly: <bool>            # true: drop proteinChain, dnaSequence and ligand entries from sequences[]
```

- `use_msa` and `use_template` must match what the checkpoint trained with. A `use_template: true` member run without
  a CSV for every RNA chain stops with an error.
- `rnaonly` matches the checkpoint's training data (RNA chains only). With `false` the input JSON's `sequences[]`
  reach the checkpoint unchanged.

Optional keys:

| Key | Default | Meaning |
|---|---|---|
| `use_contact` | the checkpoint's own config | read `conditioning.contact_pairs` (contact-trained checkpoints only) |
| `rank_by` | unset | per-member ranker: `plddt`, `gpde`, `ptm`, `ranking_score` or `random` |
| `template_gate` | `none` | `eval` writes `conditioning.template_gate: eval` into the member's input: the identity gate for MMseqs2-format template CSVs (`tutorial/02_conditioning.md`). JohnTBM CSVs carry no identity columns and would lose every template |
| `extra_args` | none | `predict_rna.py` flags appended after the common ones, so a spec can override a default; `$VAR` is expanded |
| `runner` | `runner/predict_rna.py` | the script run for this member, with the same arguments; `scripts/predict_with_chemmap.py` also saves the chemical mapping head's 1D / 2D profiles (`*_chemmap.npz`) |

## Checkpoint configs and resolved records

Each release file carries its config (`nucleo_config`, embedded), and a sidecar `<stem>.nucleo_config.yaml` beside it
holds the same flags. `predict_rna.py` applies that config, so a change of the repo defaults does not change how a
shipped checkpoint runs. `model_name` names the release file; its config sets the architecture.

`resolved/<spec>/<member>.yaml` holds each member's full resolved config, written by `scripts/resolve_ckpt_config.py`
with placeholder paths (`<repo>`, `<data_root>`). `tests/test_ckpt_config_records.py` checks that the current code still
resolves every member to its recorded forward-pass and featurisation settings.

## Chemical mapping heads

For `runner: scripts/predict_with_chemmap.py`. Every head bias starts at zero, so a head whose biases are all exactly
zero never trained.

| Checkpoint | 1D head (`profile_1D`: DMS, 2A3) | 2D head (`profile_2D`) |
|---|---|---|
| Nucleo post-CASP | trained | trained |
| Distilled-1, Distilled-2, Distilled-3 | trained | untrained |
| PDB-1, PDB-2, contact specialist, atom template and contacts specialist | untrained | untrained |

Profiles from an untrained head carry no information. `predict_with_chemmap.py` does not catch them: it checks that the
head matches the checkpoint, and these checkpoints saved the untrained head.
