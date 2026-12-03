# 06: The Nucleo CASP fleet and the specialists (advanced)

`fleet_predict.py` runs every checkpoint of a fleet spec on one target and pools a top N. This chapter runs it on one
checkpoint first, then the Nucleo CASP fleet (five checkpoints), then the two specialists. Run everything on a GPU
host from the repository root (on a cluster, inside a GPU job; [docs/lsf.md](../docs/lsf.md)).

## Try it first on one checkpoint

PDB-1 of the CASP fleet alone, on 9OBM with its MSA (a few minutes on one GPU):

```bash
mkdir -p tutorial/outputs/fleet_smoke_inputs/9OBM_msa
cp tutorial/examples/01_monomer_9OBM/msa_A.a3m tutorial/outputs/fleet_smoke_inputs/9OBM_msa/A.a3m
export INPUT_MSA_DIR=$PWD/tutorial/outputs/fleet_smoke_inputs/9OBM_msa
export OUTPUT_DIR=$PWD/tutorial/outputs/fleet_smoke_9OBM
python fleet_predict.py \
  --input_json $PWD/tutorial/examples/01_monomer_9OBM/input_msa_off_tpl_off.json \
  --fleet_spec $PWD/fleet_specs/smoke.yaml \
  --n_sample 5 --top_n 3 --max_per_ckpt 5
```

- The input is a bare JSON: sequences only. The harness attaches MSAs and templates per checkpoint.
- The harness wants chain-letter file names (`A.a3m`), so the command copies `msa_A.a3m` to `A.a3m` first.
- `smoke.yaml` takes no templates, so `INPUT_TEMPLATES_DIR` is not needed.
- `--max_per_ckpt 5`: with one checkpoint the per-checkpoint cap must be at least `--top_n`, or only that many slots
  fill (the harness warns).

## Nucleo post-CASP through its spec

The protocol of the post-CASP model card (15 seeds x 5 samples, the five structures with the highest pLDDT, relaxed),
with MSA and MMseqs2 templates through the identity gate:

```bash
export INPUT_MSA_DIR=<dir with A.a3m, B.a3m, ...>
export INPUT_TEMPLATES_DIR=<dir with A.templates.csv, ...>     # MMseqs2 CSVs (scripts/templates/mmseqs_one.py)
export OUTPUT_DIR=<output dir>
python fleet_predict.py \
  --fleet_spec fleet_specs/nucleo_post_casp.yaml \
  --input_json my_target.json \
  --seeds 101,102,103,104,105,106,107,108,109,110,111,112,113,114,115 --n_sample 5 \
  --top_n 5 --max_per_ckpt 5 --rank_by plddt \
  --postprocess openmm
```

Without template CSVs, use `fleet_specs/nucleo_post_casp_tplfree.yaml` and leave out `INPUT_TEMPLATES_DIR`.

## The Nucleo CASP fleet

Five checkpoints (PDB-1, PDB-2, Distilled-1, Distilled-2, Distilled-3), one structure kept from each, at the
protocol of its model card: 5 checkpoints x 3 seeds x 5 samples = 75 structures.

```bash
export INPUT_MSA_DIR=<dir with A.a3m, B.a3m, ...>
export INPUT_TEMPLATES_DIR=<dir with A.templates.csv, ...>     # JohnTBM CSVs, for the four template members
export OUTPUT_DIR=<output dir>
python fleet_predict.py \
  --fleet_spec fleet_specs/nucleo_casp_fleet.yaml \
  --input_json my_target.json \
  --seeds 101,102,103 --n_sample 5 \
  --top_n 5 --max_per_ckpt 1 --rank_by plddt \
  --postprocess openmm
```

The best 5 land in `$OUTPUT_DIR/<target>/fleet_top_5_by_plddt/`. The tutorial's JohnTBM CSVs work as template input:
copy `template_<chain>.templates.csv` to `<chain>.templates.csv` in `INPUT_TEMPLATES_DIR`, as for the MSA above.
Model card: `release_data/checkpoints/casp_fleet/MODEL_CARD.md`.

### The fleet spec

A YAML listing the checkpoints. Schema: [`../fleet_specs/README.md`](../fleet_specs/README.md).

| Spec | Use it for |
|---|---|
| `nucleo_casp_fleet.yaml` | the Nucleo CASP fleet (5 members, 4 take templates) |
| `smoke.yaml` | PDB-1 alone, a smoke test |
| `nucleo_post_casp.yaml`, `nucleo_post_casp_tplfree.yaml` | Nucleo post-CASP alone (one member) |
| `contact_specialist_msa{on,off}.yaml` | the contact specialist |
| `atom_template_contacts_specialist_de_novo_contact_msaoff.yaml`, `atom_template_contacts_specialist_template_forward.yaml` | the atom template and contacts specialist's two arms |

Each member's `model_name` names its release file under `ckpt_dir`, whose config sets its architecture. Per-member
keys that matter:
- `use_msa`, `use_template`, `rnaonly`: must match how the checkpoint was trained.
- `template_gate: eval`: feed only templates that pass the identity gate. MMseqs2-format CSVs only (chapter 02).

### Flags

| Flag | Default | What it does |
|---|---|---|
| `--input_json` | required | bare JSON: sequences (and ligands) only |
| `--fleet_spec` | required | the YAML above |
| `--seeds` | `101,202,303` | comma-separated |
| `--n_sample` | 5 | samples per seed per checkpoint |
| `--top_n` | 5 | predictions kept |
| `--rank_by` | `plddt` | pool ranker: `plddt`, `gpde`, `ptm`, `ranking_score`, `random` |
| `--max_per_ckpt` | 1 | at most this many kept predictions per checkpoint |
| `--postprocess` | `none` | `openmm` relaxes every member's predictions before pooling; the `fleet_top_N` links still point at the raw files, the relaxed copies are in each member's `seed_<S>/predictions/refined/` |
| `--timeout_per_ckpt_seconds` | 21600 | stop a checkpoint's run after this; 0 disables |
| `--no_pool` | off | run the checkpoints, skip the pooled top N |

Environment variables: `OUTPUT_DIR` always; `INPUT_MSA_DIR` if any member has `use_msa: true`;
`INPUT_TEMPLATES_DIR` if any member has `use_template: true`.

### Ranking: pLDDT, one per checkpoint

- **pLDDT** is the ranker the fleet was evaluated with, under `--max_per_ckpt 1`, which picks within each member. Do
  not pool Nucleo post-CASP with the fleet by pLDDT (its pLDDT runs higher). pTM and `ranking_score` are worse: their
  scale differs between checkpoints, so pooling by them keeps picking one checkpoint.
- **`--max_per_ckpt 1`** puts 5 different checkpoints into the top 5. Confidence cannot reliably rank checkpoints
  against each other, so the fleet ships one structure from each.
- `random` with `--random_seed` gives a floor for ablations.

Re-rank an existing run without predicting again (writes a new `fleet_top_5_by_<ranker>/` beside the old one):

```bash
python runner/rank_predictions.py --output_dir $OUTPUT_DIR --sample_name <target> \
  --ckpt_ids PDB-1,PDB-2,Distilled-1,Distilled-2,Distilled-3 \
  --top_n 5 --rank_by plddt --max_per_ckpt 1
```

### How MSA and template files are found

For each RNA chain, in this order:
1. `manifest.json` in the directory, mapping chain letter to file (`{"A": "chainA.a3m"}`);
2. chain-letter names: `A.a3m`, `A.templates.csv`;
3. target-name names: `<target>_A.a3m`, then `<target>.a3m`.

Nothing found for a chain that needs a file: the harness stops and lists every path it tried. Chain letters follow
the order of all `sequences` entries in the input, one per copy (protein, DNA and ligand entries included); name the
files by those letters. Protein, DNA and ligand chains never get MSAs or templates from the harness; a protein's MSA
must already be in the input JSON (`proteinChain.unpairedMsaPath`), or the run stops unless
`--allow_missing_protein_msa True`.

### Output layout

```
$OUTPUT_DIR/
  _inputs/<ckpt_id>.json                      # the exact input each checkpoint saw
  <ckpt_id>/<target>/seed_<s>/predictions/    # every structure + confidence JSON, as predict_rna.py writes them
  <target>/fleet_top_5_by_plddt/              # the kept 5: rank_0N_{cif,pdb,summary} symlinks + manifest.tsv
```

### Gotchas

- **RNA-only members strip non-RNA entries** from their copy of the input (`_inputs/<ckpt_id>.json`): PDB-2 and
  Distilled-1. The other members get everything. Pass one input JSON to the whole fleet.
- **Chain letters shift** when an RNA-only member drops a protein (9RVP: the RNA is B in the complex input, A in the
  RNA-only copy). Name your files by the original letter; the harness re-keys them.
- **A member that fails** is logged and skipped; the pool uses the members that finished. No structure at all: exit
  code 1 and `fleet_rank_and_symlink produced no output`.
- **The identical-chain form differs**: the fleet members predict a `"count": 2` entry as one entity of two copies,
  Nucleo post-CASP as two entities ([docs/inference.md](../docs/inference.md), section 2).

## The contact specialist

Follows residue contacts given in the input JSON (`conditioning.contact_pairs`; format:
[docs/input_json.md](../docs/input_json.md), section 9). Write the pairs into a copy of an example input, then:

```bash
python runner/predict_rna.py --use_wandb False \
  --input_json_path my_target_with_contacts.json --dump_dir tutorial/outputs/contact \
  --load_checkpoint_dir release_data/checkpoints/specialists --model_name contact \
  --seeds 101 --sample_diffusion.N_sample 5 \
  --ranking.top_n 5 --ranking.rank_by plddt
```

- Its config turns contacts on and 3D templates off; MSA is on (`--use_msa False` for the MSA-off arm). The specs
  `contact_specialist_msaon.yaml` / `_msaoff.yaml` run the same through `fleet_predict.py`.
- Run the same seeds without the contacts and check that the contacts move the structure
  (`scripts/conditioning/contact_satisfaction.py` counts the satisfied pairs).

## The atom template and contacts specialist

Pins chosen residues to the all-atom coordinates of a reference structure (`conditioning.atom_template_cif` and its
mappings; [docs/input_json.md](../docs/input_json.md), section 10), and predicts the rest.
`scripts/conditioning/build_atom_template_donor.py` writes the donor CIF and the mappings.

```bash
python runner/predict_rna.py --use_wandb False \
  --input_json_path my_target_with_atom_template.json --dump_dir tutorial/outputs/atom_template \
  --load_checkpoint_dir release_data/checkpoints/specialists --model_name atom_template_contacts \
  --use_msa True --data.template.enable_3D False --data.template.enable_contact False \
  --data.template.atom_template_inject_mode both \
  --seeds 101 --sample_diffusion.N_sample 5 \
  --ranking.top_n 5 --ranking.rank_by plddt
```

- Its config records the de novo contact arm (MSA off, contacts on); the command sets the atom-template run on top of
  it, and `both` is the inject mode the checkpoint trained with.
- Check the log line `Atom template slot <s> from <file>: <n> atoms matched across <m> residue mappings`, and run a
  no-atom-template arm on the same seeds.
- The two fleet specs of this checkpoint run its other arms: contacts with MSA off, and 3D templates of a close
  molecule. What an atom template can and cannot do: [docs/conditioning.md](../docs/conditioning.md), section 5.
  Model cards: `release_data/checkpoints/specialists/`. All the commands: [docs/checkpoints.md](../docs/checkpoints.md),
  section 7.
