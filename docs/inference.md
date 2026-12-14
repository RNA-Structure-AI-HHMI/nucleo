# Inference

Nucleo predicts with three entry points:

| Entry point | Runs | Use it for |
|---|---|---|
| `runner/predict_rna.py` | one checkpoint, one input JSON (one or more targets) | a single checkpoint, tests, ablations |
| `fleet_predict.py` | every checkpoint of a fleet spec on one target, then a pooled top N | the evaluated protocols: Nucleo post-CASP through its one-member spec, the Nucleo CASP fleet |
| `runner/predict_bioir.py` | one checkpoint on BioIR, NVIDIA's fused-kernel inference engine | the same predictions 6 to 10 times faster (section 5c) |

When you run one checkpoint, run Nucleo post-CASP. All three write the same per-checkpoint layout (section
6). `predict_rna.py` reseeds before each target, so a target in a multi-target JSON gets the structures a one-target
JSON gives it. The input JSON reference is [input_json.md](input_json.md); the checkpoints are in
[checkpoints.md](checkpoints.md).

## 1. Set up

Run everything from the repository root of an installed checkout ([install.md](install.md)), on a GPU host:

```bash
source tutorial/launchers/nucleo_env.sh          # nucleo, or nucleo_bw on B300 / RTX PRO 6000
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

- `nucleo_env.sh` activates the env that matches the GPU ([install.md](install.md), section 1). Never run `nucleo_bw`
  on A100 / H100 / H200.
- For large targets, `export NUCLEO_EMPTY_CACHE_BETWEEN_BLOCKS=1` frees GPU memory between Pairformer blocks. More
  memory settings: [troubleshooting.md](troubleshooting.md), section 2.
- **GPU memory.** An L4 (about 22 GB) predicts targets up to about 1,000 tokens; use an A100, H100 or H200 above
  that. Compare predictions only within one GPU type (Rules).
- **As a batch job,** put the setup and the command in a script, so that the comma-separated `--seeds` never pass
  through the scheduler's environment flags, and submit the script ([lsf.md](lsf.md)).
- `fleet_predict.py` stops a member after `--timeout_per_ckpt_seconds` (default 21600, 6 h). A 15-seed Nucleo
  post-CASP run on a large target can need more: raise it, or pass 0 for no cap.

## 2. Write the input JSON

A list of targets, each with a `name`, its `sequences` and an optional `conditioning` block:

```json
[{
  "name": "my_target",
  "sequences": [
    {"proteinChain": {"sequence": "GSHMN...", "count": 1, "unpairedMsaPath": "/abs/prot.a3m"}},
    {"rnaSequence":  {"sequence": "GGUAGC...", "count": 1, "unpairedMsaPath": "/abs/rna.a3m"}},
    {"ligand":       {"ligand": "CCD_TOY", "count": 1}}
  ],
  "conditioning": {"template_csv_files": {"B": "/abs/B.templates.csv"}, "template_max_slots": 4}
}]
```

- **Chain letters** are assigned in the order of `sequences`, one per physical copy: an entry with `"count": 2` takes
  two letters. Above, the protein is A, the RNA B, the ligand C. Templates, contacts and MSA files are keyed by these
  letters.
- **RNA:** U, not T. A homodimer is one entry with `"count": 2`; for the fleet, stage an MSA for each copy (section 3).
- **Identical chains: one entity per copy, or one entity of N copies, set per checkpoint** by
  `data.split_identical_entities` in the checkpoint's config ([checkpoints.md](checkpoints.md), section 4):
  - true (Nucleo post-CASP): a protein, RNA or DNA entry with `"count": N` is predicted as N entities of one copy each
    (`nucleo/data/inference/entity_split.py`), exactly as the same chain listed N times. The two inputs give identical
    features, MSAs included, and the same chain letters;
  - false (the CASP fleet, the specialists): `count: N` is one entity of N copies, and N listed entries stay N
    entities;
  - either way, ligand and ion entries keep `count` as one entity with N copies, and `covalent_bonds` and `constraint`
    keep their numbering by the entries you wrote. The evaluation runner reads the same key. Training groups identical
    chains into one entity.
- **Ligand:** a CCD code (`CCD_<code>`), a SMILES string, or `FILE_<path>` (PDB, SDF, MOL or MOL2 with 3D
  coordinates; [input_json.md](input_json.md), section 3).
- **Ions:** leave Mg2+ and other single-atom ions out unless you are testing them. The evaluation sets drop them from
  input and ground truth, so every evaluation number is for ion-free inputs, and ions given as input can lower
  accuracy.

For `fleet_predict.py`, give a bare JSON: sequences and ligands only. The harness adds the RNA MSAs and templates per
checkpoint (section 5b). A protein MSA path and a `conditioning` block you write yourself are kept, except
`template_csv_files` and `template_max_slots` (and `template_gate`, unless the member's is `none`), which every
template member overwrites when the input has no `template_cif`. Two more limits:

- **One target per JSON.** The harness names the run after the first target and edits only that one; any further
  targets are copied into every member's input without MSAs or templates and are not pooled.
- **RNA-only members re-letter your chains.** For `rnaonly: true` members (PDB-2, Distilled-1) the harness drops
  non-RNA entries and re-letters the RNA chains from A. Hand-written `contact_pairs`, `secondary_structure`,
  `template_cif` + `template_chain_mapping` and atom templates keep your letters, so in a protein-RNA input they point
  at the wrong chain, or a missing one, for those members. Check `$OUTPUT_DIR/_inputs/<id>.json`, or run conditioned
  RNA-only inputs.

## 3. MSAs

| Chain | How it gets an MSA | Without one |
|---|---|---|
| RNA | `rnaSequence.unpairedMsaPath` (a3m); the fleet attaches it from `INPUT_MSA_DIR` | runs query-only |
| Protein | `proteinChain.unpairedMsaPath` (a3m) or inline `unpairedMsa`, plus `pairedMsaPath` / `pairedMsa` (paired for a complex of two or more distinct protein sequences; with one distinct sequence, merged into the unpaired MSA or dropped per checkpoint: `data.merge_single_protein_paired_msa`, [input_json.md](input_json.md)); you add it in both entry points | the run stops (below) |
| DNA, ligand | none | |

- `--use_msa True` (the default) reads the MSAs; `--use_msa False` drops all MSA features, RNA and protein.
- **Protein MSA is required.** With `--use_msa True`, a protein chain with no MSA raises an error:
  - `predict_rna.py` writes the error to `<dump_dir>/ERR/<name>.txt` and skips that target;
  - `fleet_predict.py` exits 2 before any checkpoint starts, if any member keeps proteins and uses MSAs;
  - `--allow_missing_protein_msa True` (both entry points) folds the protein from its sequence alone, with a warning
    in the log. The output structure carries no sign of it, and a protein folded without its MSA can lower a
    protein-RNA complex's accuracy a lot: use the flag only on purpose.
- **One a3m per distinct sequence, with that sequence as its first record.** The loader checks only that the first
  record has the chain's length: a length mismatch fails with `MSA query/size mismatch for polyribonucleotide`, but an
  a3m of another sequence of the same length passes. A homodimer can be one entry with `"count": 2` or two entries;
  these give identical predictions for a checkpoint with `data.split_identical_entities` true (Nucleo post-CASP). For
  a fleet member, one entry is one entity of two copies and two entries are two entities (section 2). With one entry,
  `predict_rna.py` takes one `unpairedMsaPath` on the entry; `fleet_predict.py` needs an MSA for every copy (A and
  B): a copy of the same a3m, a `manifest.json` mapping both letters to one file, or `<target>.a3m` (section 5b,
  step 3).
- **The key is `unpairedMsaPath`.** For RNA, a JSON that uses `rnaSequence.msa.precomputed_msa_dir` runs without its
  MSA. For proteins, `msa.precomputed_msa_dir` (with `pairing.a3m` / `non_pairing.a3m`) still loads, with a warning.
- Every released checkpoint trained with rMSA alignments; other MSA sources may lower accuracy.

### Make the MSAs for a new target

RNA, with rMSA (one CPU job per distinct sequence; long chains take hours):

```bash
scripts/msa/rmsa_one.sh --wait my_target_A GGUAGC...        # or a FASTA file; --dry-run prints the bsub line
python scripts/msa/stage_msa.py --name my_target_A --seq GGUAGC... --out msa/A.a3m
```

- `rmsa_one.sh` submits `$NUCLEO_RMSA_JOB` to `$NUCLEO_CPU_QUEUE` (16 cores, 32 above 1,000 nt; charged to
  `$NUCLEO_LSF_PROJECT` when set) and leaves `<NAME>.afa` in your cache `$NUCLEO_RMSA_CACHE`. It submits nothing when
  the cache already holds NAME or a job `rmsa_<NAME>` is running, and refuses a cached NAME with another sequence.
  Without `--wait` it returns at once; run `stage_msa.py` when the job has ended.
- `stage_msa.py` turns T into U, drops insert and query-gap columns, names the first row `>query` and checks that it
  equals the chain sequence (exit 1 writes nothing).
- For the fleet, name the files `<letter>.a3m` in `INPUT_MSA_DIR` (section 5b); for `predict_rna.py`, put the
  absolute path in `unpairedMsaPath`.

Protein, from the public ColabFold MSA server (needs network access):

```bash
scripts/msa/protein_msa_one.sh GSHMN... prot_msa/A.a3m      # or a FASTA file
```

Put the a3m in `proteinChain.unpairedMsaPath`, in both entry points.

## 4. Templates

Per-chain template CSVs, in the `conditioning` block:

```json
"conditioning": {
  "template_csv_files": {"A": "/abs/A.templates.csv"},
  "template_max_slots": 4,
  "template_gate": "none",
  "template_slot_mask": [1, 1, 0, 0]
}
```

| Key | Default | Meaning |
|---|---|---|
| `template_csv_files` | | query chain letter -> CSV (`ID, resname, resid, x_1/y_1/z_1, ...`, up to 40 templates) |
| `template_max_slots` | 4 | total template slots, shared by all chains (4 matches training) |
| `template_gate` | `none` | `none`: the first templates in the CSV's column order (`x_1/y_1/z_1` first), whatever their identity. `eval`: the template recipe of the evaluation sets: templates with local identity >= 0.9 over >= 25 aligned residues (or 80% of a short chain); one slot per group of coordinate-identical copies (`dup_of_k` columns; a CSV without them skips this); and, for a chain over 150 nt with no covering gate-passing slot, homologs of local identity 0.7-0.9 first ([input_json.md](input_json.md), section 7) |
| `template_slot_mask` | all on | 0 switches a slot off, e.g. `[1,0,0,0]` keeps only the top template |

- **Slots are shared across chains.** They are filled in turn (A_t0, B_t0, A_t1, B_t1, ...) up to
  `template_max_slots`, so a 4-chain target gets one template per chain. `template_slot_mask` indexes these
  interleaved slots.
- **Rows are matched by the number at the end of the `ID` column** (`<anything>_<n>`, 1-based along the chain), not
  by the `resid` column. If you trim or extend the query sequence, renumber the `ID` column, or every template
  shifts.
- **`template_gate: eval` needs MMseqs2 CSVs** (with `local_identity_k` / `n_aligned_k` columns). A CSV without them
  (the JohnTBM layout) gets no template at all under the gate.
- **`--data.template.enable_3D`** (default True) decides whether the model uses the templates. The CSVs are read, and
  logged, either way. Contacts, chemical mapping profiles and atom templates are other channels:
  [conditioning.md](conditioning.md).
- **Whole-assembly template:** `conditioning.template_cif` with `template_chain_mapping` wins over
  `template_csv_files`, and `fleet_predict.py` then skips its own CSV discovery. Residues are mapped by number only,
  never by sequence, so use it only for an identical, identically numbered template ([input_json.md](input_json.md),
  section 8).

### Template sources

Use the source the checkpoint was evaluated with: MMseqs2 CSVs for the Nucleo post-CASP specs (their
`template_gate: eval` passes nothing from a JohnTBM CSV), JohnTBM CSVs for `nucleo_casp_fleet`.

- **JohnTBM templates** come from an automated sequence-similarity search over the PDB. The search code is not part of
  this repository; `nucleo-eval` holds the JohnTBM CSVs of the evaluation targets, split per chain
  ([data.md](data.md)).
- **MMseqs2 templates** for a new target come from `scripts/templates/mmseqs_one.py`. It takes the bare input JSON,
  runs on CPU and needs a release cutoff: it keeps library structures released strictly before `--cutoff`. Set the
  cutoff before the target's release when you benchmark.

```bash
python scripts/templates/mmseqs_one.py --input my_target.json --cutoff <YYYY-MM-DD> \
  --db $NUCLEO_MMSEQS_TEMPLATE_DB --out tpl_mmseqs
```

- `--db` is the template database (`NUCLEO_MMSEQS_TEMPLATE_DB` in the scripts that call it). Build it once before the
  first search; it is not released:

  ```bash
  python scripts/templates/build_template_db.py --work $NUCLEO_MMSEQS_TEMPLATE_DB
  ```

  The script downloads the wwPDB sequence file, asks RCSB for each entry's release date and RNA chains (entities typed
  polyribonucleotide or DNA/RNA hybrid), downloads the structure file of every entry with an RNA chain (about 10,900
  entries; plan for about 20 GB and half an hour: a fresh build on 2026-12-03 took 33 minutes and 16 GB) and runs
  `scripts/templates/mmseqs_templates.py build-db` on them. Rerun the same
  command to resume after an interruption. Needs `mmseqs` on `PATH` and access to files.wwpdb.org, data.rcsb.org and
  files.rcsb.org.
- The database holds the PDB on the day you build it, and `--cutoff` reproduces a past date: hits released on or
  after the cutoff are dropped. A structure released after the build is not found; build again into a new directory
  to add newer entries. The paper's evaluation used a build of 2026-09-30 (29,381 chains); a new build differs from
  it only where wwPDB has since remediated or obsoleted an entry (one chain retyped as DNA by 2026-11-30).
- It keeps hits released before the cutoff that pass the eval gate, drops coordinate-identical copies and deals at
  most `--max_templates` (4) slots over all chains, as the loader would. Output: `<letter>.templates.csv.gz` per RNA
  chain (header-only when nothing passes), `summary.tsv`, `conditioning.json` (the block for your JSON, gate `eval`)
  and `input_templates.json` (your input with that block).
- Needs `mmseqs` on `PATH` (in `nucleo`). When every chain's CSV is blank (no finite coordinate),
  `fleet_predict.py` runs without templates (section 5b, step 4), as `nucleo_post_casp_tplfree.yaml` does, so for a
  target with no hit either post-CASP spec gives the same run. Use `nucleo_post_casp_tplfree.yaml` when you have no
  CSV at all: a missing CSV stops `nucleo_post_casp.yaml`.

Curated templates (chosen structures, slots in your order): `scripts/templates/build_template_csv.py --input_json
my_target.json --chain A --out_dir tpl <structure>[:<chain>] ...`. It writes no identity columns, so use it with
`template_gate: none` only (`fleet_specs/nucleo_post_casp_curtpl.yaml`).

## 5a. Predict with one checkpoint: `predict_rna.py`

Nucleo post-CASP with MSA and gated MMseqs2 templates, the protocol `fleet_specs/nucleo_post_casp.yaml` runs and the
model card reports (15 seeds x 5 samples, top 5 by pLDDT, every structure relaxed). The gate comes from the JSON, not
from a flag: the `conditioning` block must carry `"template_gate": "eval"` and MMseqs2 CSVs (section 4,
`input_templates.json`). Without it the same command runs ungated.

```bash
python runner/predict_rna.py \
  --input_json_path my_target.json \
  --dump_dir output/my_target \
  --load_checkpoint_dir release_data/checkpoints --model_name nucleo_post_casp \
  --seeds 101,102,103,104,105,106,107,108,109,110,111,112,113,114,115 \
  --sample_diffusion.N_sample 5 \
  --use_wandb False \
  --ranking.top_n 5 --ranking.rank_by plddt \
  --postprocess.recipe openmm --postprocess.model_family v1
```

Add `--dump_chemmap true` to also save the chemical mapping head's 1D profiles (section 6).

There is no `--help`: the flags are config keys, and the table below and `configs/` are the reference.

**Which checkpoint loads.** The weights are `<load_checkpoint_dir>/<model_name>.pt`, and the settings come from the
config embedded in the file (or its sidecar `<model_name>.nucleo_config.yaml`). Explicit flags win, except on the
architecture keys, which are refused unless `--override_ckpt_config true`. A checkpoint without a config, such as the
Protenix base, takes a profile from `configs/ckpt_profiles/` through `--ckpt_config`. Directories, stems, precedence
and the load checks: [checkpoints.md](checkpoints.md), sections 3 and 4.

**Flags**

| Flag | Default | What it does |
|---|---|---|
| `--input_json_path` | required | the input JSON |
| `--dump_dir` | `./output` | output directory (created) |
| `--load_checkpoint_dir` | `$PROTENIX_ROOT_DIR/checkpoint` (`~/checkpoint` if unset) | the weights are `<dir>/<model_name>.pt`; always pass it |
| `--model_name` | `protenix_base_default_v1.0.0` | the file stem; always pass it |
| `--seeds` | `101` | comma-separated |
| `--sample_diffusion.N_sample` | 5 | samples per seed |
| `--sample_diffusion.N_step` | 200 | denoising steps |
| `--use_msa` | True | read the MSAs (section 3) |
| `--allow_missing_protein_msa` | False | True folds a protein without an MSA instead of stopping |
| `--data.template.enable_3D` | True | the model uses the 3D templates (they are read either way) |
| `--use_wandb` | True | logs to Weights & Biases; pass False unless you want a run there |
| `--load_strict` | False | True fails on any key mismatch (the post-CASP specs pass True); a release file must load exactly either way (section 9) |
| `--ckpt_config`, `--override_ckpt_config` | none, false | see "Which checkpoint loads" |
| `--ranking.top_n`, `--ranking.rank_by` | 0, `plddt` | write the N best (section 7); 0 = off |
| `--dump_chemmap` | false | true saves the chemical mapping head's 1D output (section 6); needs `--data.chemical_mapping.enable_1D true`, which Nucleo post-CASP's config sets |
| `--postprocess.recipe` | `none` | `openmm` relaxes every prediction (section 8) |
| `--inference_dropout` | False | never set True (Rules) |
| `--triangle_attention`, `--triangle_multiplicative` | `cuequivariance` | `torch` is slower; for a machine without CUDA (`fleet_predict.py` switches by itself) |

On GPUs with compute capability below 8 the runner switches to fp32 and torch kernels by itself. The runners differ
in numerics, not only in the kernel:

| | `predict_rna.py`, `fleet_predict.py` | `runner/inference_rna.py` (the evaluation runner) |
|---|---|---|
| Forward pass | bf16 autocast (`--dtype bf16`); at 2,560 tokens or fewer the diffusion sampler and confidence head run fp32 | fp32 (ignores `--dtype`); bf16 only above 2,560 tokens or 20,000 atoms, or with `NUCLEO_BF16_EVAL=1` |
| `enable_efficient_fusion`, `enable_diffusion_shared_vars_cache` | true (`configs/configs_inference.py`) | false (`configs/configs_base.py`) |
| Triangle attention | `cuequivariance` | `triattention` unless `TRIANGLE_ATTENTION` is set |
| Diffusion samples | one at a time above 2,560 tokens or 20,000 atoms, else 5 together | the same |

Coordinates from the two are therefore not directly comparable, even at the same seed
([troubleshooting.md](troubleshooting.md), section 3; [known_issues.md](known_issues.md), section 3). To run
`predict_rna.py` with the evaluation runner's settings, add `--dtype fp32 --enable_efficient_fusion false
--enable_diffusion_shared_vars_cache false --triangle_attention triattention`.

## 5b. Predict with a fleet spec: `fleet_predict.py`

Nucleo post-CASP through its one-member spec (`INPUT_TEMPLATES_DIR` holds the MMseqs2 CSVs, e.g. `mmseqs_one.py`'s
`--out`). With one member, `--max_per_ckpt` must be at least `--top_n`, or you get one structure:

```bash
export INPUT_MSA_DIR=<dir with A.a3m, B.a3m, ...>
export INPUT_TEMPLATES_DIR=<dir with A.templates.csv, ...>
export OUTPUT_DIR=<output dir>
python fleet_predict.py \
  --fleet_spec fleet_specs/nucleo_post_casp.yaml \
  --input_json my_target.json \
  --seeds 101,102,103,104,105,106,107,108,109,110,111,112,113,114,115 --n_sample 5 \
  --top_n 5 --max_per_ckpt 5 --rank_by plddt \
  --postprocess openmm
```

The Nucleo CASP fleet, at the protocol of its model card (5 checkpoints x 3 seeds x 5 samples = 75 structures, one
kept per checkpoint; `INPUT_TEMPLATES_DIR` holds the JohnTBM CSVs):

```bash
python fleet_predict.py \
  --fleet_spec fleet_specs/nucleo_casp_fleet.yaml \
  --input_json my_target.json \
  --seeds 101,102,103 --n_sample 5 \
  --top_n 5 --max_per_ckpt 1 --rank_by plddt \
  --postprocess openmm
```

The model cards' numbers are on relaxed structures, hence `--postprocess openmm`; turn the run into a finished top 5
as in section 8. These commands match the evals' protocol (seeds, samples, ranker, templates, relax), not their
runner (section 5a), so their coordinates are not bit-comparable with the evaluation structures.

Before a GPU run, `python scripts/rna_predict_select/preflight_input.py my_target.json --msa-dir $INPUT_MSA_DIR
--tpl-dir $INPUT_TEMPLATES_DIR` checks that every chain's MSA query row and template CSV spell the input sequence.

**Specs**

| Spec | Members | Needs |
|---|---|---|
| `nucleo_post_casp.yaml` | Nucleo post-CASP, MSA + MMseqs2 templates through `template_gate: eval` | MSA dir, MMseqs2 template CSVs |
| `nucleo_post_casp_tplfree.yaml` | Nucleo post-CASP without templates | MSA dir |
| `nucleo_post_casp_contact.yaml` | Nucleo post-CASP with contacts from the input | as `nucleo_post_casp.yaml`, plus `contact_pairs` |
| `nucleo_post_casp_curtpl.yaml` | Nucleo post-CASP with curated template CSVs, `template_gate: none` | MSA dir, curated CSVs |
| `nucleo_casp_fleet.yaml` | the Nucleo CASP fleet: PDB-1, PDB-2, Distilled-1, Distilled-2, Distilled-3 | MSA dir and template dir (four members take templates); evaluated on JohnTBM CSVs |
| `smoke.yaml` | PDB-1 alone, no templates | MSA dir; a quick end-to-end check |
| `contact_specialist_msa{on,off}.yaml` | the contact specialist, contacts only (templates and atom templates off) | `contact_pairs` in the input ([conditioning.md](conditioning.md), section 4) |
| `atom_template_contacts_specialist_de_novo_contact_msaoff.yaml` | the atom template and contacts specialist as an MSA-off contact arm | `contact_pairs` in the input |
| `atom_template_contacts_specialist_template_forward.yaml` | the atom template and contacts specialist with 3D templates of a close molecule, MSA on | MSA dir, template CSVs |

- No spec runs atom templates. Run the atom template and contacts specialist through `predict_rna.py` with
  `--data.template.atom_template_inject_mode both` ([checkpoints.md](checkpoints.md), section 7).
- The spec schema and per-member keys are in `fleet_specs/README.md`. The evals card pins `nucleo_casp_fleet.yaml` by
  sha256: do not edit it.

**What the harness does**

1. Reads `OUTPUT_DIR` (always), `INPUT_MSA_DIR` (if any member has `use_msa: true`) and `INPUT_TEMPLATES_DIR` (if any
   member has `use_template: true` and the input carries no `conditioning.template_cif`); exits 2 if one is missing.
2. Checks protein MSAs (section 3).
3. Finds one MSA and one template CSV per RNA chain, in this order:
   1. `manifest.json` in the directory, mapping chain letter to file (`{"A": "chainA.a3m"}`);
   2. `<letter>.a3m` / `<letter>.MSA.fasta`, `<letter>.templates.csv` / `.templates.csv.gz`;
   3. `<target>_<letter>.<ext>`, then `<target>.<ext>`.

   A chain with no file stops the run with every path it tried. A homodimer (`count: 2`) needs an MSA and a
   template file for each copy (A and B); the MSA is attached once per entity, from the first copy's file.
4. If every template CSV is blank (no finite coordinate), runs all members with templates off, with a warning.
5. Writes one input per member, `$OUTPUT_DIR/_inputs/<id>.json`:
   - `rnaonly: true` members get the RNA entries only; RNA chains are re-lettered from A, and their files are still
     found by the letter in your original input. Hand-written conditioning keeps your letters (section 2);
   - `use_msa` members get `unpairedMsaPath` on each RNA entry;
   - `use_template` members get `template_csv_files`, `template_max_slots: 4` and the member's `template_gate`.
6. Runs each member's runner (`runner/predict_rna.py`, or `scripts/predict_with_chemmap.py` for the post-CASP specs),
   one after the other, with `--use_msa` and `--data.template.enable_3D` from the spec and
   `--use_wandb False --load_strict False --ranking.top_n 0`. Of the other template channels, `enable_contact`
   takes the spec's `use_contact` when set; `enable_1D` and `enable_2D` have no spec key. A channel the spec leaves
   unset gets no flag when the checkpoint's config sets it, and False otherwise. `extra_args` is appended last (the post-CASP specs pass `--load_strict true` and their chemical mapping
   settings there). On a host without CUDA it adds torch triangle kernels.
7. A member that fails or passes `--timeout_per_ckpt_seconds` is logged and skipped. The pool uses what finished;
   no structure at all exits 1 (`fleet_rank_and_symlink produced no output`).
8. Pools all members' predictions and writes the top N (section 7).

**Flags**

| Flag | Default | What it does |
|---|---|---|
| `--input_json` | required | bare JSON (section 2) |
| `--fleet_spec` | required | the YAML |
| `--seeds` | `101,202,303` | comma-separated; the evaluated protocols use `101,...,115` (post-CASP) and `101,102,103` (fleet) |
| `--n_sample` | 5 | samples per seed per member |
| `--top_n` | 5 | structures kept |
| `--rank_by` | `plddt` | pool ranker: `plddt`, `gpde`, `ptm`, `ranking_score`, `random` |
| `--max_per_ckpt` | 1 | at most this many kept structures per member |
| `--random_seed` | 101 | for `--rank_by random` |
| `--postprocess` | `none` | `openmm` relaxes every member's predictions |
| `--postprocess_family`, `--openmm_iter` | `v1`, family default (100) | OpenMM settings |
| `--allow_missing_protein_msa` | False | see section 3 |
| `--timeout_per_ckpt_seconds` | 21600 | per-member wall-time cap; 0 disables |
| `--no_pool` | off | skip the pooled top N, for one target's seeds split across several jobs |
| `--inference_dropout` | False | never set True (Rules) |

## 5c. Predict on BioIR: `predict_bioir.py`

`runner/predict_bioir.py` runs one released checkpoint on BioIR (BioNeMo Inference Runtime), NVIDIA's inference engine
with fused kernels and CUDA Graphs. It gives the predictions of `predict_rna.py` 6 to 10 times faster. It reads the same
input JSON and writes the same per-checkpoint layout (section 6). Use it when you run many targets or many seeds with
one checkpoint. For several checkpoints, run it once per checkpoint; `fleet_predict.py` does not call it.

BioIR runs in its own environment (Python 3.12, its own torch). The runner attaches Nucleo's weights and modules to
BioIR internals, so it is pinned to the release it was tested with and refuses another:

```bash
python3.12 -m venv bioir && . bioir/bin/activate
pip install "bionemo-ir[all]==0.2.2"
```

A target with no `conditioning` block runs in one step, in the BioIR env:

```bash
python runner/predict_bioir.py \
  --input_json_path my_target.json \
  --dump_dir output/my_target \
  --checkpoint release_data/checkpoints/nucleo_post_casp.pt \
  --seeds 101,102,103
```

A target with a `conditioning` block (templates, contacts, secondary structure, distance maps) takes one step before, in
the `nucleo` env: `--make_conditioning` builds its features with Nucleo's own code (`<safe_name>.npz` per target, with
`/` replaced by `_` as `runner/dumper.py` does) and stops. Pass the same `--checkpoint` and `--conditioning_dir` to
both steps:

```bash
# nucleo env
python runner/predict_bioir.py --make_conditioning \
  --input_json_path my_target.json --conditioning_dir cond \
  --checkpoint release_data/checkpoints/nucleo_post_casp.pt
# bioir env
python runner/predict_bioir.py \
  --input_json_path my_target.json --dump_dir output/my_target --conditioning_dir cond \
  --checkpoint release_data/checkpoints/nucleo_post_casp.pt \
  --seeds 101,102,103
```

**What it runs.** Every released checkpoint: Nucleo post-CASP, the five CASP fleet members and the two specialists,
each with its config copy (`<stem>.nucleo_config.yaml`), as `predict_rna.py` does. Unlike `predict_rna.py`, the runner
applies the checkpoint's `data.global_allowed_mol_types` (so `Distilled-1` and `PDB-2` drop non-RNA chains, matching
`fleet_predict.py`). Supported `conditioning` inputs: 3D templates (CSV, CIF, block-diagonal), contacts and secondary
structure, and distance maps. Nucleo's modules for them (the RNA template module, the contact map module, and
optionally the chemical mapping head) run on BioIR.

**What it does not run.** Atom templates (`atom_template_cif`), modifications, covalent bonds, and `FILE_` ligands:
the runner skips such a target with a message. Run `predict_rna.py` for them (CCD ligands, ions, and SMILES ligands
are supported). There is no in-runner relaxation (run section 8 on the CIFs).

**Outputs.** Every sample as `<safe_name>_seed_<seed>_sample_<k>.cif`, with its scalar confidence scores (`plddt`,
`ptm_rna`, `ptm`, `iptm`, `gpde`, `ranking_score`) in `<safe_name>_seed_<seed>_summary_confidence_sample_<k>.json`.
Pass `--need_atom_confidence` to also write `<safe_name>_full_data_sample_<k>.json` (`token_pair_pae`,
`token_asym_id`, `atom_plddt`), and `--dump_chemmap` to run Nucleo's chemical mapping head and write
`<safe_name>_seed_<seed>_chemmap.npz` (`chemmap_1d`). Rank them with
`python runner/rank_predictions.py --dump_dir <dump_dir> --top_n 5 --rank_by plddt` (section 7). Differences from
`predict_rna.py`: no 5' `OP3` atom, no `.pdb` copy, `sample_<k>` is unranked (`predict_rna.py` orders samples by
`ranking_score`), and BioIR also writes its own top-ranked copy `<safe_name>_seed_<seed>.cif` and
`<safe_name>_seed_<seed>_scores.json` in `predictions/`.

**Templates, contacts and MSAs.** The checkpoint config sets `data.msa.enable`, `data.template.enable_3D` and
`data.template.enable_contact` (so `PDB-1` and the two specialists ignore 3D template slots unless overridden). Use
`--use_msa`, `--enable_3D` and `--enable_contact` (`true`/`false`) to override them as on `predict_rna.py`.

**Same seed, same structures.** On the same GPU, a seed gives the same coordinates on every run, conditioning
included. They are not `predict_rna.py`'s coordinates at that seed: the kernels differ.

**Flags**

| Flag | Default | What it does |
|---|---|---|
| `--input_json_path` | required | the input JSON (section 2); MSA paths are relative to its folder |
| `--dump_dir` | required | output directory (created) |
| `--checkpoint` | `release_data/checkpoints/nucleo_post_casp.pt` | a released checkpoint; its config copy beside it sets the molecule types, entity splitting, MSA pairing and conditioning modules |
| `--conditioning_dir` | none | the features `--make_conditioning` writes; required for a target with a `conditioning` block |
| `--make_conditioning` | off | `nucleo` env: write the conditioning features to `--conditioning_dir`, then stop |
| `--seeds` | `101` | comma-separated |
| `--n_sample`, `--n_step` | 5, 200 | samples per seed, denoising steps |
| `--recycling_steps` | 9 | BioIR counts the recycles after the first: 9 is Nucleo's 10 cycles |
| `--frame_reuse_period` | 0 | BioIR step reuse: `0` (every step) or `4` (requires `--n_step` in `{100, 150, 200, 400}`): runs the denoiser every 4th step in the noise-free tail (4: 45.0 s instead of 47.8 s below), same accuracy, coordinates differ slightly |
| `--use_msa` | checkpoint config | override `data.msa.enable` (`true`/`false`) |
| `--enable_3D` | checkpoint config | override `data.template.enable_3D` (`true`/`false`) |
| `--enable_contact` | checkpoint config | override `data.template.enable_contact` / contact map module (`true`/`false`) |
| `--dump_chemmap` | off | run Nucleo's chemical mapping head on BioIR's Pairformer and write `<safe_name>_seed_<seed>_chemmap.npz` |
| `--need_atom_confidence` | off | write `<safe_name>_full_data_sample_<k>.json` (`token_pair_pae`, `token_asym_id`, `atom_plddt`) |

The first seed of a run also captures BioIR's CUDA graphs, so it takes longer than the next ones.

**Speed and accuracy.** Against `predict_rna.py` on one H100, 25 `eval_external` targets, 5 samples per seed. Times
are the runners' logged model time (BioIR) and forward time (`predict_rna.py`), without featurization. Accuracy is
the mean over targets of the best of 5 (TM-score and OpenStructure lDDT through `benchmark/scoring`):

| Run | Seeds | BioIR | `predict_rna.py` | Best-of-5 TM, BioIR / `predict_rna.py` |
|---|---|---|---|---|
| Nucleo post-CASP | 1 | 47.8 s | 352.1 s | 0.618 / 0.614 (lDDT 0.754 / 0.752) |
| CASP fleet member PDB-1 | 3 | 163 s | 1,036 s | 0.489 / 0.500 |
| CASP fleet member Distilled-1 (RNA only) | 3 | 85 s | 833 s | 0.533 / 0.531 |
| Nucleo post-CASP, contacts | 3 | 172 s | 1,178 s | 0.625 / 0.625 |

Over every supported checkpoint and conditioning input, the best-of-5 TM-scores of the two runners differ by at most
0.011, and the structures follow 3D templates and contacts as closely.

## 6. Outputs

`predict_rna.py`:

```
<dump_dir>/
  <name>/
    seed_<S>/predictions/
      <name>_seed_<S>_sample_<R>.cif  (.pdb)              # the structure
      <name>_seed_<S>_summary_confidence_sample_<R>.json  # confidence
      <name>_seed_<S>_chemmap.npz                         # --dump_chemmap true, or predict_with_chemmap.py
      refined/<name>_seed_<S>_sample_<R>.refined.cif       # --postprocess.recipe openmm only
    top_<N>_by_<rank_by>/                                 # --ranking.top_n > 0
      rank_01_cif.cif  rank_01_pdb.pdb  rank_01_summary.json   # absolute symlinks
      manifest.tsv                                         # rank, seed, sample_idx, <rank_by>, cif, pdb, summary
  ERR/<name>.txt                                           # per-target errors
```

`fleet_predict.py`:

```
$OUTPUT_DIR/
  _inputs/<id>.json                       # the exact input each member saw
  <id>/<target>/seed_<S>/predictions/     # each member's predict_rna.py output, as above
  <target>/fleet_top_<N>_by_<rank_by>/    # rank_0K_{cif,pdb,summary} symlinks + manifest.tsv (adds ckpt_id, local_rank_by)
```

**Confidence JSON:** `plddt` (0-100), `gpde` (lower is better), `ptm`, `ptm_rna`, `iptm`; per chain `chain_plddt`,
`chain_gpde`, `chain_ptm`, `chain_iptm`, and per chain pair `chain_pair_plddt`, `chain_pair_gpde`, `chain_pair_iptm`,
`chain_pair_iptm_global` (`chain_plddt` and `chain_pair_plddt` are 0-1, not 0-100); `has_clash` (inter-chain clash
flag), `disorder`, `ranking_score` (= 0.8 ipTM + 0.2 pTM - 100 x `has_clash`), `num_recycles` (10 for every released
checkpoint).

- `ptm_rna` is pTM over the RNA tokens only, with US-align's RNA d0 (the benchmark TM's). Judge the global fold of a
  prediction, and rank predictions across targets or inputs, by it rather than by `ptm`, which tracks TM-score less
  well on complexes (the model card's confidence table). Within one target's samples it ranks no better than pLDDT,
  so keep pLDDT as the ranker; `--rank_by` has no `ptm_rna` option, and `ptm_rna` has no per-chain version.

**Chemical mapping profiles** are the head's predictions; neither entry point takes measured profiles as input
(measured profiles enter only in training, [conditioning.md](conditioning.md), section 6).
Two writers, both to `<name>_seed_<S>_chemmap.npz`, row i = `sample_<i>` of the same seed:

- `predict_rna.py --dump_chemmap true`: `chemmap_1d` [samples, tokens, 10], channel 0 = DMS, 1 = 2A3, the rest
  unsupervised. It stops if the checkpoint has no chemical mapping head weights or the input carries profiles.
- `scripts/predict_with_chemmap.py` (same arguments as `predict_rna.py`, no `--help` either; the post-CASP specs'
  runner): `profile_1D` as above, plus `profile_2D` [samples, tokens, tokens, 7] whose supervised channels are 2, 3
  and 6 ([conditioning.md](conditioning.md), section 6).

Both check that the head's weights load, not that they were trained. Which checkpoints have a trained head:
`fleet_specs/README.md`, "Chemical mapping heads".

## 7. Ranking

- **Rank by pLDDT.** Never pool Nucleo post-CASP with other checkpoints by pLDDT (its pLDDT runs higher): pick within
  each checkpoint, or keep a fixed number from each. GPDE is a second opinion within one checkpoint.
- **Keep five.** In a fleet, `--max_per_ckpt 1`, so the five come from five checkpoints.
- **Protein-RNA complexes:** the evaluated protocols rank every input, complexes included, by the global pLDDT. When
  the protein holds most of the tokens, global pLDDT mostly reflects it; an alternative, which no evaluation measured,
  is to rank within one checkpoint by the RNA chain's `chain_plddt` (0-1) or by the protein-RNA `chain_pair_iptm` in
  the confidence JSON. Neither `fleet_predict.py --rank_by` nor `rank_predictions.py` ranks by a per-chain key, so
  that needs your own script.
- **The sample number `R` is not a quality order.** Samples are numbered by `ranking_score`. Use the
  `top_N_by_plddt/` directory.
- **Re-rank without predicting again.** A new `top_n` / `rank_by` writes a new directory beside the old ones; the
  same pair overwrites that directory's links and manifest:
  ```bash
  python runner/rank_predictions.py --dump_dir output/my_target --top_n 3 --rank_by gpde
  python runner/rank_predictions.py --output_dir $OUTPUT_DIR --sample_name <target> \
    --ckpt_ids PDB-1,PDB-2,Distilled-1,Distilled-2,Distilled-3 \
    --top_n 5 --rank_by plddt --max_per_ckpt 1
  ```
  The CLI's `--max_per_ckpt` defaults to 2, not 1: pass it.

## 8. Relaxation

`--postprocess openmm` (fleet) or `--postprocess.recipe openmm --postprocess.model_family v1` (`predict_rna.py`) runs
unrestrained OpenMM minimisation (amber14-all, 100 iterations for family v1) on every prediction, the recipe the
evaluation scored. It writes `refined/<stem>.refined.cif` next to each raw structure.

- **The refined file holds the nucleic-acid chains only.** The recipe removes protein, ligand and ion chains (DNA
  stays) and the first residue's 5'-phosphate, and writes B-factors 0. A ligand, ion or modified residue inside an
  RNA chain stays and makes OpenMM fail ([postprocessing.md](postprocessing.md), section 2).
  `scripts/restore_pdb_atoms_and_bfactors.py` puts pLDDT back as B-factors and re-injects every atom the relax
  removed, ATOM and HETATM alike, at its raw coordinates, so ligands come back unrelaxed
  ([postprocessing.md](postprocessing.md), section 6).
- **The `top_N` and `fleet_top_N` directories link the raw structures**, ranked by the raw confidence: take each
  pick's refined copy from its member's `seed_<S>/predictions/refined/`.
- **The chirality and ribose guards are off** on every default relax path, so a relax can invert ribose centres
  unnoticed by OST and Phenix. Check relaxed picks with `scripts/relax_qc/bundle_qc.py` (column `chir_inverted`), and
  keep the raw model where the relaxed one fails (`scripts/relax_qc/arbitrate_relax.py`).
- **Ligand complexes** need a restrained holo relax of RNA and ligand together: `scripts/relax_qc/holo_relax.py`, in
  `$NUCLEO_OPENMM_ENV`.

**From a fleet run to a finished top 5.** After `fleet_predict.py --postprocess openmm`, collect each pick's raw and
relaxed files, restore pLDDT into the relaxed ones, then check and arbitrate. Run it on CPU, with the set-up of
[postprocessing.md](postprocessing.md), section 1:

```bash
TOP=$OUTPUT_DIR/<target>/fleet_top_5_by_plddt
mkdir -p post/raw post/relaxed
for k in 01 02 03 04 05; do
  cif=$(readlink -f $TOP/rank_${k}_cif.cif); d=$(dirname $cif); s=$(basename $cif .cif)
  cp $d/$s.pdb post/raw/rank_$k.pdb
  python -c "import gemmi,sys; gemmi.read_structure(sys.argv[1]).write_pdb(sys.argv[2])" \
    $d/refined/$s.refined.cif post/rank_$k.refined.pdb
  python scripts/restore_pdb_atoms_and_bfactors.py --refined post/rank_$k.refined.pdb \
    --original $d/$s.pdb --out post/relaxed/rank_$k.pdb --drop-5p
done
python scripts/relax_qc/bundle_qc.py post/relaxed --glob 'rank_*.pdb' --out post/qc_relaxed.tsv
python scripts/relax_qc/arbitrate_relax.py --raw post/raw --relaxed post/relaxed --out post/arbitrated
```

- The restore and its flags: [postprocessing.md](postprocessing.md), section 6 (a missing raw `.pdb`: convert the
  `.cif` with gemmi).
- `arbitrate_relax.py` ships, per model, the eligible candidate with the lowest clashscore, and on a tie the raw
  file (it is the first candidate). A raw model that already reads clashscore 0 therefore ships raw beside relaxed
  ones, a mixed bundle. For an all-relaxed bundle (the evals scored the relaxed file of every pick), ship
  `post/relaxed/` where `bundle_qc.py` passes every model, and take the arbitration's pick only for a model whose
  relaxed copy fails.
- **Protein-RNA complexes:** this route leaves the protein unrelaxed. The relax removes it and the restore puts it
  back at raw coordinates, so its clashes stay, and `bundle_qc.py` and `arbitrate_relax.py` can reject every model,
  raw and relaxed. Relax the whole complex with the worker instead ([postprocessing.md](postprocessing.md), section 8)
  and run `bundle_qc.py` / `arbitrate_relax.py` on those files.

Details and the guarded worker: [postprocessing.md](postprocessing.md).

## 9. Check a run

In the log of each `predict_rna.py` run:

- `Architecture: N_cycle=10, N_step=200`.
- `Checkpoint config: embedded: <n> of <m> flags applied` (or `sidecar <path>`). A `WARNING: checkpoint ... carries
  no config` means repo defaults.
- `Checkpoint load: missing=0, unexpected=0` for a release file. A release file (it carries `nucleo_meta`) must load
  exactly: a missing, unexpected or shape-mismatched key stops the run (`a release file must load exactly`) unless
  `--override_ckpt_config true`. For a checkpoint without `nucleo_meta` under `--load_strict False`, a
  `Dropped <n> shape-mismatched keys` line lists keys left at their initial values, and
  `WARNING: checkpoint weights not used by this model` means a wrong architecture flag.
- `Triangle kernels: mult=..., attn=...` and `Inference dropout: False`.
- `Conditioning: templates=<k>` (and `contacts=<n>`) per target: the featurizer read your templates.
  `unconditioned` on a target you gave templates means they were not read. The line appears even with
  `--data.template.enable_3D False`, when the model ignores them, so check that flag too. For `template_cif`, read
  `Template from <cif>: <n> slot(s), <m> mapped tokens`.
- In the confidence JSON: `plddt` is a number, not NaN, and `num_recycles` is 10.

## Rules and pitfalls

- **Never pass `--inference_dropout True`.** It applies the pairformer's training-rate dropout at inference, which no
  evaluation used. `predict_rna.py` refuses it unless `NUCLEO_ALLOW_INFERENCE_DROPOUT=1` is set for a deliberate
  dropout experiment; `fleet_predict.py` accepts the flag, every member then exits, and the run fails with exit 1
  after trying them all.
- **Do not rank by pTM, ipTM or `ranking_score` across checkpoints.** Their scale differs between checkpoints, so a
  pooled sort keeps picking one checkpoint; `ranking_score` also carries a -100 `has_clash` penalty, which makes it an
  outlier flag, not a score.
- **Spend extra compute on more checkpoints before more seeds.** More seeds raise the best structure, not the one
  you ship.
- **Template and contact rules** (blank-template controls, pLDDT under templates, obedience, slots, chain
  arrangement, letters on RNA-only members): [conditioning.md](conditioning.md), "Rules and pitfalls".
- **Check conditioning where the model reads it, not where you wrote it.** A harness can add or override a field;
  read the `Conditioning:` log line and `_inputs/<id>.json`.
- **Compare predictions only within one GPU type and one runner.** Keep one GPU type per campaign. The evaluation
  runner's precision, fusion and default triangle kernel differ from the prediction runners' (section 5a).
- **Pass the seeds inside the job command.** A scheduler's environment flag (`bsub -env`) splits on commas, so
  `--seeds 101,102,103` passed through it breaks; never `eval` a `bsub` line.
- **Load a checkpoint through its spec, or by its stem and directory.** `--model_name` picks the weights and, for a
  registered architecture name, an architecture block; another name for the same weights runs other settings
  without failing. Check the `Architecture:` and `Checkpoint config:` log lines (section 9).
- **Score with `benchmark/scoring`, never a bare `USalign` call.** USalign's defaults score only the first chain of a
  multimer ([evaluation.md](evaluation.md), section 4).
