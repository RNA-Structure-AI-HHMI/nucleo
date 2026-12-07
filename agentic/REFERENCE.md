# Agentic Folding reference

Formats, checkpoint facts, sharp edges and the scripts behind `PLAYBOOK.md`. This file holds mechanics; the
reasons are in PLAYBOOK, cited by rule id. Paths are relative to the checkout root. Every site-specific path or
name is an environment variable (section 1); this file never spells one out.

## 1. Environment variables

Set them in `.env` at the checkout root (start from `.env.example`) and load it before any step:
`set -a; . ./.env; set +a` (plain `source` does not export to Python). A script that needs a variable reads it with
`os.environ.get` and stops with an error naming it when unset; a tool named only by its binary falls back to PATH.

| variable | what it holds | read by (else the agent passes it as a flag) |
|---|---|---|
| `NUCLEO_ROOT_DIR` | the checkout (set per checkout: `export NUCLEO_ROOT_DIR=$PWD`) | |
| `NUCLEO_PREDICT_ROOT` | root for raw prediction pools (outside git) | |
| `NUCLEO_DATA_ROOT` | data root: the CCD cache, the evaluation inputs (`eval_external/`, `eval_internal/`), the JohnTBM CSVs (`templates_johntbm/`) | data pipeline; `scripts/relax_qc/holo_relax.py` (default `--ccd`) |
| `NUCLEO_INFER_ENV` / `NUCLEO_BW_ENV` | conda env names, `nucleo` (A100 / H100 / H200 / L4) and `nucleo_bw` (Blackwell GPUs); the inference env must also carry OpenMM (`runner/postprocess.py`, SE-35) | |
| `NUCLEO_OPENMM_ENV` | env with OpenMM, openmmforcefields, openff-toolkit, RDKit and AmberTools | `scripts/relax_qc/holo_relax.py` (activate it) |
| `NUCLEO_OST_ENV` / `NUCLEO_OST` | OpenStructure env name, and its `ost` binary | `scripts/relax_qc/bundle_qc.py`, `arbitrate_relax.py` (`NUCLEO_OST`), `benchmark/scoring` |
| `NUCLEO_PHENIX_ENV` | script to source before `phenix.clashscore` (Phenix is not bundled) | `scripts/relax_qc/bundle_qc.py`, `arbitrate_relax.py` |
| `NUCLEO_RMSA_JOB` / `NUCLEO_RMSA_CACHE` | rMSA job wrapper (absolute path), and the cache of finished per-target MSAs | `scripts/msa/rmsa_one.sh`; `scripts/msa/stage_msa.py --name` (cache) |
| `NUCLEO_MMSEQS_TEMPLATE_DB` | MMseqs template search database, built once with `scripts/templates/build_template_db.py` (the PDB on its build day; `mmseqs_one.py --cutoff` sets the date) | `blind_eval/stage.py`; the skills pass it as `scripts/templates/mmseqs_one.py --db` |
| `NUCLEO_PDB_MMCIF_DIR` | local PDB mmCIF mirror (analog thresholds, templates) | `scripts/rna_predict_select/count_ligand_interactions.py --ids` |
| `NUCLEO_RNET_DIR` / `NUCLEO_RNET_WEIGHTS` | RibonanzaNet-SS code (default `tools/rnet-inference`) and its weights (PLAYBOOK ESC-04) | `scripts/conditioning/rnet_pk.py` |
| `NUCLEO_HTMLPDF_ENV` | env PREFIX (for `mamba run -p`) with `wkhtmltoimage` and `wkhtmltopdf` (review-package step 7) | `scripts/review/build_expert_brief.py --pdf` |
| `NUCLEO_USALIGN` | USalign binary | `scripts/rna_predict_select/selection.py`, `benchmark/scoring` (else PATH) |
| `DSSR_BIN` | x3dna-dssr binary (not bundled) | `scripts/rna_predict_select/rna_detectors.py` (and every tool that imports it), `audit_function_critical.py` (else PATH) |
| `NUCLEO_CPU_QUEUE` | CPU scheduler queue | `scripts/msa/rmsa_one.sh`, the skills |
| `NUCLEO_GPU_QUEUE`, `NUCLEO_GPU_QUEUE_SMALL` | GPU scheduler queues (the small one for smokes) | `blind_eval/predict.sh` (`NUCLEO_GPU_QUEUE`), the skills |
| `NUCLEO_LSF_PROJECT` | scheduler project / accounting flag, if the site requires one | the `NUCLEO_CPU_QUEUE` readers |
| `NUCLEO_EVALS_ROOT` | per-user write root of the evals suite | `evals/` |
| `NUCLEO_INTERNAL_EVAL_DIR` | the private internal-target references (`references.tsv`), for those who hold them | `evals/`, the agentic benchmark's scorer; off limits on a benchmark run |

Read by the code, set per run (not in `.env`):

| variable | read by |
|---|---|
| `OUTPUT_DIR`, `INPUT_MSA_DIR`, `INPUT_TEMPLATES_DIR` | `fleet_predict.py` (section 3) |
| `$VARS` inside a spec's `extra_args` | `fleet_predict.py` expands them |
| `CASP_AUTHOR` | `scripts/casp/casp_build.py` (or one line on stdin); never an argument, never written to a file (PLAYBOOK CASP-06) |
| `NUCLEO_ALLOW_INFERENCE_DROPOUT` | the runners (SE-04) |

Use `NUCLEO_INFER_ENV` on A100 / H100 / H200 / L4 and `NUCLEO_BW_ENV` on Blackwell GPUs (`docs/install.md`); never
run the Blackwell env on A100 / H100 / H200.

## 2. Input JSON

A JSON list, one entry per (target, variant):

```json
[{"name": "tgt",
  "sequences": [
    {"proteinChain": {"sequence": "MKV...", "count": 1, "unpairedMsaPath": "/abs/prot_A.a3m"}},
    {"rnaSequence":  {"sequence": "GGAC...", "count": 2}},
    {"ligand":       {"ligand": "CCD_ATP", "count": 1}},
    {"ion":          {"ion": "MG", "count": 2}}],
  "conditioning": { }}]
```

- Entity keys: `rnaSequence`, `dnaSequence`, `proteinChain`, `ligand`, `ion` (a `proteinSequence` key is rejected).
  RNA alphabet ACGUN plus X and I; DNA ACGTN plus X, I and U. `modifications: [{modificationType: "CCD_xxx",
  basePosition: i}]` is optional.
- One entry per distinct chain, `count: N` for identical copies. Never concatenate chains into one sequence; use the
  same per-chain sequence for the input, the MSA and the template.
- Ligands: `CCD_<code>` (several codes joined by `_`), a SMILES string, or `FILE_<path>`. Non-CCD ligands get
  residue names `l01..l99`.
- Chain letters are assigned in listing order over physical chains (ligands and every `count` copy included):
  asym 0 -> A, 1 -> B, ...; from asym 26 on the name is `chain_<asym>`. Per-chain files, contact chain ids and
  template mapping keys all use these letters, not author chain ids. A protein-first input makes the RNA chain B.
  `scripts/rna_predict_select/preflight_input.py` letters chains the same way.
- `conditioning` keys used in this workflow (sections 5-7): `template_csv_files`, `template_max_slots`,
  `template_gate`, `template_cif`, `template_chain_mapping`, `template_residue_offset`, `template_residue_map`,
  `template_unified_slot`, `template_slot_groups`, `contact_pairs`, `contact_dropout` (0.0 at inference),
  `atom_template_cif`, `atom_template_mappings`.
- Also read on the predict path, not used or tested in this workflow (`nucleo/data/conditioning/spec.py`):
  `secondary_structure` (dot-bracket, turned into contacts), `template_slot_mask`,
  `template_residue_dropout_3D`, `template_dropout`, `template_include_residues`, `template_exclude_residues`,
  `custom_distogram_npz`, `template_block_diagonal`.

## 3. Per-chain staging for fleet_predict.py

fleet_predict.py takes `--input_json` (the bare JSON, no MSA paths for RNA) and environment variables:

| variable | required when |
|---|---|
| `OUTPUT_DIR` | always (there is no output-dir flag); predictions land in `$OUTPUT_DIR/<ckpt_id>/` |
| `INPUT_MSA_DIR` | any member has `use_msa: true` |
| `INPUT_TEMPLATES_DIR` | any member has `use_template: true` and the input carries no `conditioning.template_cif` |

Lookup per physical RNA chain letter L, in order: `manifest.json` entry for L, `L.a3m`, `L.MSA.fasta`,
`<target>_L.*`, `<target>.*` (templates: `L.templates.csv` or `L.templates.csv.gz`, same fallbacks). A missing file
for any chain raises FileNotFoundError before any checkpoint runs. Protein chains are not looked up: their MSA path
goes in the JSON.

- Homo-oligomer: stage one file per physical copy (copy the entity MSA); the MSA is attached once per entity from
  the first copy's letter.
- No homologs: a query-only a3m (`>query` + sequence). It behaves as MSA-off.
- No template for a chain (SUSPECT, or nothing found): a blank CSV, header only or every coordinate NaN
  (`scripts/templates/mmseqs_one.py --blank_chains` writes header-only). fleet_predict also counts an all -1e8
  sentinel CSV as blank, but write NaN or header-only. All chains blank: fleet_predict runs every
  member with `use_template False` (logged warning; SE-14). Some chains blank: template members still run the
  embedder on those chains.
- fleet_predict overwrites any `template_csv_files` already in the JSON for `use_template` members (and sets
  `template_max_slots 4` plus the member's `template_gate`); it leaves the template block alone only when the input
  carries `template_cif`.
- rnaonly members keep only `rnaSequence` entries.

## 4. Template CSV (per chain)

```
ID,resname,resid,x_1,y_1,z_1,x_2,y_2,z_2,...,x_40,y_40,z_40
tgt_A_1,G,1,12.3,4.5,-7.8,nan,nan,nan,...
```

- One row per query residue, in the exact input sequence; assert each `resname` equals the query base. Coordinates
  are C1' per template slot k = 1..40.
- Rows are keyed by the integer after the LAST underscore of `ID` (the 1-based contiguous residue index), not by
  the `resid` column (SE-02). A CSV built for a trimmed or offset sequence lands shifted with no error.
- Unaligned or untemplated positions: NaN (or the -1e8 sentinel, which the featurizer masks). 0.0 is a valid
  coordinate and pulls residues to the origin. Never interpolate gaps (JohnTBM CSVs are gap-filled; mask their
  unaligned positions to NaN only as a logged deviation, PLAYBOOK TPL-11).
- Slot budget: at most `template_max_slots` (4) per structure in TOTAL (SE-01). Slots interleave across chains
  (A_t0, B_t0, A_t1, ...) and are chain-isolated (no inter-chain geometry). A dimer gets 2 per chain, a tetramer 1,
  a pentamer leaves a chain with none. `scripts/templates/mmseqs_one.py` deals the total across chains in the
  loader's order. The loader keeps the first 4 non-blank slots in that interleaved order itself, so JohnTBM CSVs
  need no trimming; `scripts/templates/build_template_csv.py` takes at most 4 slots per chain, so for a multi-chain
  set choose which slots each chain gets yourself.
- JohnTBM format (fleet): the columns above, plus per slot `similarity_k` and, where recorded, `template_id_k`.
  MMseqs format (Nucleo post-CASP, written by
  `scripts/templates/mmseqs_one.py`): adds per-slot `identity_k`, `qcov_k`, `local_identity_k`, `n_aligned_k`. The
  `template_gate: eval` used by `fleet_specs/nucleo_post_casp.yaml` keeps a slot only if local identity >= 0.9 and
  `n_aligned_k >= min(25, ceil(0.8 L))`; a file without `n_aligned_k` passes NO slot (one warning, no error; SE-11).
  Use `template_gate: none` for agent-curated or decoy CSVs.
- The JohnTBM CSVs that ship are one per RNA chain, renumbered from 1; a repeated chain uses the first copy's file.
  Change slots only through `build_template_csv.py` (section 10).

## 5. Template CIF conditioning (token-3D, mmCIF only)

```json
"conditioning": {"template_cif": "/abs/tpl.cif",
  "template_chain_mapping": {"A": "B", "L1": "C"},
  "template_residue_offset": {"A": 0, "L1": -100},
  "template_residue_map": {"A": {"5": 7, "6": 8}},
  "template_unified_slot": false,
  "template_slot_groups": [["A", "B"]]}
```

- Mapping direction is query chain -> template chain. Only keys of `template_chain_mapping` get slots.
- `template_residue_offset`: one int for all chains or a per-chain dict; template_res = query_res - offset.
  `template_residue_map` overrides it for that chain; unmapped residues stay masked. Use the map for any indel.
- Keys starting with `L` are ligands (each ligand atom is its own token, matched by atom name); never give a polymer
  chain an `L` key. With slot groups, a ligand enters only slots whose group names its key. Removing a ligand's
  `L*` key drops its token pin (PLAYBOOK LOC-07).
- The polymer anchor is the atom named `C1'` only: rename protein CA to C1' in the CIF or the protein pins nothing.
- Only model 1 is read and PDB input is not read: write each needed model to its own mmCIF with gemmi in the caller
  (`st = gemmi.read_structure(pdb)`; per model `s = gemmi.Structure(); s.add_model(st[i]); s.setup_entities();
  s.make_mmcif_document().write_file(out)`).
- Remove untemplated residues from the CIF; never write (0,0,0) placeholders (the mask is set for any C1' found).
- Default: one slot per mapped chain, slots blind to each other. `template_unified_slot true` or
  `template_slot_groups` co-slots chains; do it only for chains whose geometry comes from one real structure.
- `template_cif` and `template_csv_files` do not merge: `template_cif` wins and the CSVs are dropped with a warning
  (SE-12). Put every chain to pin into one CIF. At most four slots on this path too.
- A dense near-exact donor is copied; a ~50%-identity partial donor acts as a basin prior.

## 6. Contact pairs

```json
"contact_pairs": [[12, 48], [13, 47],
  {"chain_i": "A", "res_i": 30, "chain_j": "B", "res_j": 5, "weight": 1.0},
  {"chain_i": "A", "res_i": 22, "atom_i": "N1", "chain_j": "C", "res_j": 1, "atom_j": "C8"}]
```

- Simple form: 1-based residue pairs on chain A only. Dict form: any chains, letters from section 2.
- `weight > 0` in-contact, `< 0` far-apart (default 1.0). Token-level proximity: 12 A nucleotide-nucleotide, 10 A
  nucleotide-ligand. Contacts cannot set base-pair geometry.
- Ligand side: always give `atom_i` / `atom_j`; a residue-level ligand contact resolves to one arbitrary (the last)
  atom token. Unmapped pairs are dropped with a warning.
- Consumed when the checkpoint consumes contacts: a ContactMapModule checkpoint (Nucleo post-CASP, or a run of the
  default training recipe) reads them whenever present; a legacy template-embedder checkpoint only with
  `data.template.enable_contact true`. The fleet members' configs set it false, so fleet members ignore contacts.

## 7. Atom templates

```json
"atom_template_cif": "/abs/donor.cif",
"atom_template_mappings": [{"template_chain": "A", "template_res": 14, "query_chain": "A", "query_res": 22}]
```

or a list of slots, each in its own frame: `"atom_template_cif": [{"cif": "...", "mappings": [...]}, ...]`.

- 1-based construct numbering; matching is per atom name. A mapping between different base types transfers only the
  sugar-phosphate atoms (the loader drops the base atoms). One slot per entry, up
  to `max_atom_templates` (3, the trained value; extras dropped with a warning).
- Features are built whenever `atom_template_cif` is present. For a control, omit the field.
- The inject mode is `data.template.atom_template_inject_mode` (default `input`). It comes from the checkpoint's
  config when it has one; pass it explicitly otherwise. fleet_predict never sets it, so drive load-bearing atom
  templates through runner/predict_rna.py.
- Checkpoint: the atom template and contacts specialist
  (`release_data/checkpoints/specialists/atom_template_contacts.pt`) with MSA on and `atom_template_inject_mode both`
  passed on the command line (motif-screen-and-steer step 6); its config records the MSA-off de novo contact arm.
- What an atom template can and cannot do: `docs/conditioning.md` section 5.
- Builders: `scripts/conditioning/build_atom_template_donor.py` (`build` / `close` / `check`: superposed, trimmed
  donor CIF with by-name mappings, ribose-guarded closure of a graft) and
  `scripts/conditioning/build_conditioned_inputs.py --atom-template` (reference atoms of chosen residues, identity
  mappings).
- Live only where the head is trained: check the weight layout and magnitude (`input_embedder.atom_template_*`,
  first layer shape (128, 3T)), not key presence. Fleet members: not trained; never send them `atom_template_cif`.

## 8. Checkpoints

The weights live under `release_data/checkpoints/` (`scripts/fetch_weights.sh`, `docs/install.md`). Each file
carries its Nucleo config, with a copy beside it (`<stem>.nucleo_config.yaml`). How runner/predict_rna.py loads one:

1. It reads `<load_checkpoint_dir>/<model_name>.pt`; `--load_checkpoint_path` is ignored there. For a release file
   `model_name` is its stem (`nucleo_post_casp`, `PDB-1`, `contact`, ...) (SE-08).
2. It fills every flag the command line left unset from the checkpoint's embedded config, plus
   `--ckpt_config <profile>`.
3. It refuses an architecture key on the command line that contradicts the checkpoint config, and the load guard
   refuses a built ContactMapModule with no weights, unless `--override_ckpt_config true` (never on a production
   run). A release file must load with no missing or unexpected keys.

Confirm in the log (section 9): the `Checkpoint config:` line, `Nucleo Inference: model=...`, and
`Checkpoint load: missing=..., unexpected=...` with no unexplained key. `docs/checkpoints.md` has the training data
and the model card of each file.

### Nucleo CASP fleet: `fleet_specs/nucleo_casp_fleet.yaml` (workflow default: predict-and-select)

| member | file | use_template | rnaonly | notes |
|---|---|---|---|---|
| PDB-1 | `release_data/checkpoints/casp_fleet/PDB-1.pt` | no | no | the only template-free member |
| PDB-2 | `.../casp_fleet/PDB-2.pt` | yes | yes | |
| Distilled-1 | `.../casp_fleet/Distilled-1.pt` | yes | yes | |
| Distilled-2 | `.../casp_fleet/Distilled-2.pt` | yes | no | |
| Distilled-3 | `.../casp_fleet/Distilled-3.pt` | yes | no | |

- All five: `use_msa: true`, the Protenix v1.0.0 architecture pinned by each file's config, JohnTBM-format CSVs,
  `template_gate: none`, rank by pLDDT.
- Their configs set `enable_contact false`; the Distilled members run without chemmap conditioning.
- Recommended invocation (the spec header shows `openmm` for one-shot use):
  `python fleet_predict.py --fleet_spec fleet_specs/nucleo_casp_fleet.yaml --input_json <json> --seeds 101,102,103
  --n_sample 5 --top_n 5 --max_per_ckpt 1 --rank_by plddt --postprocess none`.

### Nucleo post-CASP: `fleet_specs/nucleo_post_casp.yaml` (option)

- `release_data/checkpoints/nucleo_post_casp.pt`: trained from the Protenix v1.0.0 weights on the default recipe
  (PDB entries plus the five distillation sets), then a confidence stage on the frozen trunk; `model_name:
  nucleo_post_casp`, runner `scripts/predict_with_chemmap.py` (also saves chemmap-head profiles), `--load_strict
  true`.
- MSA on, MMseqs templates through `template_gate: eval`, contacts through ContactMapModule (`use_contact: true`),
  atom templates off, `empty_returns_zero` true.
- Evaluated recipe: seeds 101..115 x 5 samples, `--max_per_ckpt 5`, complex input with single-atom ions and
  crystallisation aids dropped, rank by pLDDT.
- MMseqs CSVs for a new sequence: `scripts/templates/mmseqs_one.py` (section 10; needs a `build-db` WORK dir).
  Without one: the template-free spec `fleet_specs/nucleo_post_casp_tplfree.yaml`.
- Selection: PLAYBOOK SEL-08 (the open policy does not apply).
- With contacts from the input: `fleet_specs/nucleo_post_casp_contact.yaml`, the same checkpoint and flags with
  member id `latest_contact` (selector cell with one reserved slot, `select_picks.py --reserve-conditioned 1`).
- With curated template CSVs: `fleet_specs/nucleo_post_casp_curtpl.yaml`, the same checkpoint and flags with member
  id `nucleo_post_casp_curtpl` and `template_gate: none`, for `build_template_csv.py` CSVs (structure slots).

### Specialists (configs with contacts on: pass no `--ckpt_config` profile)

| use | file | spec |
|---|---|---|
| intra-chain contacts, de novo contact arm, atom templates, template-forward arm, ITT base | atom template and contacts specialist, `release_data/checkpoints/specialists/atom_template_contacts.pt` | `fleet_specs/atom_template_contacts_specialist_de_novo_contact_msaoff.yaml` (MSA off, `use_contact`; member id `itt_contact`, SE-34); `fleet_specs/atom_template_contacts_specialist_template_forward.yaml` (token templates, MSA on; member id `ITT_3dtoken`) |
| cross-chain docking contacts | contact specialist, `release_data/checkpoints/specialists/contact.pt` | `fleet_specs/contact_specialist_msaon.yaml` (MSA on) or `fleet_specs/contact_specialist_msaoff.yaml` |

- Both configs set `data.template.enable_contact true`, `data.template.enable_3D false` and
  `atom_template_inject_mode input`; the atom template and contacts specialist's config sets `use_msa` false, the
  contact specialist's MSA mode comes from its spec or the runner flag. Do not add
  `configs/ckpt_profiles/protenix_v1.yaml`: it is laid over the config and sets `enable_contact false`, so contacts
  are silently off on a direct runner/predict_rna.py run.
- Before relying on one, run a matched contacts-on / contacts-off smoke and confirm the contacts move the structure
  (PLAYBOOK LOC-04).
- ITT on the atom template and contacts specialist: `train_rna.py` takes only architecture keys from the init
  checkpoint and inherits the repo's training defaults, so pass the full ITT recipe: the launcher
  `tutorial/launchers/itt_train.sh` carries it, with inputs from `scripts/conditioning/build_itt_motif.py` (see also
  `docs/checkpoints.md`).
- Chemmap measurements cannot be supplied on the prediction path.

## 9. Log lines that prove conditioning reached the model

Expect one per seed x member; predict the numbers before reading them.

| channel | line |
|---|---|
| template CIF | `[Nucleo Inference] Template from <file>: N slot(s), M mapped tokens` (one total per CIF) |
| template CSV | `[Nucleo Inference] Multi-template CSV: chains=[...], max_slots=..., n_templates=N, slot_mask=...` |
| empty CSVs | `Multi-template CSV produced no valid slots ... Running unconditioned.` |
| CIF + CSV | `... using template_cif and ignoring template_csv_files` |
| contacts | `[Nucleo Inference] Contact map: N in-contact, M far-apart, from K pairs (X mapped, Y unmapped)` (Y must be 0) |
| atom template | `N atoms matched across M residue mappings` |
| MSA | `N_msa` per sample: 1 with `--use_msa False` (dummy MSA); a value near the a3m depth means the MSA reached it. What a query-only a3m prints is undocumented: check it once on a smoke |
| checkpoint | `Checkpoint config: ...` (not `carries no config`); `Checkpoint load: missing=..., unexpected=...` plus any "checkpoint weights not used" warning. `Dropped N shape-mismatched keys` prints only when N > 0 with `load_strict` False, so its presence is the alarm |

## 10. Scripts an agent calls

| script | what it does |
|---|---|
| `fleet_predict.py` | runs a fleet spec; per-member dirs, `fleet_top_N_by_<ranker>/manifest.tsv` (BASE); flags `--fleet_spec --input_json --seeds --n_sample --top_n --max_per_ckpt --rank_by --postprocess --postprocess_family (v1) --openmm_iter --allow_missing_protein_msa --timeout_per_ckpt_seconds` (default 21600) |
| `runner/predict_rna.py` | one checkpoint: `--input_json_path --dump_dir --load_checkpoint_dir --model_name --seeds --sample_diffusion.N_sample --use_msa --use_wandb False`; needs PYTHONPATH = repo; writes mmCIF and a PDB beside it (best effort, skipped in atlas mode) |
| `scripts/templates/mmseqs_one.py` | one-target MMseqs template search in the format Nucleo post-CASP was trained on: `--input <json\|fasta> --cutoff YYYY-MM-DD --db <build-db WORK> --out <new dir> [--max_templates 4 --blank_chains B --exclude PDB_CHAIN,PDB --threads --cif_cache]`. Keeps hits released strictly before the cutoff that pass the eval gate and are not in `--exclude` (curation; a chain id matches case-sensitively, a PDB id in any case; `excluded` column in `<L>.hits.tsv`, `n_excluded` in `summary.tsv`), drops coordinate-identical copies, deals the slot total across chains; writes `<L>.templates.csv.gz` keyed to the full input sequence (header-only for a blank chain), `<L>.hits.tsv`, `summary.tsv`, `conditioning.json`, `input_templates.json`. Needs `mmseqs` on PATH; `--db` comes from `scripts/templates/mmseqs_templates.py build-db`, and its PDB coverage is that build's snapshot |
| `scripts/templates/build_template_db.py` | `--work DIR`: builds the MMseqs template database from wwPDB / RCSB (sequences, release dates, structure files), resumable; runs `mmseqs_templates.py build-db` |
| `scripts/templates/mmseqs_templates.py` | `build-db` makes the MMseqs template database (WORK dir with `config.json`: `db_fasta`, `release_dates`, CIF dir) that `mmseqs_one.py --db` reads |
| `scripts/templates/build_template_csv.py` | `--input_json --chain L --out_dir [STRUCT[:CHAIN] \| CSV:K ...]`: one RNA chain's `<L>.templates.csv` from curated slots in the order given (PLAYBOOK TPL-11), at most 4; `STRUCT[:CHAIN]` (mmCIF or PDB, chain required for a multi-chain file) is aligned to the chain on its deposited sequence (unmodelled residues stay empty; template overhangs beyond the query cost nothing; v1.0.1 and older could mis-map a template chain longer than the query), `CSV:K` copies slot K of a CSV built for this exact chain; no slot writes the header-only blank file. Prints each structure slot's `identical` count (SCO-10). Writes no identity or `n_aligned` columns, so use it with `template_gate: none` only (SE-11) |
| `scripts/templates/build_multi_template.py` | `QUERY_SEQ OUT_CSV STRUCT[:CHAIN] ...` (no `--help`): one slot per homolog by the same alignment, keeps the best 4 by identical aligned bases, so it re-ranks; the query is used as typed (upper case, U) |
| `scripts/msa/rmsa_one.sh` | `[--dry-run] [--wait] [--cpus N] [--wall H:MM] NAME SEQ_OR_FASTA`: submits the rMSA job for one sequence (T to U, non-ACGU to N) to `$NUCLEO_CPU_QUEUE`; output `<NAME>.afa` in `$NUCLEO_RMSA_CACHE`. Exits 0 without submitting when the cache already holds NAME or a job `rmsa_NAME` is in flight; refuses a cached NAME with another sequence. Default wall 48 h |
| `scripts/msa/stage_msa.py` | `--afa FILE \| --name NAME` (cache lookup) `--seq SEQ \| --fasta F --out <dir>/<L>.a3m`: canonicalises (T to U, insert columns stripped, query-gap columns dropped, first row `>query`) and asserts the query equals the chain sequence; exit 1 writes nothing |
| `scripts/msa/protein_msa_one.sh` | `[--mode env\|all\|nofilter] SEQ_OR_FASTA OUT.a3m`: ColabFold-format protein a3m through `scripts/msa/fetch_protein_msa_batch.py`. **The sequence is sent to the public ColabFold MSA server** (needs network); first row `>query` + the sequence |
| `scripts/msa/mask_msa.py` | `--a3m --positions 5-8,12 --out`: gaps those query columns in every homolog row, query row kept (PLAYBOOK LOC-02) |
| `scripts/rna_predict_select/preflight_input.py` | `<input.json> [--msa-dir] [--tpl-dir] [--base-dir]`: per physical chain (section 2 lettering), the MSA query row and the template CSV resnames must equal the input sequence; a named or required file that is missing fails; ligands and ions are skipped; exit non-zero with a per-chain report |
| `scripts/rna_predict_select/build_pool.py` | `--run SPEC OUTPUT_DIR [--run ...] [--target T] [--seeds 101,102,103 --n-sample 5] --out pool.tsv`: one row per runner PDB in place (section 11); exits 1 on a missing member, an uneven seed x sample grid, a PDB without its summary JSON, a repeated pred_id, or a `fleet_top_*` pick missing from the pool; `member` and `pred_id` carry the selector's spelling of a known cell id (SE-34) |
| `scripts/rna_predict_select/score_pool.py` | `--spec --pool --out [--no-dssr --workers]`: one row per scored prediction, every pool column carried through; exits when `plddt` or a cell's ranker field is empty (SE-16) |
| `scripts/rna_predict_select/select_picks.py` | `--scored --out [--reproduce-base] --expert open\|interface-pde\|composite --gate TRUST\|SUSPECT --template-csv CHAIN=path [--protein-chains A --rna-chains B] [--reserve-conditioned N] [--top-n 5]`; exits when a ranker field is missing, or a reserved slot stays empty |
| `scripts/rna_predict_select/audit_function_critical.py` | `--spec --bundle [--glob --quiet]`: exit 0 all met (or `[]` with `function_critical_reason`), 1 on a miss, 2 on no models, an unknown check type, a missing key (with a message), `[]` without a reason, or a detector failure (DSSR missing or crashed: FATAL) |
| `scripts/rna_predict_select/site_proximity.py` | `model.pdb --pair NAME SET1 SET2` or `--pool pool.tsv ... --out`: minimum heavy-atom distance between two residue sets (PLAYBOOK SCO-04) |
| `scripts/rna_predict_select/unpaired_engagement.py` | `model.pdb --ss <dot-bracket> [--chains --extra --sasa-max 0.30]` or `--pool`: per unpaired nucleotide a tertiary pair, a non-neighbour stack and base rel. SASA; `n_dangling_exposed` is the SCO-03 count |
| `scripts/rna_predict_select/stack_faces.py` | `model.pdb --target <CCD \| CHAIN:RES> [--ring-atoms --shell --near]` or `--pool`: stack partner per face of a ligand or base (NA when DSSR does not annotate the target) |
| `scripts/rna_predict_select/count_ligand_interactions.py` | `<structures> \| --ids 1ABC,... \| --ids-file` `--ligand CODES --ring-atoms --edge-atoms [--rna-only] --out`: stacking and pairing counts per ligand over analogs (`--ids` reads `$NUCLEO_PDB_MMCIF_DIR`). The default edge set (every ligand N and O) includes ribose and phosphate oxygens: pass the purine set for nucleotide ligands |
| `scripts/rna_predict_select/ligand_pose_check.py` | `model.pdb --reference ref.cif --ligand <CCD \| CHAIN:RES> [--ref-ligand --pocket --pocket-radius --chain-map --moieties JSON]` or `--pool`: pocket C1' superposition, then ligand RMSD per moiety |
| `scripts/rna_predict_select/gates/interface_contacts.py` | `models... [--chains A,B --cutoff --clash]` or `--pool`: inter-chain heavy-atom contacts (strict `<` cutoff), closest approach, `centroid_dist` (PLAYBOOK GATE-04) |
| `scripts/rna_predict_select/gates/assembly_metrics.py` | `model.pdb --domain A:17-101 --domain ... [--contact --straight 0.90]` or `--pool`: Rg ratio, inter-domain contacts, longest straight run (GATE-05); no TM to a scaffold (use `benchmark/scoring`) |
| `scripts/rna_predict_select/gates/orphan_segments.py` | `model.pdb --segment A:104-115 [--cut 5 --flank 3]` or `--pool --template-csv A=csv`: orphan residues of untemplated segments (GATE-06) |
| `scripts/rna_predict_select/gates/linking_number.py` | `model.pdb --ring A:1-25 --ring B:1-25 [--arm B:40-60]` or `--pool`: Gauss linking number (GATE-08) |
| `scripts/rna_predict_select/gates/helix_architecture.py` | `models... [--max-helices]` or `--pool`: DSSR helix-stack count (GATE-11) |
| `scripts/conditioning/rnet_pk.py` | `<SEQ> [--gate-conf 0.5] [--out pairs.json]`: RibonanzaNet-SS; refuses non-ACGU after uppercase and T to U; prints `contact_pairs` (crossing pairs, chain A), `pk_conf`, `gate_pass` (PLAYBOOK ESC-04) |
| `scripts/conditioning/build_conditioned_inputs.py` | `--input-json --out [--reference --pairs TSV --ligand-pocket CCD --ligand-atoms --site --partner --shell 4 --max-pairs --weight --atom-template --atom-template-res --chain-map]`: input JSON with `contact_pairs` (atom names on ligand sides) and optionally an atom template; prints the expected Contact map log line |
| `scripts/conditioning/contact_satisfaction.py` | `--input-json STRUCT... [--pairs-json --chain-map --far-threshold 60 --out --per-pair]`: satisfied fraction at the training thresholds (12 A nucleotide, 10 A nucleotide-ligand) |
| `scripts/conditioning/build_atom_template_donor.py` | `build` / `close` / `check` (section 7) |
| `scripts/conditioning/build_itt_motif.py` | `--input-json --reference --motif A:20-30 --out [--ref-map --chain-map --ligand CCD --atom-template]`: `seq.csv` + `coords_motif.csv` for `itt_motif`; stops when a motif base differs from the reference. Train with `tutorial/launchers/itt_train.sh` |
| `runner/postprocess.py` | `recipe="openmm"` (the function default); strips non-RNA chains first (SE-18); the worker runs in the current interpreter (section 1) |
| `scripts/run_openmm_variant.py` | `--input-dir --input-glob (rank_*.pdb) --out-dir --model-family (v1) --openmm-iter --openmm-k --restrain-atoms CH:RES[:ATOM] --k-atoms (83680 kJ/mol/nm^2) --flat-radius --chirality-guard` (C3' only); writes `<out-dir>/<name>.openmm.pdb`; calls `runner.postprocess._run_openmm`, which runs the worker as a subprocess and skips the RNA-only strip, so chains are kept. No GAFF: for ligands use `holo_relax.py` |
| `runner/_postprocess_openmm_worker.py` | `--ribose-chirality-guard` (all four centres), `--restrain-pair A-B --k-pair` |
| `scripts/relax_qc/holo_relax.py` | `--input --output [--ligand RES --ccd F --smiles RES=SMILES --ligand-ref RES=pdb --k-backbone 10 --k-ligand 3 --max-iter 3000]`: whole-complex amber14 + GAFF relax, backbone restrained, bases free, ligand tethered; rebuilds residue 1's P/OP1/OP2. Run in the activated `$NUCLEO_OPENMM_ENV` (PLAYBOOK RLX-03) |
| `scripts/relax_qc/bundle_qc.py` | `<files\|dirs> [--glob] --out qc.tsv [--ligand --clashscore-max 30 --p5-min 3.0 --planarity-max 0.10 --ligand-max 0]`: OST, Phenix clashscore, four-centre ribose chirality, 5'-phosphate clearance, full-base planarity (warning), ligand-site clashes, each localised; exit 1 on any failing model (QC-01 to QC-03, QC-06) |
| `scripts/relax_qc/ligand_site_clash.py` | `MODEL... [--ligand --min-overlap 0.4 --polar-min-dist 2.2 --out]`: ligand-polymer overlaps; a polar N/O pair (a possible hydrogen bond) counts only below 2.2 A, and residues joined by a covalent link record are skipped (QC-03) |
| `scripts/relax_qc/arbitrate_relax.py` | `--raw DIR --relaxed DIR [DIR ...] --out [--glob --ligand --clashscore-max --p5-min --min-drift 0.01 --max-drift 1.0]`: per rank the lowest-clashscore candidate that passes every bundle_qc check and the C1' drift window; exit 1 when a rank has none (RLX-07) |
| `scripts/restore_pdb_atoms_and_bfactors.py` | `--refined --original --out [--drop-5p]`: original record order, refined coordinates, B-factors by (chain, resnum, icode, atom); re-injects missing ATOM / HETATM with original coordinates, keeps refined-only atoms, passes TER / MODEL / ENDMDL / END / CONECT through, checks record counts; `--drop-5p` leaves out residue 1's 5'-phosphate (SE-21) |
| `scripts/rebuild_5p_phosphate.py` | import `rebuild_phosphate()`: NeRF onto the relaxed C4'-C5'-O5' frame + clash sweep (CLI is a self-test) |
| `scripts/casp/casp_build.py` | `--target --inputs r1..r5 [--raw r1..r5] --chain-map SRC:LABEL,... --method-file --output`: CASP TS file; refuses a map that breaks the target-type chain rule; with `--raw`, raw pLDDT B-factors and residue 1's P/OP1/OP2 rebuilt; AUTHOR from `CASP_AUTHOR` or stdin only (PLAYBOOK CASP-01 to CASP-03) |
| `scripts/casp/casp_add_ligand.py` | `--ts --ligand-code --ligand-id l01 --sources s1..s5\|none [--raw ...] [--chain] --out`: ligand HETATM after the polymer, prime-free names, raw pLDDT by atom name (CASP-05) |
| `scripts/casp/validate_ensemble_submission.py` | `<dir>/<target> --target [--template --tarball --min-models 10 --max-models 100]`: ensemble files, `confidence.txt`, tarball, residue 1 = P/OP1/OP2 (CASP-03) |
| `scripts/casp_format_check.py` | `<sub> --template <official> [--accepted <ok>]`: exit 0 pass, 1 fail; target-type chain rule and ligand-chain rule (SE-27) |
| `scripts/verify_cxc.py` | ChimeraX scene checks (vocabulary, paths, specs, hide-models, legend, frame, distances `--max-distance 3.5`) |
| `scripts/review/build_expert_brief.py` | `brief.md -o brief.html [--models ... --labels ...] [--scores TSV --score-cols ...] [--pdf out.pdf]`: one self-contained HTML, figures as base64 PNG/JPEG, `plot:confidence` / `plot:scores`, no `<script>`; fails on an unfilled placeholder or a remote image; PDF only with `$NUCLEO_HTMLPDF_ENV` (REV-06) |
| `python -m scoring.score pair --model M --reference GT` (in `benchmark/`) | the scoring authority |

Expert brief template: `agentic/templates/expert_brief_TEMPLATE.md` (PLAYBOOK REV-06).

## 11. Scorer spec and pool table

`scorer_spec.json` (`scripts/rna_predict_select/scorer_spec.schema.md`):

- Top level: `target`, `sequence`, `ligand` (`{resname, ring_atoms, amide_atoms}`), `diversity_tm`, `clauses`,
  `function_critical`.
- Clause: `name`, `type` (`pairs`, `a_minor`, `multiplet`, `stacking`, `ligand_pocket`, `ligand_sandwich`), `kind`
  (`gate`, `rank`, `flag`), `positions` (1-based; on a structure with several RNA chains write each as
  `[chain, resid]`, a bare resid raises), `weight`, `threshold` (default = all positions), `coplanar`.
- `function_critical` entry: `id`, `requirement` and `check` are required (a missing one exits 2 with a message);
  `evidence` and `min_models` (default all) are optional. `check` types: `atom_pairs`, `partner_contact`,
  `dssr_pair`. A target with none writes `"function_critical": []` plus `"function_critical_reason"`; the audit
  prints the reason and exits 0 (without a reason it exits 2). `scorer_spec.schema.md` does not document
  `function_critical_reason` or the `[chain, resid]` form yet.
- Brief-only advisory fields (read by no code): `target_class`, `msa_advice`, `template_advice`,
  `candidate_template_pdbs`, `family_search_terms`.
- No clause type exists for site proximity, unpaired engagement, orphan segments, linking number or helix
  architecture: run the standalone scripts (section 10) on the pool and filter the scored table by their TSVs.

`pool.tsv` (tab-separated, built by `scripts/rna_predict_select/build_pool.py`): `pred_id target msa member seed
sample tpl tpl_fed`, then every summary-JSON field (`plddt ptm iptm gpde ranking_score ...`, per-chain arrays as
JSON strings), then `pdb_path summary_path`.

- `pdb_path` is the runner's own `.pdb` beside its `.cif`, left in place: selection reads confidence from the
  summary JSON beside it (`_sample_` -> `_summary_confidence_sample_`, `.pdb` -> `.json`) and falls back to the
  row's own column when the JSON is absent. Convert with a structure library (gemmi) only where no PDB was written.
- `tpl` is the spec's `use_template`; `tpl_fed` says whether the member's input actually carried templates
  (fleet_predict turns templates off when every CSV is blank).
- `member` is the spec id in the selector's spelling of a known cell id (`itt_contact` -> `ITT_contact`, SE-34); a
  trailing `_msaon` / `_msaoff` is stripped to give the cell. Output paths keep the spec id.
- Scored output columns: `pred_id target msa member seed sample valid gate_pass composite plddt plddt_bfac breaks
  missing`, then every other pool column, then `cl_<name> cl_<name>_d pdb_path`.
- Detectors parse fixed-column PDB; RNA residues are A/C/G/U only; residues are keyed by resid on a one-RNA-chain
  structure and by (chain, resid) on a multi-chain one.

Selection internals (`scripts/rna_predict_select/selection.py`):

- The open policy = `open_top5`. Assembly gate first: each chain within 5 A heavy-atom of another, nucleic residues
  only, unreadable files kept, and if every structure fails, the whole pool is used. Then, with `--gate TRUST` and
  `--template-csv`, 3 confidence picks plus 2 obedience picks from template-fed members; without, one-per-member pLDDT
  top 5. The template-fed members that matter for the fleet are Distilled-3, Distilled-2, Distilled-1 and PDB-2; the
  other names in `OPEN_TPL_MEMBERS` are other cells and inert for fleet pools.
- Obedience = chain-length-weighted USalign C1' TM of each extracted chain to its fed template,
  template-normalised.
- Fewer than `--top-n` picks are backfilled round-robin across cells from assembly-gated rows. Under the open policy and
  interface-pde each cell is ranked by pLDDT; under the other policies by the cell's own `RANKBY` field (pTM for
  PDB-2) in that field's direction, pLDDT breaking ties.
- `--expert interface-pde --protein-chains A --rna-chains B`: per member the lowest `chain_pair_gpde[protein][rna]`,
  members ordered as the open policy does (PLAYBOOK SEL-06); structures without the field are left out and counted.
- `--reserve-conditioned N` replaces the open policy: N slots for the lowest-gPDE `ITT_contact` rows, the
  rest the global pLDDT top after the assembly gate, no per-member cap, no obedience picks; `rationale.md` names it
  as the reserve rule, and the run exits non-zero if a reserved slot stays empty. Without the flag, `ITT_contact`
  rows are dropped under every policy and the count is logged.
- `--expert composite` (an older policy the skills do not use) is the only path that reads `gate_pass` and the diversity hedge (SE-17).

## 12. Confidence fields

Per-sample summary JSON: `plddt`, `ptm`, `iptm`, `gpde`, `ranking_score`, `has_clash`, `disorder`, `num_recycles`,
and per-chain arrays `chain_plddt`, `chain_pair_plddt`, `chain_ptm`, `chain_iptm`, `chain_pair_iptm`,
`chain_pair_iptm_global`, `chain_gpde`, `chain_pair_gpde` (convert arrays to lists; do not call float() on them).

- `ranking_score = 0.8 ipTM + 0.2 pTM + 0.5 disorder (always 0) - 100 has_clash`; ipTM is 0 for one chain
  (PLAYBOOK SEL-03).
- `has_clash`: AF3 inter-chain polymer flag only; ligands and intra-chain clashes ignored (PLAYBOOK QC-05).
- `chain_pair_plddt` is a union-mask mean with no interface term. `chain_pair_gpde[protein][rna]` is the interface
  channel; compare only within one cell and one conditioning mode. gPDE: lower is better (PLAYBOOK SEL-06).
- Check a head is live (n_unique / n >= 0.5 per target and cell; weight magnitude) before ranking by it.

## 13. Research and template search protocol

Route by what research found (PLAYBOOK RES-19):

| outcome | action |
|---|---|
| legal pre-cutoff structure of the same molecule | chain is TRUST; feed it as a template |
| exact or motif molecule, no legal structure | author pocket and SS clauses from the paper; use them as contact candidates |
| embargoed or unpublished de novo design | SS conditioning (de novo contact arm if it triggers); no template hunt |

Template candidates by mode (PLAYBOOK GEN-00, TPL-01):

- **Reproduction mode**: per target, the staged JohnTBM CSVs (one per RNA chain, `<L>.templates.csv`; for the
  evaluation targets `$NUCLEO_DATA_ROOT/templates_johntbm/`) and the staged MMseqs CSVs with their hit tables
  (`<L>.templates.csv.gz`, `<L>.hits.tsv`). The JohnTBM CSVs are the output of an automated sequence-similarity search
  over the PDB, made with each target's cutoff; the search tool itself is not part of this release. A JohnTBM CSV
  carries per slot `similarity_k` and, where the search recorded it, `template_id_k`; without `template_id_k` its
  slots cannot be dated or curated (PLAYBOOK TPL-20).
- **New-target mode**: `scripts/templates/mmseqs_one.py` on `$NUCLEO_MMSEQS_TEMPLATE_DB` with the target's cutoff, the
  prongs below, and any template CSV the user supplies (it must be keyed to the exact input sequence, section 4).

Template search prongs (PLAYBOOK TPL-02):

- **Sequence.** The JohnTBM candidates (reproduction mode) and `scripts/templates/mmseqs_one.py`, whose
  `<L>.hits.tsv` lists every extracted hit with release date, identity and coverage, so read it as a candidate list
  too. For the near-identity check, align the query to every chain of the MMseqs database's sequence FASTA
  (`db_fasta` in `$NUCLEO_MMSEQS_TEMPLATE_DB/config.json`; release dates in its `release_dates` file) in a per-run
  script, scoring `ident_norm` = identical aligned bases / max(query, template length), and compare the top score
  with a shuffle null (the same search on shuffled copies of the query). Judge by margin = top - null: > 0.15 real;
  0.05-0.15 weak, keep only with title support; < 0.05 noise. A query of length q can never score above q/t against
  a template of length t, so for any candidate much longer than the query compute q/t yourself; if it is below the
  null the prong could not have seen it. The prong is blind to chimeras, homologs longer than the query, fragments
  of a larger chain and circular permutations. "noise" means no near-identity evidence, never no homolog. Chains
  under 15 nt get no sequence prong.
- **Title.** Search PDB entry titles on the web for the family term and the design or molecule name, entries
  released before `leakage_cutoff` only. Read the whole hit set, not the first page. Verify the molecule and the RNA
  chain of each hit (PLAYBOOK TPL-05).
- **Direct scan.** Regex-scan the database's chain sequences (`db_fasta`) for a conserved core of the family or a
  distinctive 14-21 nt stretch of the query. Locate every exact match: shared vector, tag, linker or
  crystallization-scaffold sequence is agreement, not homology. Record what you scanned for.
- **Length band.** For a large family, also enumerate database chains by length band; for very short queries this
  is the only closure method.
- The MMseqs database reaches as far as its build's snapshot (the date in your database's `build_info.json`; the
  benchmark cells' build reached 2026-09-30). Newer legal entries come only from the literature and web search;
  date-gate every hit yourself (PLAYBOOK TPL-03).

Two rules of the template-search eval protocol do not carry over to this workflow: a SUSPECT chain gets no template
(PLAYBOOK TPL-08), and the 4-template cap is a total across chains, not per chain (TPL-11, SE-01).

Comparative (CRW) secondary structure for conserved families (PLAYBOOK RES-10), as a per-run script:

1. Get the family's per-molecule bpseq / ct files from the Comparative RNA Web site; if the family ZIP cannot be
   fetched, ask the user to download it.
2. Find the target's own entry (indexed by organism and insertion site) or its closest family member.
3. Parse the bpseq (`pos base pair`, 0 = unpaired), align the CRW sequence to the target (local or global), and
   transfer the pairs to target numbering; write `pairs.tsv` with the identity and span of the alignment and a
   `canonical` column (Watson-Crick or G-U in the target's bases).
4. Cross-check CRW's subgroup label against the current comparative literature; legacy labels can be superseded.

## 14. MSA how-to

rMSA (PLAYBOOK MSA-01):

1. Cache first, then submit: `scripts/msa/rmsa_one.sh NAME <seq or fasta>` exits 0 without submitting when
   `$NUCLEO_RMSA_CACHE` already holds a finished MSA for NAME or a job `rmsa_NAME` is in flight, and otherwise
   submits `$NUCLEO_RMSA_JOB` (16 CPUs, 32 above 1000 nt; `--dry-run` prints the bsub line). Confirm the job reaches
   STAT RUN (not an instant EXIT). Output: `<NAME>.afa` in the cache. Runtime: hours, even for a short chain (a 73 nt
   test was still running at a 2 h limit); keep the 48 h default wall.
2. Canonicalise and stage (PLAYBOOK MSA-02): `scripts/msa/stage_msa.py --name NAME --seq SEQ --out
   <dir>/<L>.a3m` (or `--afa FILE`). It converts T to U, strips insert columns so every row has the query length,
   writes `>query` first and refuses a query that differs from the chain sequence. Stage one file per physical
   chain (section 3) and round-trip it through the parser.

Protein chains (PLAYBOOK MSA-04, MSA-06): a ColabFold-format a3m on `unpairedMsaPath`, from
`scripts/msa/protein_msa_one.sh SEQ <dir>/<L>.a3m`, which sends the sequence to the public ColabFold MSA server.
The rest of `scripts/msa/` is the training-data pipeline, not per-target runs.

## 15. Sharp edges

- **SE-01** `max_templates` / `template_max_slots` (4) is a total across chains, interleaved; not per chain
  (PLAYBOOK TPL-11).
- **SE-02** Template CSV rows are keyed by the integer after the last `_` in `ID`; the `resid` column is ignored.
- **SE-03** A protein chain without an MSA stops fleet_predict (exit 2, before any checkpoint) only when some member
  has `use_msa` and is not rnaonly, and stops predict_rna (sample error) only with `--use_msa True`; MSA-off arms run
  without a protein MSA and give no warning. `--allow_missing_protein_msa True` skips the check. The fleet attaches
  RNA MSAs only (PLAYBOOK MSA-04).
- **SE-04** `--inference_dropout True` is refused unless `NUCLEO_ALLOW_INFERENCE_DROPOUT=1`; it is real dropout
  (PLAYBOOK POOL-09).
- **SE-05** If `enable_3D` is False while `enable_2D`, `enable_1D` or `enable_contact` is on, then the template
  embedder runs on empty input, and with `empty_returns_zero false` it doubles the pair representation (z += z, one
  warning). For a config-less checkpoint fleet_predict passes `enable_1D` / `enable_2D` False, avoiding this; a
  checkpoint with a config keeps its own values (`nucleo_post_casp_tplfree` keeps `enable_1D/2D` true and relies on
  `empty_returns_zero true`). Therefore: on a direct predict_rna.py run of a template-free arm, set all four False
  or confirm `empty_returns_zero true` in the checkpoint config. The warning text says this.
- **SE-06** fleet_predict's `--seeds` default is 101,202,303; the measured budget uses 101,102,103 (PLAYBOOK
  POOL-02).
- **SE-07** predict_rna.py catches every per-sample exception into `<dump_dir>/ERR/<sample>.txt` (dataloader failure:
  `ERR/error.txt`) and exits 0; fleet_predict logs a failed member and continues. Count structures.
- **SE-08** `--model_name` selects the file name; a release file's embedded config pins its architecture. A
  checkpoint without a config (a fine-tune step saved by `train_rna.py`) loads under the repo defaults unless its
  base's `<stem>.nucleo_config.yaml` sits beside it under the same stem.
- **SE-09** A config-less legacy checkpoint is refused by the load guard under the repo defaults unless given
  `--ckpt_config configs/ckpt_profiles/protenix_v1.yaml`. The release files carry their configs; giving the
  specialists that profile turns contacts off.
- **SE-10** fleet_predict.py, per member. Config-less checkpoint: it passes `enable_contact` from the spec's
  `use_contact` (False when unset) and always passes `enable_1D` / `enable_2D` False, even when the spec sets
  `use_contact`. Checkpoint with a config: it passes only the spec values that are set (they override the config)
  and leaves the rest to the config.
- **SE-11** `template_gate: eval` passes no slot from a JohnTBM, agent or decoy CSV (one warning). On the predict path
  `data.template.template_min_similarity` is not read.
- **SE-12** `template_cif` beats `template_csv_files` with only a warning; fleet_predict also skips CSV discovery.
- **SE-13** Token templates anchor on atoms named C1' only; zeros are valid coordinates; only CIF model 1 is read.
- **SE-14** All-blank CSVs make fleet_predict run every member template-off, so a blank-template control must go
  through predict_rna.py with `--data.template.enable_3D True` (PLAYBOOK TPL-18).
- **SE-15** preflight_input.py checks sequence identity of the MSA query row and the template
  resnames per physical chain, and fails on a named or required file that is missing; it does not check MSA depth
  or template content, so a query-only a3m or a header-only CSV passes.
- **SE-16** score_pool.py drops (does not NA) a structure with < 5 RNA residues and prints the count; `run_dssr`
  returns '' on a missing binary, crash or timeout and the detectors fall back to geometry silently (`--no-dssr` to
  do it on purpose).
- **SE-17** The open policy ignores `gate_pass`; filter the scored table yourself (PLAYBOOK GATE-02).
- **SE-18** Default relax (`runner/postprocess.py`, `fleet_predict --postprocess openmm`) strips every non-RNA chain
  and soft-falls back to the raw input on OpenMM failure (status `openmm_failed`).
- **SE-19** OpenMM iteration default (`runner/postprocess.py`): 100 (family v1 / auto); fleet_predict's
  `--postprocess_family` defaults to v1. Pass 20 for <= ~50 nt (PLAYBOOK RLX-02).
- **SE-20** `--chirality-guard` covers C3' only; the four-centre guard is only in the worker. (amber14 has no sugar
  improper: a force-field fact, not checkable in repo code.)
- **SE-21** restore_pdb_atoms_and_bfactors.py re-injects atoms missing from the refined file with raw coordinates
  (pass `--drop-5p` outside CASP; for a CASP file use `casp_build.py --raw`, which rebuilds the phosphate). It keeps
  HETATM records and passes TER /
  MODEL / ENDMDL / END / CONECT through as the ORIGINAL has them; Nucleo prediction PDBs carry no TER, so none is
  written. The RNA-only relax fails on a file that still has its ligand: strip HETATM before it, or
  use holo_relax.py.
- **SE-22** OST `GetBadBonds` / `GetBadAngles` / `GetClashes`: pass data arguments by keyword or not at all; a
  positional link-data argument lands in `stereo_data`. OST skips non-CCD ligands.
- **SE-23** `benchmark/scoring` keeps RNA only (protein, ligands, ions stripped) and has no protein-RNA interface
  metric: use `ost compare-structures` with `--ics --ips` on the full complex for that. Never pass `-rna`,
  `--residue-number-alignment` or `--chem-map-seqid-thresh 0`. Its C1' TM reads +0.002 to +0.027 above CASP's C3' TM.
- **SE-24** USalign without chain extraction scores only the first chain; score through benchmark/scoring.
- **SE-25** The reference must be the biological assembly, not the asymmetric unit; benchmark/scoring uses what it
  is given.
- **SE-26** Gemmi `superpose_positions(A, B).transform` maps B onto A; strip only double quotes from CIF atom names.
  (Gemmi behaviour, not checkable in repo code.)
- **SE-27** casp_format_check.py treats a chain of HETATM records only as a ligand chain. On R / M / A targets its
  label must be numeric (casp_add_ligand's default, the next free numeric label, was accepted by CASP on one M
  target; an alphabetic label is untested and fails); T / H targets keep the all-alphabetic rule for it. On every
  target its resname must be the CASP id (`l` + two digits) and its atom names unique and prime-free; a chain mixing
  ATOM and HETATM fails. Ligand atoms skip the template and `--accepted` checks, so an apo accepted file serves a holo
  file, and a renamed ligand atom is not caught. It does not check the ligand id against the target page, ligand
  atom counts or ligand B-factors. It diffs `--accepted` on model 1 only, passes up to 6 models, and does not check
  occupancy, duplicate residues, header order, METHOD width or modified-nucleotide resnames; a self-template makes
  its atom-set check vacuous.
- **SE-28** `use_wandb` defaults to True on direct runner calls; fleet_predict passes False.
- **SE-29** An eval-only `train_rna.py` run needs `warmup_steps > 0` (the scheduler divides by it).
- **SE-30** Scheduler: `bsub -env` splits on commas (export and use `-env "all"`); never `eval` a bsub line; never
  edit a runner while its jobs pend; `find` in `set -euo pipefail` loops needs `|| true`; write TSVs with
  `lineterminator='\n'`; give walltime in minutes or H:MM; check exit status per job.
- **SE-31** A large target (> ~8.5k tokens or > ~30k atoms) can run out of memory; 3-4.5k tokens can hit the 6 h
  member timeout. Inputs well above 2,048 tokens are outside the training distribution.
- **SE-32** Keep one GPU type per comparison (POOL-08); same-host reruns are not bit-exact. A new GPU type: check
  pLDDT is not NaN on one sample first.
- **SE-33** Never name a module `select.py` next to runnable scripts (it shadows stdlib `select`). Run DSSR in its own
  temporary directory per call.
- **SE-34** The selector recognises contact-conditioned rows only by the cell name `ITT_contact` exactly. The spec
  `fleet_specs/atom_template_contacts_specialist_de_novo_contact_msaoff.yaml` has member id `itt_contact`;
  build_pool.py writes it as `ITT_contact`
  (`selection.canonical_member`), and select_picks.py reads an older pool's `itt_contact` as `ITT_contact` with
  a warning (only `member` is rewritten, `pred_id` keeps the old spelling). score_pool.py does not rewrite ids, so
  on an older pool it checks those rows for pLDDT only (PLAYBOOK ESC-04).
- **SE-35** The relax worker runs in the current interpreter (`sys.executable`), so the inference env must carry
  OpenMM; `NUCLEO_OPENMM_ENV` is only for `scripts/relax_qc/holo_relax.py`.
- **SE-36** predict_rna.py writes a `.pdb` beside every `.cif` (`runner/dumper.py:232-242`), so a pool rarely needs a
  conversion; point `pdb_path` at it (section 11).
- **SE-37** A JohnTBM CSV's slots are gap-filled, smoothed and noised (noise scale max(0.05, 0.8 - similarity)),
  and the search wrote five slots where the loader uses at most four in total (it skips blank slots, SE-01). Do not
  trim the staged CSVs; change slots only with `build_template_csv.py` (PLAYBOOK TPL-11).

## 16. Tool status

Every tool a PLAYBOOK "(tool: ...)" tag or a skill names, with its path and state. "Shipped" = in this release and
covered by its tests or a recorded run; tools marked "not shipped" are replaced by a per-run script or a procedure.

| tool | rule | path | status |
|---|---|---|---|
| one-target MMseqs template search | TPL-01 | `scripts/templates/mmseqs_one.py` (database: `scripts/templates/mmseqs_templates.py build-db`) | shipped |
| JohnTBM template search | TPL-02, TPL-20 | none | not shipped; its CSVs for the evaluation targets ship (section 13) |
| title search and near-identity prong | TPL-02 | none | not shipped; web title search and a per-run script over the MMseqs database (section 13) |
| curated per-chain CSV | TPL-11, TPL-12 | `scripts/templates/build_template_csv.py` (slots in the given order) | shipped; `template_gate: none` only |
| multi-slot CSV builder | TPL-11 | `scripts/templates/build_multi_template.py` (ranked by identity) | shipped |
| pool builder | POOL-07 | `scripts/rna_predict_select/build_pool.py` | shipped |
| interface-PDE ranker | SEL-06 | `scripts/rna_predict_select/select_picks.py --expert interface-pde` | shipped |
| RNet-SS pseudoknot contacts | ESC-04 | `scripts/conditioning/rnet_pk.py` | shipped; weights from `NUCLEO_RNET_WEIGHTS` |
| CRW secondary structure transfer | RES-10 | none | not shipped; per-run script (section 13) |
| per-target rMSA job | MSA-01 | `scripts/msa/rmsa_one.sh` | shipped; tested as a dry run only, its one real test (73 nt) did not finish within a 2 h limit |
| rMSA staging | MSA-02, MSA-03 | `scripts/msa/stage_msa.py` | shipped |
| protein MSA job | MSA-04 | `scripts/msa/protein_msa_one.sh` | shipped (public ColabFold server) |
| MSA column masking | LOC-02 | `scripts/msa/mask_msa.py` | shipped |
| unpaired engagement | SCO-03 | `scripts/rna_predict_select/unpaired_engagement.py` | shipped |
| site proximity | SCO-04 | `scripts/rna_predict_select/site_proximity.py` | shipped |
| interface contacts | GATE-04 | `scripts/rna_predict_select/gates/interface_contacts.py` | shipped |
| assembly metrics | GATE-05 | `scripts/rna_predict_select/gates/assembly_metrics.py` | shipped; no TM to a scaffold |
| orphan segments | GATE-06 | `scripts/rna_predict_select/gates/orphan_segments.py` | shipped |
| linking number | GATE-08 | `scripts/rna_predict_select/gates/linking_number.py` | shipped |
| helix architecture | GATE-11 | `scripts/rna_predict_select/gates/helix_architecture.py` | shipped |
| holo relax | RLX-03 | `scripts/relax_qc/holo_relax.py` | shipped; runs in `$NUCLEO_OPENMM_ENV` |
| raw-vs-relaxed arbitration | RLX-07 | `scripts/relax_qc/arbitrate_relax.py` | shipped |
| bundle QC | QC-01, QC-02 | `scripts/relax_qc/bundle_qc.py` | shipped |
| ligand-site clash | QC-03 | `scripts/relax_qc/ligand_site_clash.py` | shipped |
| expert brief builder | REV-06 | `scripts/review/build_expert_brief.py` | shipped |
| CASP file builder | CASP-01 | `scripts/casp/casp_build.py` | shipped |
| CASP ligand records | CASP-05 | `scripts/casp/casp_add_ligand.py` | shipped |
| ensemble submission check | CASP-03 | `scripts/casp/validate_ensemble_submission.py` | shipped |
| CASP format check | CASP-04 | `scripts/casp_format_check.py` | shipped |
| ligand interaction counts | motif-screen-and-steer 1 | `scripts/rna_predict_select/count_ligand_interactions.py` | shipped |
| stack faces | motif-screen-and-steer 2 | `scripts/rna_predict_select/stack_faces.py` | shipped |
| ligand pose check | motif-screen-and-steer 2 | `scripts/rna_predict_select/ligand_pose_check.py` | shipped |
| conditioned inputs | motif-screen-and-steer 5 | `scripts/conditioning/build_conditioned_inputs.py` | shipped |
| contact satisfaction | motif-screen-and-steer 5 | `scripts/conditioning/contact_satisfaction.py` | shipped |
| atom-template donor | motif-screen-and-steer 6 | `scripts/conditioning/build_atom_template_donor.py` | shipped |
| ITT motif inputs and launcher | motif-screen-and-steer 7 | `scripts/conditioning/build_itt_motif.py`, `tutorial/launchers/itt_train.sh` | shipped |
| specialist specs | ESC-04, LOC-02, POOL-13 | `fleet_specs/atom_template_contacts_specialist_{de_novo_contact_msaoff,template_forward}.yaml`, `fleet_specs/contact_specialist_msa{on,off}.yaml` | shipped |

Still missing: a clause-scorer example on a public target.
