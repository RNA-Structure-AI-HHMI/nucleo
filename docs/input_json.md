# Input JSON

The input to `runner/predict_rna.py` and `fleet_predict.py`. How to run them: [inference.md](inference.md). Which
checkpoint follows which conditioning input: [checkpoints.md](checkpoints.md) and [conditioning.md](conditioning.md).

The format is Protenix's (close to AlphaFold Server's) plus a Nucleo `conditioning` block. The parsers are
`nucleo/data/inference/json_parser.py` (entities), `nucleo/data/msa/msa_featurizer.py` (MSAs) and
`nucleo/data/conditioning/` (`conditioning`).

## 1. Top level

A list of targets. `predict_rna.py` predicts every target in the list; `fleet_predict.py` takes one target per file
(it adds MSAs and templates to the first only).

```json
[
  {
    "name": "my_target",
    "sequences": [ ... ],
    "covalent_bonds": [ ... ],
    "conditioning": { ... }
  }
]
```

| Key | Type | Required | Meaning |
|---|---|---|---|
| `name` | string | yes | the output directory (`<dump_dir>/<name>/`) and the error file name (below). Must be unique within the list |
| `sequences` | list of entity dicts | yes | chains, ligands, ions (section 3) |
| `covalent_bonds` | list | no | bonds between entities (section 5) |
| `conditioning` | dict | no | templates, contacts, secondary structure, atom templates (sections 6-10); read from the target's own dict |
| `constraint` | dict | no | Protenix `contact` / `pocket` constraints. Parsed, but the Nucleo checkpoints have their constraint embedders off, so it has no effect. Use `conditioning.contact_pairs` |

**Errors skip one target.** Every error raised while a target is featurized or predicted (an unknown letter, an MSA
of the wrong length, a protein without an MSA, a bad `secondary_structure` or `template_slot_groups`) is caught:
`predict_rna.py` writes the traceback to `<dump_dir>/ERR/<name>.txt` and goes on with the next target. After a
multi-target run, a target with no output folder has its reason there. Below, "raises" means this.

## 2. Chains and numbering

Every conditioning key refers to chains and residues by these rules:

- **Chain letters** are given in the order of `sequences`, one per physical copy: A, B, C, ... An entry with
  `"count": 2` takes two letters. Ligand and ion entries take letters too. Example: protein, RNA, ligand = A, B, C.
- **Beyond 26 chains** the conditioning key for chain index 26 is `"chain_26"`, not `"AA"` (the output CIF still
  writes `AA`).
- **Residue numbers** start at 1 in each chain and follow the sequence string.
- **One token per residue** only for the standard residues: A C G U N (RNA), DA DG DC DT DN (DNA) and the 20 amino
  acids plus UNK. Everything else is tokenized one heavy atom per token: ligands, RNA `I`, DNA `U` and `I`, and every
  `modifications` residue. Section 9 (contacts), section 7 (CSV templates) and `custom_distogram_npz` depend on this.
- **Ligands:** a single-CCD, SMILES or FILE ligand is residue 1; a multi-CCD ligand (`CCD_NAG_BMA`) numbers its
  components 1, 2, ...
- **Entity numbers** (`covalent_bonds`, `constraint`) count `sequences` entries from 1; copies count from 1.
- **Identical polymer chains** (a protein, RNA or DNA entry with `"count": N`): for a checkpoint with
  `data.split_identical_entities` true, such as Nucleo post-CASP, they are predicted as N separate entities, the same
  as N entries of count 1. For the CASP fleet members and the specialists (false) they are one entity of N copies.
  This is set per checkpoint; see [inference.md](inference.md), section 2. Your numbering above stays valid either way:
  the runner renumbers `covalent_bonds` and `constraint` itself. Ligands and ions keep `count` as copies of one entity.

## 3. Entities

Each `sequences` element is a dict with exactly one of these keys. `count` is required on every entity. The block
below lists one entity per line as fragments; each goes into a `sequences` list, separated by commas.

| Entity | Keys | Allowed letters / values |
|---|---|---|
| `rnaSequence` | `sequence`, `count`, `modifications`, `unpairedMsaPath`, `unpairedMsa` | A C G U, N or X (unknown), I. Upper case only |
| `dnaSequence` | `sequence`, `count`, `modifications` | A C G T, N or X, I, U |
| `proteinChain` | `sequence`, `count`, `modifications`, `unpairedMsaPath`, `pairedMsaPath`, `unpairedMsa`, `pairedMsa`, `msa` | the 20 standard amino acids, X |
| `ligand` | `ligand`, `count` | `CCD_<code>`, `CCD_<code>_<code>...`, a SMILES string, or `FILE_<path>` (PDB, SDF, MOL, MOL2 with 3D coordinates) |
| `ion` | `ion`, `count` | a CCD code without the `CCD_` prefix (`MG`, `NA`) |

A letter outside these sets (a T in an RNA sequence, a lower-case letter) raises a `KeyError`.

```
{"rnaSequence":  {"sequence": "GGAGUCGCAAGAGACUCC", "count": 1, "unpairedMsaPath": "/abs/A.a3m"}}
{"dnaSequence":  {"sequence": "GATTACA", "count": 1}}
{"proteinChain": {"sequence": "GSHMNPASLYRIDLF", "count": 1, "unpairedMsaPath": "/abs/prot.a3m"}}
{"ligand":       {"ligand": "CCD_GTP", "count": 1}}
{"ligand":       {"ligand": "FILE_/abs/lig.sdf", "count": 1}}
{"ligand":       {"ligand": "Nc1ncnc2c1ncn2C1OC(CO)C(O)C1O", "count": 1}}
{"ion":          {"ion": "MG", "count": 2}}
```

**Modified residues.** Polymer positions count from 1; the type is a CCD code with the `CCD_` prefix.

```
{"rnaSequence":  {"sequence": "GUAC", "count": 1,
                  "modifications": [{"modificationType": "CCD_2MG", "basePosition": 1}]}}
{"proteinChain": {"sequence": "PREACHINGS", "count": 1,
                  "modifications": [{"ptmType": "CCD_HY3", "ptmPosition": 1}]}}
```

- **Homodimer:** one entry with `"count": 2`, not two identical entries.
- **Double-stranded DNA:** two `dnaSequence` entries, one per strand.
- **SMILES and FILE ligands** (every non-CCD ligand) are named `l01`, `l02`, ... in the output, numbered across
  both kinds in `sequences` order (up to 99). Their atoms are named element + count within the ligand: `C1`, `C2`,
  ..., `N1`, ... These are the names to use in `atom1` / `atom2`, `atom_i` / `atom_j` and template atom matching.
  CCD ligands keep their CCD atom names.
- **Ions:** leave them out (Rules). If you keep them, list them after the polymer chains: the MSA featurizer does not
  count `ion` entries when it numbers chains.

## 4. MSA fields

| Entity | Key | Type | Meaning |
|---|---|---|---|
| `rnaSequence` | `unpairedMsaPath` | string (path) | a3m file; its first sequence should be the chain's sequence. Only its length is checked: a different length raises a `ValueError`, a different sequence of the same length passes silently |
| `rnaSequence` | `unpairedMsa` | string | the a3m text inline; used before `unpairedMsaPath` |
| `proteinChain` | `unpairedMsaPath`, `pairedMsaPath` | string (path) | a3m files |
| `proteinChain` | `unpairedMsa`, `pairedMsa` | string | a3m text inline; used before the paths |
| `proteinChain` | `msa.precomputed_msa_dir` | string (dir) | old Protenix layout: `<dir>/non_pairing.a3m` and `<dir>/pairing.a3m`; read only when no other protein MSA key is set, with a warning |

- `dnaSequence`, `ligand` and `ion` take no MSA.
- **Paired MSAs are paired only when the target has two or more distinct protein sequences.** With one distinct
  protein sequence, what happens to `pairedMsa` / `pairedMsaPath` is set per checkpoint by
  `data.merge_single_protein_paired_msa` ([checkpoints.md](checkpoints.md), section 4):
  - True (the default; Nucleo post-CASP): its rows are appended to the protein's unpaired MSA,
    deduplicated (its query row and every row already there are dropped). A lone protein given only a paired MSA runs
    on it.
  - False (the CASP fleet members and the specialists): it is dropped; a lone protein given only a paired MSA runs
    without an MSA, so give it `unpairedMsaPath`.
- Chains of 4 residues or fewer get no MSA, whatever the JSON says.
- `--use_msa False` drops every MSA, RNA and protein. With `--use_msa True`, a protein chain without any MSA key
  raises unless `--allow_missing_protein_msa True` ([inference.md](inference.md) section 3).
- An RNA `msa.precomputed_msa_dir` is not read: the RNA then runs query-only, with no warning.
- One a3m per distinct sequence; a homodimer entry (`"count": 2`) shares its one MSA across copies.
- `fleet_predict.py` writes `unpairedMsaPath` on each RNA entry from `INPUT_MSA_DIR` for members with `use_msa`,
  replacing an `unpairedMsaPath` you set; an inline `unpairedMsa` still wins. Protein MSAs you write yourself are
  kept.

## 5. Covalent bonds

```json
"covalent_bonds": [
  {"entity1": 2, "copy1": 1, "position1": 2, "atom1": "N6",
   "entity2": 3, "copy2": 1, "position2": 1, "atom2": "C1"}
]
```

| Key | Type | Meaning |
|---|---|---|
| `entity1`, `entity2` | int | entity number (from 1, order of `sequences`) |
| `copy1`, `copy2` | int, optional | copy number (from 1). Leave both out to bond every copy pair; the two entities then need equal `count` |
| `position1`, `position2` | int | residue number; 1 for a single-CCD, SMILES or FILE ligand; the component number for a multi-CCD ligand |
| `atom1`, `atom2` | string or int | atom name (CCD name, or `C1`-style for SMILES / FILE ligands, section 3). For a SMILES or FILE ligand also an int: the atom-map number if the SMILES carries atom maps (`[CH3:1]`), otherwise the atom index from 0 |

The older `left_entity` / `right_entity` / `left_*` / `right_*` names are still read.

## 6. The `conditioning` block

| Key | Type | Default | Section |
|---|---|---|---|
| `template_csv_files` | {chain: path} | none | 7 |
| `template_max_slots` | int | 4 | 7 |
| `template_gate` | `"none"` or `"eval"` | `"none"` | 7 |
| `template_slot_mask` | list of 0/1 | all on | 7 |
| `template_cif` | path | none | 8 |
| `template_chain_mapping` | {query chain or `L` key: template chain} | {} | 8 |
| `template_residue_offset` | {chain or `L` key: int} or int | 0 | 8 |
| `template_residue_map` | {chain: {query res: template res}} | none | 8 |
| `template_unified_slot` | bool | false | 8 |
| `template_slot_groups` | list of groups | none | 8 |
| `template_dropout` | float 0-1 | 0.0 | 8 |
| `template_include_residues`, `template_exclude_residues` | list | none | 8 |
| `template_block_diagonal` | bool | false | 8 |
| `custom_distogram_npz` | path | none | 8 |
| `contact_pairs` | list | none | 9 |
| `secondary_structure` | string or {chain: string} | none | 9 |
| `contact_dropout` | float 0-1 | 0.0 | 9 |
| `atom_template_cif` | path, or list of {cif, mappings} | none | 10 |
| `atom_template_mappings` | list of dicts | [] | 10 |
| `template_residue_dropout_3D` | float | 0.0 | read but has no effect on this path (its residue dropout is training-only) |

- A key that is not in this table (a misspelling, a key of another version) is ignored with one warning that names
  it. Inference-time training refuses it ([training.md](training.md), section 10).
- A key builds features; the model uses them only when the checkpoint has the matching channel (section 11).
- The two dropouts that act here, `template_dropout` and `contact_dropout`, are redrawn for each seed:
  `predict_rna.py` featurizes every target again inside its seed loop, after seeding. A given seed reproduces the
  same draw. They add diversity, not accuracy.

## 7. Per-chain template CSVs

The standard template input: per-residue C1' coordinates of up to 40 templates for one chain.

```json
"conditioning": {
  "template_csv_files": {"A": "/abs/A.templates.csv", "B": "/abs/B.templates.csv.gz"},
  "template_max_slots": 4,
  "template_gate": "eval",
  "template_slot_mask": [1, 1, 0, 0]
}
```

**CSV format** (`.csv` or `.csv.gz`), one row per query residue:

```
ID,resname,resid,x_1,y_1,z_1,x_2,y_2,z_2,...
9OBM_A_1,G,1,-24.93,-39.73,49.59,-33.41,-20.20,4.56,...
```

- **The residue key is the integer after the last `_` in `ID`**; the `resid` column is not read. Row `..._12` fills
  query residue 12 of that chain.
- `x_k, y_k, z_k` for k = 1..40; reading stops at the first missing `x_k`. An empty cell, or a value at or below
  -1e8 (the sentinel of the JohnTBM CSVs), means no coordinate.
- **`0,0,0` is a real coordinate.** A zero places the residue at the origin. Leave untemplated residues empty.
- A template whose cells are all empty is skipped. A one-template CSV with every cell empty means "no template for this
  chain".
- Other columns are ignored, except the gate columns `local_identity_k` and `n_aligned_k` (MMseqs CSVs).
- A residue tokenized per atom (section 2) gets its C1' coordinate on every one of its atom tokens.

| Key | Meaning |
|---|---|
| `template_csv_files` | query chain letter -> CSV path. Ligand tokens never get a template |
| `template_max_slots` | total slots, shared by all chains; also the number of templates read per chain. 4 matches training |
| `template_gate` | `none`: the first templates of each CSV, whatever their identity. `eval`: the evaluation sets' template recipe. Templates with `local_identity_k` >= 0.9 and `n_aligned_k` >= min(25, ceil(0.8 x the CSV's row count)), then the dedup and the homolog fallback below. A CSV without `n_aligned_k` passes nothing under `eval` |
| `template_slot_mask` | 0 empties a slot; a shorter list is padded with 1. `[1,0,0,0]` keeps only the first slot |

**`eval` is the evaluation sets' whole template recipe** (`EVAL_TEMPLATE_GATE` in `configs/configs_data.py`): the
gate above; one slot per group of coordinate-identical copies (`template_dedup_identical`, from the `dup_of_k`
columns); and, for a chain over 150 nt with no covering gate-passing slot, homologs of local identity 0.7-0.9 first
(`template_homolog_fallback`).

- A CSV without `dup_of_k` columns skips the dedup, with a warning, instead of failing.
- `scripts/templates/mmseqs_one.py` applies the search recipe, the gate and the dedup when it writes the CSVs.
- `eval_external` applies the gate and the homolog fallback without the dedup (its CSVs carry no `dup_of_k`), so both
  runners feed an external target the same templates.

**Slot order.** Slots are filled chain by chain in turn, chains sorted by letter: A_t1, B_t1, A_t2, B_t2, ... up to
`template_max_slots`. A 4-chain target therefore gets one template per chain. `template_slot_mask` indexes these
interleaved slots; empty slots are then moved to the end. Each slot holds one chain only, so per-chain templates
carry no inter-chain geometry.

## 8. Whole-structure templates and distograms

### template_cif

One CIF whose chains are mapped onto query chains. Polymer tokens take the template's C1' atom; ligand tokens take
the same-named atom. Protein chains get no template this way (they have no C1' atom).

Chains and residues are the CIF's author fields (`auth_asym_id`, `auth_seq_id`), as biotite reads them by default,
not `label_asym_id` / `label_seq_id`. A mapping written in label IDs where they differ maps nothing.

Query: RNA (A), RNA (B), `CCD_GTP` (C). Template CIF: RNA chains A and C, GTP as chain D residue 501.

```json
"conditioning": {
  "template_cif": "/abs/template.cif",
  "template_chain_mapping": {"A": "A", "B": "C", "L1": "D"},
  "template_residue_offset": {"A": 0, "B": 7, "L1": -500},
  "template_residue_map": {"A": {"1": 3, "2": 4, "3": 5}}
}
```

| Key | Meaning |
|---|---|
| `template_cif` | path to an mmCIF (first model). If `template_csv_files` is also set, `template_cif` wins and the CSVs are ignored, with one warning |
| `template_chain_mapping` | query chain -> template chain (CIF `auth_asym_id`). A key starting with `L` is a ligand key (below) |
| `template_residue_offset` | template residue = query residue - offset. A single int applies to every key of `template_chain_mapping`, `L` keys included |
| `template_residue_map` | explicit {query residue: template residue} per chain (JSON keys as strings). Overrides the offset for that chain; unmapped residues stay empty |
| `template_unified_slot` | true: all mapped polymer chains share slot 0, so the model sees their arrangement |
| `template_slot_groups` | explicit slots (up to 4), see below |
| `template_dropout` | probability of dropping each mapped token |
| `template_include_residues` / `template_exclude_residues` | keep only / remove these query residues: `[12, 13]` (chain A) or `[{"chain": "B", "res": 5}]` |
| `template_block_diagonal` | collapse disjoint slots into one distogram so each slot keeps full weight (below) |

- **Default slots:** one slot per mapped polymer chain, chains sorted by letter, at most 4. No inter-chain geometry.
- **Residues are matched by number only.** The residue type is not compared; a query residue whose template residue
  number has no C1' atom stays empty.
- **Ligand keys.** An `L` key names no query ligand. Every query ligand token (each is residue 1, or its component
  number) is tried against every `L` mapping: template residue = query residue - the key's offset, then the atom
  with the token's name. A CIF ligand numbered other than 1 (501 above) maps nothing without the offset (`"L1":
  -500`). Atom names must match the query's: CCD names for a CCD ligand; a SMILES or FILE ligand is named `C1`,
  `N1`, ... (section 3), which a deposited CIF does not carry, so rename its atoms first.
- **Ligand slots:** the ligand is written into every polymer slot when `template_slot_groups` is not set. When it is
  set, a ligand goes only into slots whose group names an `L` key; if no group names one, the ligand is in no slot.
- `template_dropout` and the include / exclude lists act on `template_cif` only; `template_gate`,
  `template_slot_mask` and `template_max_slots` on the CSVs only (the CIF path always has 4 slots).
- **Slot count.** The slots of `template_cif` are counted before `template_dropout` and the include / exclude lists
  act. A slot they empty stays counted and in place, and the model averages over it with the others.

Fragments (each goes in the `conditioning` block with `template_cif` and `template_chain_mapping`):

```
"template_residue_offset": 7
"template_unified_slot": true
"template_dropout": 0.1
"template_exclude_residues": [{"chain": "A", "res": 45}, {"chain": "A", "res": 46}]
"template_block_diagonal": true
```

`template_slot_groups`: one list per slot; an entry is a chain letter, a chain with residue ranges, or a ligand key
from `template_chain_mapping`.

```json
"template_slot_groups": [
  ["B", "C"],
  [["A", [[1, 291]]], "L1"],
  [["A", [[292, 410]]]]
]
```

Chains in one slot see each other's geometry; chains in different slots do not. A wrong nesting or an unknown ligand
key raises a `ValueError`.

`template_block_diagonal: true` turns the filled slots into one [N, N] distogram where each slot keeps its own
block. Normally the model averages its slots, so k slots each get 1/k weight. The slots must not share a token.

### custom_distogram_npz

An `.npz` with `dist` [N_token, N_token] (C1'-C1' distances in Angstrom) and `mask` [N_token, N_token] (0/1), both
symmetric. It enters as one template slot, binned like a coordinate template (39 bins, 3.25-52 A).

```json
"conditioning": {"custom_distogram_npz": "/abs/target_dgram.npz"}
```

- Indexed by token, so every ligand atom, every atom of a per-atom residue (section 2) and every other chain counts
  in N. A wrong shape raises.
- Each block can come from a different source: no shared coordinate frame is needed.
- It replaces any CSV or CIF template of the run. It cannot be combined with `template_block_diagonal`.
- Pairs outside 3.25-52 A fall in no bin and act only through the distance channel (a warning gives the count).

## 9. Contacts and secondary structure

### contact_pairs

Fragment (the `conditioning` key of a target):

```
"conditioning": {
  "contact_pairs": [
    [5, 41],
    {"chain_i": "A", "res_i": 12, "chain_j": "B", "res_j": 3},
    {"chain_i": "C", "res_i": 1, "atom_i": "N1", "chain_j": "A", "res_j": 42, "weight": 1.0},
    {"chain_i": "A", "res_i": 1, "chain_j": "A", "res_j": 80, "weight": -1},
    {"chain_i": "A", "res_i": 20, "chain_j": "A", "res_j": 60, "weight": 0}
  ],
  "contact_dropout": 0.0
}
```

| Form | Meaning |
|---|---|
| `[i, j]` | residues i and j of chain A, weight 1. This form cannot carry a weight |
| `{chain_i, res_i, chain_j, res_j}` | any two residues, within or across chains |
| `atom_i` / `atom_j` | the token of that named atom. Needed on a per-atom side (a ligand, a modified or other non-standard residue, section 2): without it the pair lands on that residue's last atom, with no warning. On a standard residue only its centre atom's name (`C1'`, `CA`) maps; any other name drops the pair |
| `weight` | float, default 1. Positive = in contact, negative = far apart, `0` = known to be neither (mask on, value 0; the ContactMapModule has a separate feature for it). The value itself also enters the model |

- Pairs are symmetric. A pair that does not map to a token is dropped with a warning.
- In training a contact is a pair of token centre atoms (C1' for a nucleotide, CA for an amino acid, the atom itself
  for a per-atom token) closer than 12 A (10 A nucleotide-ligand, 4 A within a ligand); -1 marks pairs beyond 60 A,
  and 0 pairs in between. Unlisted pairs are unknown.
- Training never lists same-chain polymer pairs with |i - j| <= 2, so contacts that close are out of distribution.
- `contact_dropout` drops each pair with this probability.

### secondary_structure

Dot-bracket base pairs, read as `+1` contacts (the training regime built from DSSR canonical pairs). Added to any
`contact_pairs`.

One chain (fragment):

```
"conditioning": {"secondary_structure": "((((....))))..[[[..]]]"}
```

Several chains (fragment):

```
"conditioning": {"secondary_structure": {"A": "((((....))))", "B": "..((...))."}}
```

- A bare string is chain A. Character k is residue k; the string length must equal the chain length.
- Brackets `()`, `[]`, `{}`, `<>` and letter pairs (`A`...`a`) are accepted, so pseudoknots work. Unpaired:
  `. - , : _`.
- Pairs within a chain only; an inter-chain pair goes in `contact_pairs`.
- Unbalanced brackets, an unknown character or a wrong length raise a `ValueError`.

## 10. Atom templates

All-atom coordinates of chosen residues from a reference structure.

```json
"conditioning": {
  "atom_template_cif": "/abs/motif.cif",
  "atom_template_mappings": [
    {"template_chain": "A", "template_res": 10, "query_chain": "A", "query_res": 12},
    {"template_chain": "A", "template_res": 11, "query_chain": "A", "query_res": 13}
  ]
}
```

Several references, each in its own slot and coordinate frame (up to `max_atom_templates`, 3; extras dropped with a
warning):

```json
"atom_template_cif": [
  {"cif": "/abs/scaffold.cif", "mappings": [ ... ]},
  {"cif": "/abs/pocket.cif",   "mappings": [ ... ]}
]
```

- `template_chain` / `template_res`: the CIF's author chain and residue number (`auth_asym_id`, `auth_seq_id`);
  `query_res` counts from 1. A ligand maps as its query chain letter and residue 1, e.g. `{"template_chain": "D",
  "template_res": 501, "query_chain": "C", "query_res": 1}`.
- Atoms are matched by name within each mapped residue pair (section 3 for ligand atom names); unmatched atoms and
  unmapped residues stay empty.
- CIF only (read with biotite); convert a PDB first.
- The coordinates are passed as they are in the file.

## 11. What the model reads

The featurizer builds whatever the JSON asks for. Whether the model uses it depends on the run's settings, which
come from the checkpoint's config (embedded in the release file, with a sidecar `<model_name>.nucleo_config.yaml`
beside it; [checkpoints.md](checkpoints.md) section 4):

| Input | Used when |
|---|---|
| CSV / CIF templates, `custom_distogram_npz` | `data.template.enable_3D` is true. A checkpoint trained without templates has it off |
| contacts, secondary structure | a checkpoint with a contact map module (`model.contact_map_module.enable`, as Nucleo post-CASP) always reads them. A Protenix v1 checkpoint reads them through the template embedder only with `data.template.enable_contact` true, and responds only if trained with contacts |
| atom templates | always passed on. Read in the mode `data.template.atom_template_inject_mode` (default `input`). For the atom template and contacts specialist pass `--data.template.atom_template_inject_mode both`, the mode it trained with ([conditioning.md](conditioning.md) section 5) |
| `constraint` | never: the block is accepted and ignored with a notice in the log |

`fleet_predict.py` sets `enable_3D` from each member's `use_template`, and `enable_contact` from `use_contact`,
else from the checkpoint config, else false. It keeps your `conditioning` keys, except:

- For members with `use_template: true` it overwrites `template_csv_files` and `template_max_slots`, and also
  `template_gate` when the member's spec sets a gate other than `none` (`fleet_specs/nucleo_post_casp.yaml` sets
  `eval`). It skips its own CSVs when the input has `template_cif`.
- When every RNA chain's template CSV is blank, it runs every member with `use_template` false. On the fleet path a
  blank-template arm is therefore the template-off arm.
- It writes `unpairedMsaPath` only for `use_msa` members (section 4).

**Not in the JSON:**

- **Chemical mapping profiles as input:** there is no JSON key, and no prediction or evaluation path feeds them. The
  model has the input (template embedder 1D / 2D), which training fills from the cells' chemical mapping stores
  ([conditioning.md](conditioning.md) section 6). `predict_rna.py --dump_chemmap true` writes the chemical mapping
  head's predicted profiles, an output ([inference.md](inference.md) section 6).

## 12. Check what was read

In the `predict_rna.py` log, per target (most lines start with `[Nucleo Inference]`):

- `Multi-template CSV: chains=[...], max_slots=<m>, n_templates=<k>, slot_mask=<mask>`, or the warning
  `Multi-template CSV produced no valid slots (empty hits or all-NaN). Running unconditioned.`: the CSVs, or the
  `eval` gate, gave nothing.
- `[PerChainTemplateFeaturizer] gate column n_aligned_k absent in <file>: ... pass NO slot`: a non-MMseqs CSV under
  `template_gate: eval`.
- `Template from <file>.cif: <k> slot(s), <n> mapped tokens`. Compare `<n>` with the number of residues and ligand
  atoms you meant to template. `Template CIF <path> produced 0 valid template slots` means nothing mapped.
- `Contact map: <a> in-contact, <b> far-apart, from <n> pairs (<m> mapped, <u> unmapped)`; each unmapped pair also
  logs `Contact pair (...) could not be mapped to tokens ...; dropped.` `secondary_structure: <n> base pairs as
  contacts`.
- `Atom template slot <s> from <file>: <n> atoms matched across <m> residue mappings`; 0 in every slot logs
  `Atom template produced 0 matched atoms across all slots` and drops the atom template.
- `Conditioning: templates=<k>, contacts=<c>` (or `distogram_pairs=`, or `unconditioned`). This line reports the
  features built, not what the model used (section 11); `contacts=` nets far-apart (-1) pairs against contacts.
- Errors: `<dump_dir>/ERR/<name>.txt` (section 1).
- For `fleet_predict.py`, the exact input each member saw: `$OUTPUT_DIR/_inputs/<id>.json`.

## 13. Tools that write these fields

Usage and recipes: [inference.md](inference.md) sections 3 and 4, [conditioning.md](conditioning.md).

| Field | Tool |
|---|---|
| `unpairedMsaPath` (RNA) | `scripts/msa/rmsa_one.sh` (search), `scripts/msa/stage_msa.py` (rMSA output to a checked a3m), `scripts/msa/mask_msa.py` (gap chosen query columns) |
| `unpairedMsaPath` (protein) | `scripts/msa/protein_msa_one.sh` |
| `template_csv_files` | `scripts/templates/mmseqs_one.py` (MMseqs2, eval gate and dedup applied, writes the `conditioning` block), `scripts/templates/build_template_csv.py` (curated slots in your order; no identity columns, so `template_gate: none` only), `scripts/templates/build_multi_template.py` (curated homologs ranked by identity) |
| `contact_pairs`, `atom_template_cif` | `scripts/conditioning/build_conditioned_inputs.py` (pairs from a TSV, a ligand pocket or a reference interface; atom template in target numbering), `scripts/conditioning/build_atom_template_donor.py` (superposed donor motif), `scripts/conditioning/rnet_pk.py` (predicted pseudoknot pairs) |
| the whole input | `scripts/rna_predict_select/preflight_input.py <input.json>`: checks each chain's MSA query row and template resnames against its sequence and chain letter. Run it before a fleet |

## Rules and pitfalls

Format rules only. Strategy (which templates, how many slots, contacts against the MSA, atom templates, obedience):
[conditioning.md](conditioning.md), Rules and pitfalls.

- **Use `unpairedMsaPath` (or inline `unpairedMsa`) for RNA.** Other RNA MSA keys are ignored silently and the chain
  runs without its MSA.
- **Give every protein chain an unpaired MSA.** A protein folded from its sequence alone can wreck a complex, and a
  paired MSA alone is dropped unless the target has two distinct proteins.
- **Leave ions out.** Training and evaluation drop single-atom ions, so ions are out of distribution and can only
  hurt.
- **Keep the template CSV's `ID` numbers in step with the query.** Rows are keyed by the number in `ID`; trimming or
  extending the query sequence without renumbering shifts every template by that many residues.
- **Leave untemplated residues empty, never `0,0,0`.** A zero is read as a real coordinate.
- **Check conditioning where the model reads it, not where you wrote it.** A misspelled key is ignored without a
  warning, and a sibling key can win by precedence (`template_cif` over `template_csv_files`); read the log lines in
  section 12.
- **Give contacts on per-atom residues at atom level.** A ligand, a modified residue or RNA `I` has one token per
  atom, so a residue-level contact lands on its last atom.
- **Offset a CIF ligand to residue 1.** A ligand numbered 501 in the template CIF needs `"L1": -500` in
  `template_residue_offset`; a single-int offset also moves the `L` keys.
- **Query chain L cannot take a `template_cif` polymer mapping.** Every `template_chain_mapping` key that starts with
  `L` is a ligand key, so the 12th chain (letter L) is never templated as a polymer there.
- **On RNA-only fleet members, list the RNA entries first.** `fleet_predict.py` strips non-RNA entries and re-letters
  the RNA chains from A for `rnaonly` members, but rewrites only `template_csv_files` (and only for `use_template`
  members). `contact_pairs`, `secondary_structure`, the `template_cif` keys (mapping, offsets, slot groups, include /
  exclude) and the atom-template `query_chain` keep your letters, which then point at the wrong chain. With RNA
  entries first the letters do not change. A `custom_distogram_npz` sized for the full target does not fit an
  `rnaonly` member. `covalent_bonds` are renumbered for it, and a bond to a removed (non-RNA) entity is dropped.
