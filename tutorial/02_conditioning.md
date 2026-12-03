# 02: The input JSON: sequences, MSAs, templates

Copy an example input and edit it:

```bash
cp tutorial/examples/01_monomer_9OBM/input_msa_on_tpl_on.json my_target.json
```

An input is a list of targets; the tutorial uses one per file:

```json
[{
  "name": "9OBM",
  "sequences": [ ... ],
  "conditioning": { ... }        // optional
}]
```

The full reference, upstream Protenix fields (modified residues, covalent bonds, ions) and the Nucleo fields
(`unpairedMsaPath`, the `conditioning` block) alike: [docs/input_json.md](../docs/input_json.md). This chapter
summarises the Nucleo fields.

## Sequences

| Molecule | Entry | Notes |
|---|---|---|
| RNA | `{"rnaSequence": {"sequence": "GGUAGC...", "count": 1, "unpairedMsaPath": "/abs/msa.a3m"}}` | U, not T. `count: 2` = homodimer |
| Protein | `{"proteinChain": {"sequence": "GSHMN...", "count": 1, "unpairedMsaPath": "/abs/prot.a3m"}}` | MSA required unless `--allow_missing_protein_msa True`; or Protenix's paired / unpaired files via `msa.precomputed_msa_dir` |
| Ligand | `{"ligand": {"ligand": "CCD_TOY", "count": 1}}` | a CCD code, a SMILES string, or `FILE_path/to/mol.sdf` |

- **MSA path key:** `unpairedMsaPath`. An RNA entry with `rnaSequence.msa.precomputed_msa_dir` runs without its MSA,
  with no error.
- **Homodimer:** one entry with `"count": 2` and one MSA ([docs/inference.md](../docs/inference.md), section 3).

## Templates

```json
"conditioning": {
  "template_csv_files": {"A": "/abs/path/9OBM_A.templates.csv.gz"},   // keys = query chain letters; .csv or .csv.gz
  "template_max_slots": 4,              // total slots, shared round-robin by all chains; 4 matches training
  "template_gate": "none",              // "eval" = the eval loader's identity gate (below)
  "template_slot_mask": [1, 1, 0, 0],   // optional: switch individual templates off
  "template_residue_dropout_3D": 0.0    // optional: per-residue dropout inside a template
}
```

- **The CSV** lists up to 40 candidate templates per chain: `ID, resname, resid, x_1/y_1/z_1, ..., x_40/y_40/z_40`.
  - The tutorial's `tpl_on` inputs use MMseqs2 CSVs (`mmseqs_<chain>.templates.csv.gz`), the template source Nucleo
    post-CASP was evaluated with (`scripts/templates/mmseqs_one.py` writes them for a new target;
    [docs/inference.md](../docs/inference.md), section 4). They add per-template identity columns
    (`local_identity_k`, `n_aligned_k`, ...) and list gate-passing hits first. The hits behind each CSV are in
    `mmseqs_<chain>.hits.tsv`.
  - The examples also carry JohnTBM CSVs (`template_<chain>.templates.csv`), the template input of the Nucleo CASP
    fleet (chapter 06).
- **`template_gate`:**
  - `"none"` (default) feeds the first `template_max_slots` templates, whatever their identity.
  - `"eval"` feeds only templates with local identity >= 0.9 over >= 25 aligned residues (or 80% of a short chain);
    a chain with none gets no template. It is the evaluation sets' recipe: the same gate, one slot per group of
    coordinate-identical copies, and a homolog fallback for chains over 150 nt
    ([docs/input_json.md](../docs/input_json.md), section 7). The fleet spec `nucleo_post_casp.yaml` sets it.
  - **Use `"eval"` only with MMseqs CSVs.** A JohnTBM CSV has no identity columns, so the gate passes nothing.
- **`template_max_slots`:** the model was trained with 4.
- **`template_slot_mask`:** `[1,0,0,0]` keeps only the top template, `[0,1,0,0]` only the second. Useful for
  testing one template at a time.
- **Homodimer:** give a CSV for each copy (`{"A": ..., "B": ...}`); each copy's templates fill only its own tokens.
- **Example 5 shows the gate passing templates.** 9M6C's MMseqs2 search finds 18 chains of the same aptamer in five
  other entries; the gate feeds four, and the log reads `Multi-template CSV: chains=['A'], max_slots=4,
  n_templates=4`. On one H200 the top-1 TM-score went from 0.434 without templates to 0.547 with them, and lDDT from
  0.757 to 0.897 (`expected_output/05_templates_9M6C/MANIFEST.md`):
  `bash tutorial/scripts/run_tutorial.sh 05_templates_9M6C msa_off_tpl_on`.
- **Templates can hurt:** a template can carry the wrong state. Compare MSA-only, template-only and both before
  choosing (chapter 04).

Legacy single-file template, kept for old inputs (`template_cif` wins if both are set):

```json
"conditioning": {"template_cif": "/abs/template.cif", "template_chain_mapping": {"A": "A"}, "template_residue_offset": {"A": 0}}
```

`template_chain_mapping` maps query → template. Swapped, the model sees a permuted template.

## Other inputs (supported, not shown in the examples)

- **Contacts:** `conditioning.contact_pairs`, a list of 2-tuples or `{chain_i, res_i, chain_j, res_j}`. Nucleo
  post-CASP reads them through its contact map module whenever they are given; the contact specialist follows them
  most closely (chapter 06).
- **Secondary structure:** `conditioning.secondary_structure`, a dot-bracket string (or `{chain: string}`;
  pseudoknot brackets allowed). Its pairs enter as contacts, so it needs a checkpoint with a contact map module (Nucleo
  post-CASP). Given pairs fix wrong helices but not a one-nucleotide register slip.
- **Atom templates:** `conditioning.atom_template_cif` + `atom_template_mappings`, for the atom template and contacts
  specialist only (chapter 06). The CIF alone switches it on; pass
  `--data.template.atom_template_inject_mode both`, the mode the specialist trained with.
  `fleet_predict.py` cannot set it. An atom template moves local geometry (a base flip, a ligand pose, a rigid pocket)
  but is unreliable for a base edge between sequence-distant residues
  ([docs/conditioning.md](../docs/conditioning.md), section 5).

## The example inputs

| File | Adds |
|---|---|
| `input_msa_off_tpl_off.json` | sequences only |
| `input_msa_on_tpl_off.json` | `unpairedMsaPath` on each RNA entry |
| `input_msa_off_tpl_on.json` | `conditioning.template_csv_files` (MMseqs2) and `template_gate: "eval"` |
| `input_msa_on_tpl_on.json` | both |

- **9G4Q (dimer):** one RNA entry with `"count": 2`, a template CSV for A and for B (the 4 slots are shared).
- **9HRO (ligand):** an extra `{"ligand": {"ligand": "CCD_TOY", "count": 1}}` entry.
- **9RVP (RNA-protein):** a `proteinChain` entry, then the RNA; MSA and templates on the RNA only.
- **No template passes the gate for examples 1-4** (empty hit tables): their `tpl_on` runs get the `tpl_off`
  input features.
- **9M6C (example 5):** the gate passes 18 hits of the same aptamer from five other entries and feeds four.
