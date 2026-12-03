# Conditioning

What Nucleo can be told besides the sequence and the MSA: 3D templates, contacts and secondary structure, atom
templates and chemical-mapping profiles. For each: what it reaches in the model, which checkpoints follow it, what it
cannot do, and how to check that a run used it. The JSON syntax of every key is in [input_json.md](input_json.md)
(sections 6-12; the tools that write each field, section 13); checkpoints and their configs are in
[checkpoints.md](checkpoints.md).

## 1. The inputs at a glance

| Input | JSON key (`conditioning`) | Enters the model through | Followed by |
|---|---|---|---|
| Per-chain 3D templates | `template_csv_files` | template embedder (C1' distogram per slot) | every templated checkpoint, to a degree that varies a lot (section 2) |
| Whole-structure 3D template | `template_cif` (+ mappings) | template embedder | as above |
| Contacts | `contact_pairs` | contact map module (Nucleo post-CASP, the default recipe); template embedder (Protenix v1 architecture) | Nucleo post-CASP, the two specialists, PDB-1 (section 4) |
| Secondary structure | `secondary_structure` | as contacts (its pairs become +1 contacts) | as contacts |
| Atom templates | `atom_template_cif` + `atom_template_mappings` | input embedder | the atom template and contacts specialist (section 5); the contact specialist trained with them, less tested |
| Chemical mapping profiles | none | template embedder (1D and 2D profile features) | training only; no prediction or evaluation path (section 6) |

Per recycle the trunk runs: template embedder (3D templates, chemical mapping profiles, and contacts on the Protenix
v1 architecture) -> MSA module -> contact map module -> Pairformer. The contact map module (`model.contact_map_module`)
has its own 4-block Pairformer, a zero-initialised output and skips itself when no contacts are given. When it is
built, contacts are removed from the template embedder.

The featurizer builds whatever the JSON asks for. The model uses an input only if the checkpoint has a trained
channel for it and the run's switches let it through. A built but unused input changes nothing and raises no error.

## 2. Which checkpoints follow what

| Checkpoint | 3D templates | Contacts / SS | Atom templates | Chemical mapping input |
|---|---|---|---|---|
| Nucleo post-CASP | yes (gated MMseqs2 CSVs) | yes, contact map module, always read when given | no (trained with atom templates off) | trained with it; not taken by the prediction runners |
| Default training recipe | yes | yes, contact map module (four training regimes, section 4) | no (off in training) | trained with it |
| PDB-2 | yes, closely | no: ignores them | no | no |
| Distilled-3 | partly, varies by target | not measured | no | no |
| Distilled-2, Distilled-1 | weakly: often ignore a template's tertiary geometry | not measured | no | no |
| PDB-1 | no templates | yes, with `--data.template.enable_contact True`, within and across chains | no | no |
| Contact specialist | optional | yes, strongly | trained with them; less tested than the atom template and contacts specialist | no |
| Atom template and contacts specialist | optional | yes, including protein-RNA docking contacts with the MSA on | yes (pass inject mode `both`, section 5) | no |

- **Switches come from the checkpoint's config.** Each checkpoint's config pins its template channels; the fleet
  members pin contacts off. A command-line flag overrides the config, except on the architecture keys
  (`model.N_cycle`, `model.contact_map_module.enable`, `model.template_embedder.empty_returns_zero`): a conflicting
  value there is refused unless `--override_ckpt_config true` ([checkpoints.md](checkpoints.md), section 4).
- **Fleet specs.** `fleet_predict.py` always passes `use_template` (as `data.template.enable_3D`) and `use_msa`.
  `use_contact` is passed when the spec sets it. Left unset, it and `data.template.enable_1D` / `enable_2D` (no
  spec key) take the checkpoint's config where it pins them, and are passed off where it does not. The atom
  template has no switch: it is read whenever the JSON carries `conditioning.atom_template_cif`.
- **Nucleo post-CASP reads contacts whenever the JSON has them.** When a contact map module is built, the template
  embedder's `enable_contact` is forced off and the module reads any contact map the featurizer built, through
  `fleet_predict.py` or `predict_rna.py` alike.
- **Template obedience varies by member** (table above), and pLDDT does not follow it. Before relying on
  Distilled-1, -2 or -3 for a templated motif, smoke-test that the motif forms, and rank by obedience, not pLDDT.

## 3. 3D templates

A template gives the model per-token coordinates of a related structure (the C1' atoms of a nucleotide chain), one
slot per template. The template embedder turns each slot into a C1'-C1' distogram (39 bins, 3.25-52 A), runs it
through its own Pairformer blocks and averages the slots. It is a soft prior: the model can and often does depart
from it. Building the CSVs (MMseqs2, curated) and the JohnTBM CSVs of the evaluation targets: [inference.md](inference.md),
section 4.

**Multi-chain targets.** Each slot is its own frame, so per-chain templates pin each chain's fold but never how the
chains sit together. For a dimer or multimer, a whole-structure CIF with the chains co-slotted
(`template_slot_groups`, below) is the only template route that conveys the arrangement, and it works well when a
real structure of the complex exists. Training, evals and the MMseqs2 / JohnTBM searches use per-chain templates
only; finding a multi-chain template is a per-target search, which the predict-and-select skills do
(`agentic/skills/`).

### Per-chain CSVs (`template_csv_files`)

The standard route, and what `fleet_predict.py` attaches from `INPUT_TEMPLATES_DIR`.

- **Keying.** The CSV for query chain `A` fills chain A only. Inside the CSV, a row lands on the query residue whose
  number is the integer after the last `_` in `ID` (`9OBM_A_12` fills residue 12, 1-based along the chain). The
  `resid` column is not read.
- **Columns.** `x_k, y_k, z_k` for k = 1..40 are template k; reading stops at the first missing `x_k`. An empty cell
  is no coordinate. A template whose cells are all empty is skipped; a one-template CSV with every cell empty means
  "no template for this chain".
- **Slots: at most 4 in total, shared by all chains.** `template_max_slots` (default 4, as in training) caps both the
  templates read per chain and the total. Slots are filled in turn over the chains sorted by letter: A_t1, B_t1, A_t2,
  B_t2, ... So a 2-chain target gets two templates per chain, a 4-chain target one each, and with 5 or more templated
  chains the later ones get none.
- **`template_slot_mask`** indexes these interleaved slots (0 empties one; a short list is padded with 1). Empty slots
  are moved to the end so the filled ones are read.
- **Each slot holds one chain.** Per-chain templates set each chain's fold, never how the chains are arranged.
- **Ligand tokens never get a CSV template.**
- **`template_gate`:** `none` (default) feeds each chain's first templates in column order (`x_1` first), whatever
  their identity. `eval` feeds only templates with `local_identity_k` >= 0.9 over `n_aligned_k` >= min(25, 80% of
  the chain), the evaluation loader's identity gate. It needs MMseqs2 CSVs; a JohnTBM or `build_template_csv.py`
  CSV has no such columns and gets no template. Like the evaluation loader, it also keeps one slot per group of
  coordinate-identical copies (`dup_of_k` columns) and, for a chain over 150 nt with no passing template, admits 0.7-0.9
  identity homologs ([input_json.md](input_json.md), section 7). `scripts/templates/mmseqs_one.py` applies the gate and
  the dedup when it writes the CSVs.

### A whole-structure CIF (`template_cif`)

For a template that is the same molecule with the same numbering, or when chains must share a slot.

- **Only atoms named `C1'` are read for polymers.** A protein chain has none: rename its `CA` atoms to `C1'` in the
  CIF, or that chain gets no template (the log shows fewer mapped tokens, no error).
- **Residues are matched by author number only** (`auth_asym_id` / `auth_seq_id`, plus `template_residue_offset`, or
  an explicit `template_residue_map`); the label numbering is not read and the residue type is not compared. A
  differently numbered or partial template covers few tokens.
- **Mapping keys that start with `L` are ligand keys.** A polymer query chain lettered `L` (the 12th chain) cannot be
  mapped.
- **Inter-chain geometry:** `template_unified_slot: true` puts all mapped chains in one slot; `template_slot_groups`
  chooses which chains (or residue ranges) share a slot. Chains in different slots do not see each other.
- **`template_cif` wins over `template_csv_files`.** If both are present the CSVs are ignored with one warning, and
  `fleet_predict.py` then skips its own CSVs.

### Other template inputs

- **`template_block_diagonal: true`** merges disjoint slots into one distogram, so each slot keeps full weight instead
  of 1/k.
- **`custom_distogram_npz`** feeds a C1'-C1' distance matrix as one slot (log token `distogram_pairs=`); it replaces
  any CSV or CIF template of the run.

Syntax for both: [input_json.md](input_json.md) section 8.

### Run a templated prediction

1. Use a checkpoint that follows templates: PDB-2 when the template should decide the fold (Distilled-3 only after a
   smoke test that the templated motif forms); Nucleo post-CASP with gated MMseqs2 CSVs for its evaluated protocol.
2. Check the numbering: every CSV `ID` number (or CIF residue + offset) must match the query sequence as you wrote it.
   `scripts/rna_predict_select/preflight_input.py <input.json>` checks the template resnames against each chain.
3. For a strong single template, also run it alone: `"template_slot_mask": [1, 0, 0, 0]`. Weaker templates in the
   other slots dilute it.
4. Run three arms on the same seeds with `predict_rna.py`: template, blank template (same CSV with every coordinate
   empty, or the same CIF with no residues mapped) and template-free.
   - On the fleet members and the two specialists (`model.template_embedder.empty_returns_zero false`) the template
     path shifts predictions even when the template is blank (the empty embedder output doubles the pair
     representation), so only template vs blank isolates the template's content.
   - On Nucleo post-CASP and the default recipe (`empty_returns_zero true`) a blank template is the same as template
     off.
   - `fleet_predict.py` cannot run a blank arm: when every chain's CSV is blank it runs every member with
     `use_template` false.
   - A blank CSV logs `Multi-template CSV produced no valid slots ... Running unconditioned`; that is expected.
5. Check the log and measure obedience (section 7), as well as accuracy against any reference.

## 4. Contacts and secondary structure

A contact is a token pair, symmetric, with a value (`weight`, default 1). Syntax: [input_json.md](input_json.md)
section 9.

- **What the model was trained on.** Token centre atoms (C1' for a nucleotide, CA for an amino acid, the atom itself
  for a ligand) closer than 12 A (10 A nucleotide-ligand, 4 A within a ligand); -1 for pairs beyond 60 A. The default
  recipe shows contacts on 10% of training draws in four regimes: dense (the full map, half the entries hidden), sparse
  (a few true contacts, sometimes far pairs), region (every pair touching one ligand, one chain-pair interface or one
  window) and ss (DSSR canonical base pairs). Anything not shown is marked unknown, as at inference.
- **Values.** Positive = in contact, negative = far apart, 0 on a listed pair = between 12 and 60 A (the training
  encoding), unlisted = unknown. `weight` is written into the map as given; the contact map module reads its sign as
  indicators plus the raw value. Training used only +1, -1 and 0, so a fractional weight is out of distribution and
  its effect has not been measured.
- **Secondary structure** (`secondary_structure`, dot-bracket, pseudoknot brackets allowed) adds its base pairs as +1
  contacts within each chain. It repairs wrong helices but does not fix a one-nucleotide register slip, and it moves
  the TM-score less than tertiary contacts do.
- **Ligand contacts must name the atom** (`atom_i` / `atom_j`): a ligand has one token per atom, and a residue-level
  ligand contact lands on one arbitrary atom.
- **Chain letters** follow the order of `sequences`, one per copy (section 2 of [input_json.md](input_json.md)).

### Run a contact prediction

1. Pick the checkpoint: Nucleo post-CASP (contacts read whenever given), the contact specialist (strongest), or the
   atom template and contacts specialist for protein-RNA docking contacts. On a Protenix v1 checkpoint pass
   `--data.template.enable_contact True` (fleet spec: `use_contact: true`).
2. Write the pairs. `scripts/conditioning/build_conditioned_inputs.py` builds them from a TSV, a ligand pocket or an
   interface of a reference structure, in target numbering, and prints the `Contact map` line the run must show. For
   predicted contacts (a contact predictor or a co-variation map), feed the top pairs only, and give no far-apart
   pairs you do not know.
3. Check every pair against a reference or the hypothesis: chain letters, residue numbers, within or across chains.
4. Run with the MSA on; if the contacts are ignored, add an MSA-off arm (`--use_msa False`).
5. Check the log line `Contact map: <a> in-contact, <b> far-apart, from <n> pairs (<m> mapped, <u> unmapped)`: `<u>`
   must be 0.
6. Measure satisfaction (section 7) against the same checkpoint run without contacts.

The contact specialist's command is in [checkpoints.md](checkpoints.md), section 7 (add
`--data.template.enable_3D True` when the JSON also has template CSVs).

**De novo contact arm** (no template, MSA off): `scripts/conditioning/rnet_pk.py <SEQ> --out pairs.json` prints and
writes a JSON `{seq, n, dbn, contact_pairs, n_pk_pairs, pk_conf, gate_pass}` of RibonanzaNet-SS pseudoknot pairs, not
an input JSON. Only when `gate_pass` is true, copy its `contact_pairs` list into the input's
`conditioning.contact_pairs` and run it with `fleet_specs/atom_template_contacts_specialist_de_novo_contact_msaoff.yaml`.

## 5. Atom templates

All-atom coordinates for chosen residues, from up to 3 reference CIFs, each in its own slot and frame
(`max_atom_templates` 3). Atoms are matched by name within each mapped residue pair. A template residue of another
base type contributes only its sugar-phosphate atoms (purines and pyrimidines share ring-atom names at different
positions; the loader drops the base atoms and says so in its `atoms matched` line); RNA for a DNA query of the same
base transfers every shared atom. Syntax: [input_json.md](input_json.md)
section 10.

### What it can and cannot do

| Ask | Verdict |
|---|---|
| Place residues, a rigid pocket or domain, at any range | works |
| Place a ligand pose | works |
| Flip or bulge a base whose partners are within about 2 residues | works |
| A base pair or triple between sequence-distant residues | unreliable |
| A whole assembly as one atom template | degrades the prediction: the specialist trained on single contiguous motifs and pockets; use a `template_cif` with a unified slot for an assembly |

### Run an atom-template prediction

1. Build the CIF and the mappings: `scripts/conditioning/build_atom_template_donor.py build` (superposes a donor motif
   onto the target and writes it in target numbering with identity mappings) or
   `scripts/conditioning/build_conditioned_inputs.py --atom-template` (residues of a reference, mapped by sequence).
   By hand: CIF only (convert a PDB first), mappings in the CIF's author numbering (`auth_asym_id` /
   `auth_seq_id`), `query_res` counting from 1.
2. Keep the atom template small and local (a motif, a pocket, a domain); pin the rest of the fold with a 3D template.
3. Run the atom template and contacts specialist through `predict_rna.py` with the command of
   [checkpoints.md](checkpoints.md), section 7 (it passes `--use_msa True`, 3D templates and contacts off and
   `--data.template.atom_template_inject_mode both`).

   - **Inject mode.** Pass `--data.template.atom_template_inject_mode both`, the mode the checkpoint trained with
     (its config records `input`).
   - Its config records the de novo contact arm (MSA off, contacts on, 3D templates off); the command sets the
     atom-template run on top of it. Pass no `--ckpt_config`. Turn `enable_3D` / `enable_contact` on only when the
     JSON also has template CSVs / contact pairs.
   - The CIF in the JSON switches atom templates on.
   - `fleet_predict.py` never sets the inject mode: put it in the member's `extra_args`, or use `predict_rna.py`.
4. Check the log line `Atom template slot <s> from <file>: <n> atoms matched across <m> residue mappings` for every
   slot, against the count you expect. A slot with 0 matched atoms stays empty with no warning; only when every slot
   matches 0 does the run warn and drop the atom template.
5. Run a no-atom-template arm and a decoy arm (the same residues from a wrong geometry) on the same seeds. Claim an
   effect only if the target feature follows the template and not the decoy.

To move a memorised local geometry rather than condition on it, use inference-time training
([training.md](training.md), section 10; inputs from `scripts/conditioning/build_itt_motif.py`).

## 6. Chemical mapping input

Measured reactivity profiles as an input. This is separate from the chemical mapping head, which predicts profiles as
an output (`runner/predict_rna.py --dump_chemmap true --data.chemical_mapping.enable_1D true` writes its 1D output as
`<name>_seed_<S>_chemmap.npz`; `scripts/predict_with_chemmap.py` writes 1D and 2D).

- **Channels.** The profile tensors hold 10 1D and 7 2D channels (table below). The chemical mapping stores fill 1D
  channels 0 and 1 (`WT_DMS`, `WT_2A3`) and 2D channels 2, 3 and 6 (`epPCR_DMS_cov2d`, `epPCR_2A3_cov2d`, which are
  M2-seq per the store's slot attributes in `nucleo/data/chemmap_store.py`, and `MOHCA_Asc`). Every channel the data
  fills reaches the model; the other channels stay empty.

  | 1D channel | Name | 2D channel | Name |
  |---|---|---|---|
  | 0 | `WT_DMS` | 0 | `WT_DMS_cov2d` |
  | 1 | `WT_2A3` | 1 | `WT_2A3_cov2d` |
  | 2 | `epPCR_DMS` | 2 | `epPCR_DMS_cov2d` |
  | 3 | `epPCR_2A3` | 3 | `epPCR_2A3_cov2d` |
  | 4 | `M2_complement_DMS` | 4 | `M2_comp_DMS_Zscores` |
  | 5 | `M2_complement_2A3` | 5 | `M2_comp_2A3_Zscores` |
  | 6 | `WT_DMS_bam_to_m2` | 6 | `MOHCA_Asc` |
  | 7 | `WT_2A3_bam_to_m2` | | |
  | 8 | `epPCR_DMS_bam_to_m2` | | |
  | 9 | `epPCR_2A3_bam_to_m2` | | |

- **Where it comes from:** the training cells' chemical mapping stores (`base_info.chemmap_store`), per chain and
  only where the profile supports that chain's structure. In training a sample's whole 1D or 2D profile is dropped
  with probability 0.5 (`model.template_embedder.explicit_dropout_1D` / `explicit_dropout_2D`), so the model also runs
  without it.
- **At prediction:** `predict_rna.py` and `fleet_predict.py` read no profiles; there is no JSON key, and
  `--dump_chemmap` stops a run whose features carry one. No evaluation set carries a store, so evaluation runs
  without it too.

## 7. Check that conditioning took effect

1. **Read the featurizer log** of each run (`predict_rna.py` stdout, or each member's log under `fleet_predict.py`):

   | Input | Log line | Check |
   |---|---|---|
   | CSV templates | `Multi-template CSV: chains=[...], max_slots=<k>, n_templates=<n>, slot_mask=...` | `<n>` = the slots you expect; `produced no valid slots ... Running unconditioned` means none |
   | CSV templates, `template_gate: eval` | `[PerChainTemplateFeaturizer] gate column n_aligned_k absent in <file>: ... pass NO slot (warned once)` | a CSV without gate columns (JohnTBM, `build_template_csv.py`) got no template |
   | `template_cif` | `Template from <file>: <k> slot(s), <n> mapped tokens` | `<n>` = residues you meant to pin |
   | both | `Both template_cif and template_csv_files were supplied ... ignoring template_csv_files` | the CSVs were dropped |
   | contacts | `Contact map: <a> in-contact, <b> far-apart, from <n> pairs (<m> mapped, <u> unmapped)` | `<u>` = 0 |
   | secondary structure | `secondary_structure: <n> base pairs as contacts` | `<n>` = pairs in your dot-bracket |
   | atom templates | `Atom template slot <s> from <file>: <n> atoms matched across <m> residue mappings` | `<n>` > 0 in every slot, as predicted |
   | summary | `Conditioning: templates=<k>, contacts=<c>` (or `distogram_pairs=`, or `unconditioned`) | features built, not features used |
   | checkpoint | `Checkpoint config: embedded: <n> of <m> flags applied` (or `sidecar <path>`) | the config was found |

2. **For `fleet_predict.py`, read what each member received:** `$OUTPUT_DIR/_inputs/<id>.json`, then that member's
   log lines above. The harness rewrites the JSON, so check the log, not only the JSON you wrote.
3. **Check that the model reads the channel:** the checkpoint must follow that input (section 2) and the switch must
   be on (`enable_3D`, `enable_contact`, inject mode). A Protenix v1 checkpoint with `enable_3D False` and another channel
   on logs `Template embedder: --data.template.enable_3D is False but ...`: fix the flags.
4. **Measure obedience on the outputs:**
   - contacts: `python scripts/conditioning/contact_satisfaction.py --input-json my_target.json <structures> --out
     sat.tsv` scores each pair as the model was trained (per pair type: 12 A, 10 A nucleotide-ligand, 4 A within a
     ligand; far-apart pairs above 60 A; weight-0 pairs reported apart; `--per-pair pp.tsv` for one row per
     structure and pair). It does not read `secondary_structure`;
   - `template_cif`: `python scripts/evaluate_constraints.py --input_json my_target.json --predictions_dir
     output/my_target` gives the C1' RMSD to the template after superposition (its contact score ignores `weight`;
     use `contact_satisfaction.py` for contacts). For a near-identical template CIF, the TM-score to it with
     `benchmark/scoring` (`cd benchmark && python -m scoring.score pair --model /abs/pred.cif --reference
     /abs/template.cif`; [evaluation.md](evaluation.md) section 4); that scorer withholds every metric below 0.85
     sequence identity or coverage (`benchmark/scoring/score.py`), so it gives nothing for a homolog;
   - CSV or homolog templates: the obedience the selection code uses, USalign C1' TM of one predicted chain to the
     chain's slot-1 template, normalised by the template. The alignment is sequence-independent, so read it as a
     diagnostic, not a benchmark TM. Needs `$NUCLEO_USALIGN` or `USalign` on `PATH`, and the
     prediction as PDB (`predict_rna.py` writes one beside each CIF). A `.csv.gz` (as `mmseqs_one.py` writes) is
     read as is:

     ```bash
     cd scripts/rna_predict_select && python -c "import selection as S; \
       print(S.chain_obedience_tm('/abs/pred.pdb', 'A', '/abs/A.templates.csv'))"
     ```

   - secondary structure: pair F1 of each prediction's canonical DSSR base pairs (`$DSSR_BIN`) against your
     dot-bracket; `scripts/rna_predict_select/rna_detectors.py` (`dssr_all`, `parse_dssr_pairs`) reads the pairs, and
     no shipped script computes the F1;

   - atom templates: no script; by hand, the RMSD over the revealed atoms after superposing on them, with and without
     the template.
5. **Compare with controls on the same seeds and the same runner:** a blank-template arm for templates, the
   no-contact run for contacts, a decoy arm for atom templates. An effect counts only if it scales with the input's
   content. `predict_rna.py` and `inference_rna.py` default to different triangle-attention kernels, so do not mix
   their outputs across arms.

## Rules and pitfalls

- **Check conditioning where the model reads it.** A sibling key can win by precedence (`template_cif` over
  `template_csv_files`) and a misspelled key is ignored without a warning; read the log lines, not the JSON.
- **Give each input to a checkpoint trained to use it.** An untrained channel is a no-op at best; where its weights
  are small but nonzero it adds noise.
- **Leave untemplated residues empty, never at 0, 0, 0.** A zero coordinate is a real coordinate and pulls the residue
  to the origin; leave the CSV cell empty or drop the residue from the CIF.
- **Keep template numbering in step with the query.** Rows are keyed by residue number; trimming or extending the query
  without renumbering shifts every template.
- **Spend slots on distinct conformers, never on padding.** Duplicating a template only re-weights it, and chain labels
  carry no meaning across PDB entries; cluster candidate chains by RMSD and take 1 to 4 representatives.
- **Use per-chain templates for folds, a shared slot for arrangements.** Only chains in one slot convey inter-chain
  geometry; co-slot only bodies whose relative position you know.
- **Prefer CSV templates for anything but an identical, identically numbered template.** `template_cif` maps by
  number only, and a template that covers much less than the chain is often ignored.
- **Judge a template by obedience to it, and accuracy separately, never by pLDDT.** The confidence head reads
  agreement with the template as low error, so a template raises pLDDT without raising accuracy; on multi-chain
  targets a prediction can obey each chain's template and dock the chains wrongly.
- **Strong obedience is imposed, not predicted.** When a template or atom template sets an arrangement, report it as
  an input; hedge with more than one donor when the donor is uncertain.
- **A strong MSA can override contacts that contradict its fold.** To let contacts control a region, run MSA off on a
  checkpoint that reads templates and contacts, keep the 3D template elsewhere and leave that region (whole domains)
  empty in the CSV: pLDDT holds up better than with MSA off and no template. Docking contacts between chains do not
  compete with the MSA and can work with it on.
- **Feed predicted contacts sparse.** The model was trained on exact contacts and over-trusts them: give the top
  pairs only, and no far-apart pairs you do not know.
- **On RNA-only fleet members your chain letters shift.** `fleet_predict.py` re-letters the RNA chains from A for
  `rnaonly` members and rewrites only `template_csv_files`; `contact_pairs`, `secondary_structure` and `template_cif`
  mappings keep your letters.
- **Vary one aspect at a time and pin the rest.** An unconditioned component is not neutral (a protein without its
  MSA or a template folds badly), so leaving it free confounds the comparison.
