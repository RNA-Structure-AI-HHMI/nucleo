# Agentic Folding playbook

Decision rules for an agent that predicts an RNA (or RNA complex) structure and selects five models. Each rule
states the method and, after "Why:", the reason. This file holds the rationale; formats, flags, scripts and
checkpoint facts are in `REFERENCE.md`, and each rule points there instead of restating them. Site paths and tools
come from environment variables (REFERENCE section 1). Rule ids are stable; cite them in run logs.

A rule tagged "(tool: <path>)" names the script that implements it (flags: REFERENCE section 10; status: REFERENCE
section 16). Where a rule names a tool this release does not ship, write the step per run under the run's
`scripts/` and validate it (SCO-07), or skip the rule and log that it was skipped.

## Skills

Each skill is a `SKILL.md` (YAML frontmatter: `name`, `description`) that any coding agent can read.

| skill | file | what it does |
|---|---|---|
| predict-and-select | `agentic/skills/predict-and-select/SKILL.md` | this playbook end to end: research, MSA, templates, pool, scorer, gates, selection, relax |
| motif-screen-and-steer | `agentic/skills/motif-screen-and-steer/SKILL.md` | screen a pool for a local motif or feature, then steer toward it (section 8) |
| review-package | `agentic/skills/review-package/SKILL.md` | ChimeraX scene bundle plus the expert brief (section 10) |
| casp-format | `agentic/skills/casp-format/SKILL.md` | CASP submission formatting and checks only (section 11) |

## Glossary

- **fleet**: the Nucleo CASP fleet, the five-checkpoint ensemble `fleet_specs/nucleo_casp_fleet.yaml` (PDB-1,
  PDB-2, Distilled-1, Distilled-2, Distilled-3); each checkpoint is a **member**.
- **arm**: one prediction configuration in a campaign (model set + MSA mode + template source + conditioning). Its
  rows are labelled in the pool so selection can tell arms apart.
- **cell**: the pool rows from one member under one conditioning mode. Confidence is comparable within a cell, not
  across cells.
- **pool / bundle**: every prediction of a campaign / the five shipped models.
- **BASE**: the frozen automated baseline bundle: each member's best model by pLDDT, top 5
  (`fleet_top_5_by_plddt`). Never edited.
- **EXPERT**: the agent's bundle: admissibility gates (section 6), then the open policy or a recorded alternative.
- **Open policy**: the EXPERT selection policy (`selection.open_top5`). Multi-chain pools first pass an assembly gate.
  With at least one TRUST templated chain: the top 3 of the per-member best-by-pLDDT models plus the 2 models from
  template-fed members most obedient to their TRUST templates. Without one: the top 5 of the per-member best.
- **obedience**: TM of a predicted chain to the template it was fed (template-normalised).
- **TRUST / SUSPECT**: the per-chain template verdict (TPL-07). TRUST: the chain gets templates and obedience
  picks. SUSPECT: the chain gets no template (a blank CSV) and no obedience picks.
- **rMSA**: the RNA MSA pipeline (Rfam, blastn against nt, cmsearch) run as a scheduler job; the MSA source the
  checkpoints were trained with.
- **JohnTBM templates**: templates from an automated sequence-similarity search over the PDB; their per-chain CSV
  format (C1' coordinates per slot, no identity columns) is what the fleet was evaluated on. The search tool is not
  part of this release; its CSVs for the evaluation targets are (REFERENCE section 13).
- **MMseqs templates**: template CSVs in the dataset MMseqs pipeline's format (one target:
  `scripts/templates/mmseqs_one.py`). They carry per-slot identity and coverage columns, which Nucleo post-CASP's
  `template_gate: eval` reads.
- **Nucleo post-CASP**: the single checkpoint (`fleet_specs/nucleo_post_casp.yaml`), an option, not the default.
- **contact specialist / atom template and contacts specialist**: the two specialist checkpoints
  (`release_data/checkpoints/specialists/contact.pt`, `atom_template_contacts.pt`; REFERENCE section 8).
- **Default training recipe**: the repo's training and architecture defaults (ContactMapModule on, `empty_returns_zero`
  true). Legacy checkpoints without a config need a profile to load under them (REFERENCE section 8).
- **pLDDT**: predicted per-atom lDDT (higher is better). **pTM / ipTM**: predicted TM-score from the PAE head, whole
  structure / inter-chain only. **gPDE**: global predicted distance error from the PDE head (lower is better);
  `chain_pair_gpde` is its interface form.
- **ITT**: inference-time training: a short overfit of one checkpoint on one example to move a local geometry.
- **RNet-SS**: RibonanzaNet secondary-structure predictor, used by the de novo contact arm (ESC-04).

## 0. Inputs and run discipline

Input sourcing is separate from `mode`. In **reproduction mode** the MSAs and template candidates come staged per
target (the inputs the benchmark cells ran on: one rMSA per RNA chain, the JohnTBM and MMseqs per-chain CSVs); a
reproduction run is a `benchmark` or `eval` run. In **new-target mode** the agent builds them (rMSA job, MMseqs
search, the user's own template CSVs) and `mode` is usually `real`. New-target mode is available and has not been
benchmarked.

- **GEN-00** Inputs: `sequence` (or per-chain FASTA), `description` (one line), `mode` (`real`, `benchmark` or
  `eval`), `leakage_cutoff` (template legality date; for a real target the run date unless the user names one; for
  benchmark and eval runs the run's fixed cutoff), `out_dir`, optional `pool_dir` (an existing pool to rescore
  instead of predicting). Ask once for anything missing. Why: mode and cutoff decide the web knowledge cutoff and
  template legality.
- **GEN-01** Confirm length, alphabet and stoichiometry before anything else; convert T to U on RNA chains only (DNA
  chains keep T). Why: the description is the only framing, the rest is researched.
- **GEN-02** Stop and ask at these points and at those a skill's own Stop and ask section adds, and run unattended
  between them, logging every decision:
  - before any GPU use, confirm the campaign shape: model set (fleet or Nucleo post-CASP), MSA, template source, pool
    size, optional arms (MSA-off, de novo contact arm, escalation);
  - when a gate empties the pool or every model fails one (SCO-08);
  - before any CASP formatting or submission step;
  - when a source or file cannot be fetched, outside `benchmark` and `eval` mode (RES-06).
  Why: nobody is watching between these points, and these decisions cannot be guessed or undone.
- **GEN-03** Keep a run directory a reviewer can re-run without the chat:
  - the brief with an append-only correction log, and the scorer spec;
  - every derivation as a file under `scripts/` (no inline heredocs);
  - inputs, the pool, the scored table;
  - `picks/base` and `picks/expert` with rationales;
  - RESULT and PROVENANCE.
  Why: the record is the deliverable.
- **GEN-04** Use the exact domain metric (`benchmark/scoring`, DSSR, OST, Phenix) for every claim; label any proxy as
  triage and re-measure before concluding. Why: proxies have reversed conclusions.
- **GEN-05** Before saying "X made no difference" or "X is impossible", confirm X reached the model (REFERENCE
  section 9) and read the code. Why: ignored fields and misread errors look like real mechanisms.
- **GEN-06** Do not delete files during unattended work and never commit, tag or push unless asked in that turn. Why:
  deletions are irreversible and commits are the user's call.
- **GEN-07** No compute on login nodes; shard batch work (scoring, relax, detectors) as scheduler arrays with one
  thread per worker. Why: shared nodes degrade and unpinned threads contend. Every CPU job sets its thread counts first
  (`OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `OPENMM_CPU_THREADS` = the job's slots / workers),
  and processes x threads never exceed the job's slots (`-n`): a pool of N workers gets slots / N threads each; the
  safe default is one parallel layer (N processes x 1 thread, or 1 process x all slots). Never size a pool from the
  node's core count.

## 1. Research

- **RES-01** Web research is on in every mode. On benchmark and eval runs it keeps to a knowledge cutoff: use only
  sources released before `leakage_cutoff`, never the target's own entry, its paper or a later structure of it, and
  list every source with its date in `PROVENANCE.md`. Read the biology, never fetch the answer. On an eval run phrase
  the description as a realistic user would, never as the deposited title. Why: the title leaks the answer.
- **RES-02** First search local prediction archives and dataset sequence tables for the exact sequence, ignoring VCS
  ignore rules; on benchmark and eval runs drop any hit that is the target's own entry or its ground truth and log
  the drop. Why: earlier predictions often sit outside version control, and on a blind run an exact match is the answer.
- **RES-03** Classify provenance (natural, in-vitro selected, de novo designed, engineered construct) and the three
  axes (structural anchor, ligand, chain composition) before planning. Why: the class sets MSA, template and selection.
- **RES-04** Align the sequence to the named references and the family model before trusting the description. Why:
  constructs can have a named domain engineered out.
- **RES-05** Run a directed literature search (within RES-01's cutoff on benchmark and eval runs) (construct name,
  ligand + aptamer, design series or
  lab, gene and organism) and read the figures and tables of the top hits for the sequence and secondary structure.
  Why: measured on 18 targets it found the primary paper for 17.
- **RES-06** Try open-access routes before calling a source inaccessible, and ask the user for a file you cannot
  fetch rather than substitute a weaker source. Why: most "missing" sources were open. In `benchmark` and `eval` mode
  nobody can supply it: record the source as unavailable, say which decisions it would have informed, and continue
  (in the benchmark two runs stopped for a paper no operator would stage).
- **RES-07** Classify each paper match as exact molecule, conserved motif or none; only the same or a close molecule
  earns a template, a family homolog only informs scorer clauses. Why: a homolog is a constraint source, not a graft.
- **RES-08** Write one living brief:
  - identity, class, mechanism, stoichiometry;
  - constraints tiered as experimental / inference / model / guess;
  - candidate template parents with identity and release date;
  - fold-uncertainty axes (what could plausibly differ between models).
  Why: downstream choices must trace to evidence of known strength.
- **RES-09** Record the exact family term depositors use in titles (e.g. xrRNA, group II intron) as a template
  search key. Why: the ideal template is often findable by family term when sequence search misses it.
- **RES-10** For conserved structured families (introns, rRNA, tRNA, RNase P, SRP, tmRNA) transfer the comparative
  covariation secondary structure to target numbering as the paired-element map (procedure: REFERENCE section 13,
  a per-run script); skip it for designs and SELEX aptamers. Why: an exact-family covariation structure
  beats a diverged 3D alignment for pairings.
- **RES-11** Do not count covariation in a CM-aligned MSA as support for pairs of the structure the CM was built on.
  Why: the aligner writes its own structure into the columns.
- **RES-12** Identify a designed or sequence-novel RNA's parent by same-tool MFE secondary-structure topology, not
  3D TM of your prediction against solved structures. Why: prediction-vs-solved TM is near-random there.
- **RES-13** Map each residue number from a paper or expert by the single offset that reproduces every named residue
  identity, confirm it with the source, and score the literal range when a name and range disagree. Why: numbering
  frames differ and a one-landmark check passes wrong offsets.
- **RES-14** Map a described ligand to its exact CCD code (adenosine ADN vs adenine ADE vs AMP / ATP). Why: the atoms
  and valid restraints differ.
- **RES-15** Classify each restraint by evidence class and as APO-VALID, HOLO-ONLY or AMBIGUOUS in the restraint
  table itself; ask early whether the molecule is rigid between apo and holo (if so, holo restraints gate). Why: a
  holo-only restraint on an apo model forces a state the molecule may not adopt.
- **RES-16** If the fold needs an obligate partner (protein, ligand, second RNA), add it to the input. Why: a
  partner-dependent fold does not form partner-free and no check catches the absence.
- **RES-17** Never call a documented fold impossible from MFE; write a negative as "not found by <search>" with a
  falsifier; cite papers by title only. Why: MFE is not authoritative and hallucinated citations ship.
- **RES-18** Finish research before freezing the scorer or launching production arms; anything earlier is a probe to
  rebuild, and every correction is grepped through all artifacts. Why: artifacts frozen early miss later findings.
- **RES-19** Route by what research found (REFERENCE section 13): a legal same-molecule structure makes the chain
  TRUST; an exact or motif match with no legal structure becomes pocket and SS clauses plus contact candidates; an
  embargoed design gets SS conditioning and no template hunt. Why: effort goes where it can pay: designs to SS
  conditioning, aptamers to molecule identification.

## 2. MSA

- **MSA-01** Use rMSA for natural RNA chains: the site's cache first, else the rMSA scheduler job (REFERENCE section
  14); no other source and no cloud fetch. For designed or SELEX chains a query-only MSA is the default, with an
  rMSA run only when research finds natural homologs. Why: each checkpoint scores best with its training-time MSA
  source, and designs usually have no homologs to find.
- **MSA-02** Canonicalise each MSA (REFERENCE section 14) and round-trip it through the parser. Why: a malformed a3m
  gives a 0-structure exit 0.
- **MSA-03** Stage one MSA file per physical RNA chain (REFERENCE section 3), a query-only a3m where there are no
  homologs. Why: the fleet aborts on a missing per-chain file, and a depth-1 a3m behaves as MSA-off.
- **MSA-04** Give every protein chain an MSA (`unpairedMsaPath` on its `proteinChain`; tool:
  `scripts/msa/protein_msa_one.sh`, which sends the sequence to the public ColabFold server); run single-sequence
  only as a labelled arm (REFERENCE SE-03). Why: RNA-finetuned checkpoints misfolded the
  protein without one on 3 of 4 measured complexes, and MSA-off arms skip the protein-MSA check silently.
- **MSA-05** The deployed fleet is MSA-on in every member; when provenance makes MSA usefulness uncertain (designs,
  SELEX), add an explicit MSA-off arm. Why: MSA-off folds are not in the default pool, and MSA hurt on in-vitro evolved
  and designed RNAs.
- **MSA-06** Measure each protein chain's fold before the production pool: TM against a pre-cutoff homolog over at
  least 3 samples, by both normalisations; far below ~0.5 is misfolded (fix it with a protein MSA, or a token
  template with CA renamed to C1', which costs a slot), 0.85 or more leave it; then gate picks on the measured
  protein TM. Why: every selection signal is RNA-only, so a misfolded protein ships unseen. When the only homolog is a
  divergent family member (sequence identity below ~40% to the target protein), its TM is agreement, not accuracy:
  do not apply a fixed 0.5; reject only picks far below the pool's own median homolog TM (judgement default: more
  than 0.15 below), use it as an agreement signal among the rest, and add the co-slotted protein + RNA homolog
  assembly arm when one exists (step 5). Why: measured on 9K2Z (IscB, homolog 8CSZ): a fixed 0.5 gate passed 0 of 28
  models and the run shipped nothing, while a run using the homolog TM as an agreement check shipped 0.517.

## 3. Templates

- **TPL-01** The template source follows the model set:
  - fleet (default): JohnTBM-format CSVs, `template_gate: none`; in reproduction mode the staged JohnTBM CSVs, curated
    per TPL-02 to TPL-11; in new-target mode slots built from verified structure files
    (`scripts/templates/build_template_csv.py`) or the user's own CSVs in that format;
  - Nucleo post-CASP: MMseqs-format CSVs through its eval gate (tool: `scripts/templates/mmseqs_one.py`, which needs a
    `build-db` WORK dir); without one, run the template-free spec `fleet_specs/nucleo_post_casp_tplfree.yaml`;
  - TRUST / SUSPECT applies to both sources.
  Why: the eval gate passes no slot from a JohnTBM or agent CSV (REFERENCE SE-11), and agent CSVs scored below MMseqs
  on an earlier single checkpoint.
- **TPL-02** Search three prongs and curate the union (mechanics: REFERENCE section 13):
  - sequence: the JohnTBM candidates (staged in reproduction mode) and the `scripts/templates/mmseqs_one.py` hit
    table, plus the near-identity prong judged by its margin over a shuffle null and its ceiling (a per-run script
    over the MMseqs database's sequences, REFERENCE section 13);
  - title: the family term and the design or molecule name, searched in PDB entry titles on the web (entries released
    before `leakage_cutoff`);
  - direct scan: library chain sequences for a conserved core or a distinctive 14-21 nt stretch; for large
    families also enumerate by length band.
  Why: the prongs return disjoint hits, and the sequence prong is blind to chimeras, longer homologs, fragments and
  circular permutations.
- **TPL-03** Date-gate every candidate on release date before `leakage_cutoff` at every identity level, applying the
  drop yourself when a tool only flags. Why: a post-cutoff homolog of any identity leaks.
- **TPL-04** Never exclude a legal pre-cutoff structure for high identity or for being in training; exclude only
  the target's own structure. After the brief, also audit the candidate list for any entry at >= 0.95 identity over
  >= 0.9 coverage and confirm each is pre-cutoff; log every drop. Why: a legal high-identity structure is the ideal
  template, and training membership is disclosure, not leakage.
- **TPL-05** Treat a title or substring match as a candidate until the molecule and fold are verified; check which
  chain of the entry is the RNA; drop hits that match only a crystallization scaffold, tag or linker. Why: name
  collisions, wrong chains and scaffolds put wrong folds in the list.
- **TPL-06** Never infer "no template" from "designed"; grep only distinctive identity tokens (the molecule, design
  or series name), never generic ligand or class words, curate each hit as the same molecule, and TRUST a
  same-molecule sibling. Why: designed targets can have a deposited sibling, and generic words return thousands of
  unrelated entries.
- **TPL-07** Decide TRUST or SUSPECT per chain in gate order: a legal same or close molecule -> TRUST; else deep MSA
  (>= ~1300 seqs) -> SUSPECT; thin (<= ~100) -> TRUST; in between, default SUSPECT unless a verified family member
  covers the fold (most of the chain in one structure). Measured on 4 IscB / TnpB targets (three template members,
  45 predictions per arm, same MSA and seeds): this order picked the better of blank vs family templates on
  all four; 9K2Z (222 seqs, partial family member covering 0.65 of the RNA) lost with templates (pool mean TM 0.258 vs
  0.376 blank), 9LEC (300 seqs, close molecule) gained (0.575 vs 0.261). Record verdict, depth and reason in the
  brief. Model
  agreement or obedience is not a TRUST signal. Why: a deep MSA already pins the fold and a bad template hurts there,
  and the model confidently obeys a coherent but wrong template, so it cannot gate itself.
- **TPL-08** A SUSPECT chain gets a blank template CSV (`mmseqs_one.py --blank_chains`, or a header-only CSV) even
  when the search found a candidate; this overrides the template-search eval protocol, which reports such candidates
  for later analysis. Why: feeding SUSPECT deep-MSA chains cost up to -0.44 TM per target (measured on 4 targets).
- **TPL-09** A TRUST verdict may end with no template; take an orphan's prior from its design fold, chemical mapping
  or contacts. Why: availability is not efficacy.
- **TPL-10** Use similarity scores as a soft ordering only, never as a prefilter that drops a verified family
  member, and never rank candidates by similarity to the model's own prediction. Why: the ~0.5 band holds many wins and
  self-similarity favours wrong folds.
- **TPL-11** Feed the curated family as multi-slot templates: every verified, legal family member you found, whichever
  prong found it, up to 4 in total across all chains (REFERENCE SE-01). Drop only coordinate-identical copies (the same
  coordinates under another chain or entry id) and wrong-state templates (apo/holo, pre/post-catalytic, open/closed);
  fewer than 4, or none, is normal: never pad (tool: `scripts/templates/build_template_csv.py`, slots in the curated
  order). The ideal template sat at rank 4 on 3 targets, an unrelated template is worse than an empty slot, a
  wrong-state template is wrong exactly at the site of interest, and close but distinct chains of the same molecule
  help: on SAMURIHOLO four chains of 9FN2 / 9FN3 (0.6-3.3 A apart) gave open-policy best-of-5 TM 0.757 vs 0.667 with
  9FN2_A alone (same inputs and seeds). Feeding only JohnTBM's first slot is not curation: on 9CFN a run that named 6D3P
  and 7JJU as legal family structures but fed 6D3P alone reached 0.377, where a run that fed both reached 0.459. Build
  each curated slot from the template's structure file (aligned residues only), not from JohnTBM's row for the same
  chain, which is gap-filled, smoothed, noised and aligned its own way: on 9CFN the JohnTBM 6D3P row in place of the
  structure-built one gave PDB-2 mean TM 0.325 vs 0.403 (15 predictions per arm, same MSA, seeds and GPU); blanking only
  its gap fills recovered to 0.387. Slot order made no difference. JohnTBM's uncurated five slots, fed as written, stay
  the fleet default.
- **TPL-12** Build each chain's CSV on the exact input sequence (REFERENCE section 4; tool:
  `scripts/templates/build_template_csv.py`; the staged JohnTBM CSVs are already one per chain). Why: rows are matched
  by
  ID and zero is a valid coordinate.
- **TPL-13** Multi-chain targets:
  - split whole-complex templates by chain and replicate monomer templates to every copy;
  - use per-chain slots only for independent folds;
  - use a unified slot or slot groups (from one real structure) when the arrangement is the question.
  Why: per-chain slots carry no inter-chain geometry.
- **TPL-14** When a template covers only one domain, also run template-free cells and keep one template-free
  unconditioned model in the bundle. Why: a partial template pins one domain and suppresses assembly of the rest.
- **TPL-15** Spend template coverage on what the model cannot fold from sequence, not on a scaffold it folds
  reproducibly, and do not template a bare parent that lacks the target's appended elements without a
  template-off control. Why: scaffold rows buy nothing and a bare parent can break the interface it lacks.
- **TPL-16** Do not reject a template because its bare TM is below the pool's, or judge one on a chain < ~25 nt by
  TM; let confidence within its cell decide. Why: sub-pool templates can still lift the result and short-chain TM is
  noise.
- **TPL-17** Before relying on a template for a tertiary motif, smoke-test (~10-20 samples per member) that the motif
  forms on that checkpoint. Why: obedience to tertiary motifs differs by checkpoint and lDDT hides a missing motif.
- **TPL-18** Control every template ablation with a blank-template arm (pathway on, no content) run through the
  single-checkpoint runner (REFERENCE SE-14). Why: the pathway alone moves predictions, and the fleet turns an all-blank
  run template-off.
- **TPL-19** On holo targets, run arms with and without the template and check ligand RMSD too. Why: a template can fix
  the pocket at unchanged TM.
- **TPL-20** A supplied JohnTBM CSV without `template_id_k` columns cannot be dated or curated (TPL-03): feed it as
  written only as the fleet default, and take every curated slot from a structure file found by the MMseqs hit table,
  the title search or the literature (TPL-11). In the evaluated runs an agent could also run the JohnTBM search
  itself, whose output names each `template_id`; that tool is not part of this release. Why (measured): agents rejected
  ID-less JohnTBM sets on most targets, which lost 0.11 TM on 9CFN, where the fleet fed them.

## 4. Pool

- **POOL-01** Drive the Nucleo CASP fleet (`nucleo_casp_fleet`, JohnTBM-format CSVs, `template_gate: none`) by
  default; Nucleo post-CASP is an option (TPL-01, SEL-08). Why: the workflow's gates and selection were calibrated on
  fleet pools, and the open policy does not fit a single checkpoint.
- **POOL-02** Default budget: 5 members x 3 seeds x 5 samples = 75, no relax at prediction time; pass seeds
  explicitly (REFERENCE SE-06). Why: the runner's own seed default differs from the measured budget, and relax belongs
  after selection.
- **POOL-03** Count tokens and atoms first and size timeouts and GPU memory from them (REFERENCE SE-31). Why: large
  targets time out or run out of memory and return partial pools.
- **POOL-04** Preflight every chain: input sequence, MSA query and template rows identical in sequence, files
  present under the names the fleet resolves (tool: `scripts/rna_predict_select/preflight_input.py`). Why: a chain whose
  MSA or template was built for another sequence runs without any error.
- **POOL-05** Smoke one seed x one sample on the exact production path, check the conditioning log lines (REFERENCE
  section 9) and the template region, then fan out. Why: an offset bug found at sample 1 is not paid for across the
  pool.
- **POOL-06** After every run, assert structures per member = seeds x samples and read each `ERR/` directory; record
  what landed on disk. Why: runners exit 0 with missing samples.
- **POOL-07** Build `pool.tsv` from the runner's own PDB files in place (tool:
  `scripts/rna_predict_select/build_pool.py`, one `--run SPEC OUTPUT_DIR` per arm); write each run to a fresh output
  directory. Why: selection reads confidence from the JSON beside each structure, and stale or duplicated files
  contaminate ranking.
- **POOL-08** Keep every compared arm on one GPU type and record the device name. Why: GPU type shifts coordinates ~5 A
  while scores hide it.
- **POOL-09** Never enable inference dropout (REFERENCE SE-04). Why: it applies real training-rate dropout.
- **POOL-10** Exclude rnaonly members from any pool with protein, DNA or ligand chains, and check every pick carries
  every expected chain. Why: rnaonly members drop non-RNA chains and then rank high.
- **POOL-11** Do not raise samples as a catch-all; spend extra compute on reranking or a new conditioning axis. Why: 20x
  seeds lifted the oracle +0.045 TM but the shipped top-5 only +0.009.
- **POOL-12** Keep the raw pool and its full metrics table until the deliverable is final. Why: late directives are met
  by re-ranking, not new inference.

## 5. Scorer

- **POOL-13** When a close-molecule template is fed (same molecule or near-identical parent, local identity >= 0.9
  over >= 0.8 of the chain), add the template-forward arms: the atom template and contacts specialist with soft
  3D-token templates and MSA on, and each curated template alone through the template members; one pool, EXPERT
  only. The close-molecule limit is a judgement default, not measured. Evidence for the arms: runs with
  template-forward pools held better models on 9LEC (pool best 0.846 vs 0.762 without; near-identical parents
  9L0R / 9LMF) and 9LIQ (0.929 vs 0.794; IscB complex), and the recipe gained +0.084 TM on IscB / TnpB / xrRNA
  targets during development.
- **SCO-01** End the brief with a scorer spec (REFERENCE section 11) plus `function_critical`. Author physics gates plus
  at most one validated, research-named class-defining clause; only near-certain covariation or catalytic constraints
  may be hard gates, hypotheses stay flags. Why: the open policy ranks by confidence, motif-aware ranking was net <= 0,
  and a detector zoo adds noise.
- **SCO-02** Give a function-determining interaction (mutation abolishes function) its own gate with threshold = all
  positions, gate its partner's readout too, and run the `function_critical` audit on the relaxed shipped files: a
  non-zero exit means do not ship (a target with none: `[]` plus `function_critical_reason`). Why: an aggregate N-of-M
  gate can pass without the one interaction that matters.
- **SCO-03** Translate "unpaired" in an SS diagram as "not in a canonical helix", never "exposed". For aptamers,
  SELEX products and designs without a trusted SS, require every unpaired nucleotide outside a terminal loop to be
  engaged: a tertiary pair to a non-neighbour (|i-j| > 1) or a non-neighbour stack (stacking on i±1 does not count),
  with relative SASA <= 0.30 as supporting evidence only (tool: `scripts/rna_predict_select/unpaired_engagement.py`,
  column `n_dangling_exposed`). Why: measured on 1
  target, 0% of correct-SS vs 37% of wrong-SS models had a dangling site nucleotide, and SASA alone does not
  separate them.
- **SCO-04** When the brief names a tertiary organizer (docking, receptor, lobe-lobe), add a site-proximity clause
  between the two residue sets (under ~3 A is collapse) (tool: `scripts/rna_predict_select/site_proximity.py`). Why:
  pair-only clauses
  cannot see whether two domains actually pack.
- **SCO-05** Detect pairs, multiplets and stacks with DSSR plus typed donor-acceptor H-bonds (<= 3.5 A) at the exact
  register; stacks need near-parallel planes (< ~30 deg). Why: distance proxies and register-blind detection over-call.
- **SCO-06** Write distance criteria as two-sided windows with a vdW floor (e.g. 2.9-4.5 A for a zero-length
  crosslink), and OR alternative crosslink partners. Why: one-sided cutoffs reward interpenetration.
- **SCO-07** Validate every detector on a reference or known structure (self-score is perfect, the feature is
  recovered) and make it raise or write NA on tool failure; confirm DSSR actually ran (REFERENCE SE-16). Why: a failed
  tool read as "feature absent" produces confident negatives.
- **SCO-08** Check a gate that passes nearly all or nearly none of the pool before trusting it; an empty gate is
  first a brief or detector error (stop and ask, GEN-02), and only a verified function-critical gate that never
  fires is an escalation signal. Why: self-satisfying and broken gates look like results.
- **SCO-09** Assert the scored table has one row per prediction, unique ids across pools; on multi-chain pools
  write clause positions as `[chain, resid]` and check clause values per chain. Why: the scorer drops structures it
  cannot parse (it prints only a count), and a position without its chain is ambiguous.
- **SCO-10** Validate every correspondence map (template, reference, RMSD window) by sequence identity at the mapped
  positions, exclude legitimately mobile regions from the window, and state the window with every number. Why: a map
  one residue out inflates every RMSD, and a window over a mobile tag makes a good core read as bad.

## 6. Selection (admissibility first)

- **GATE-01** Gate every candidate on physical and experimental admissibility before any confidence ranking. Why:
  confidence was anti-correlated with admissibility on 2 unrelated targets.
- **GATE-02** Apply gates by filtering the scored table, then run the frozen policy on the survivors, and state the
  confidence the gates cost (REFERENCE SE-17). Why: the open policy ignores `gate_pass`, and restricting input keeps
  BASE honest.
- **GATE-03** Derive gates from stoichiometry and experimental method (scaffold-assisted cryo-EM: guest termini in
  span; imposed symmetry: identical protomers; crystal: lattice artifacts). Why: this is free information confidence
  does not see.
- **GATE-04** Multimers: the open policy's assembly gate (each chain within 5 A of another) plus >= ~20 inter-chain
  heavy-atom contacts < 4 A with none < 2.0 A for a real interface (tool:
  `scripts/rna_predict_select/gates/interface_contacts.py`); check protein placement and fold separately (MSA-06). Why:
  confident protomers need not touch, and the assembly gate reads nucleic residues only.
- **GATE-05** Multi-domain targets: a calibrated inter-domain contact floor; conserved scaffolds also need their
  long-range contacts and TM to the scaffold (tool: `scripts/rna_predict_select/gates/assembly_metrics.py`; TM through
  `benchmark/scoring`). Why: Nucleo folds domains but does not reliably dock them, and a perfect local motif can sit
  on a
  broken scaffold. The Rg ratio to 5.5*N^(1/3) is a FLAG, never a gate (record it; outside 0.82-1.01 asks for a look,
  not a rejection): two eval references sit outside that window themselves (9K9J 1.058, TAITINTRONFIXIEP 1.106), and as
  a gate it rejected every model of both, including an earlier single checkpoint's 9K9J models at TM 0.93.
- **GATE-06** Screen untemplated segments for orphan residues (> ~5 A from anything outside the segment's own run)
  during selection, calibrated on an experimental structure (tool:
  `scripts/rna_predict_select/gates/orphan_segments.py`). Why: global gates cannot see a dangling strand.
- **GATE-07** Reject backbone chain breaks (O3'-P or C-N > 2.5 A) as a gate for symmetric designs and complexes;
  otherwise keep validity as a flag. Why: breaks wreck those classes, while a blanket validity gate removed good models
  elsewhere.
- **GATE-08** RNPs with closed rings or display arms: reject nonzero Gauss linking number, on relaxed coordinates
  (tool: `scripts/rna_predict_select/gates/linking_number.py`). Why: threading is invisible to pLDDT and clash metrics.
- **GATE-09** State each gate as what it measures, not as proof of the hypothesis. Why: alternative arrangements can
  pass a geometric proxy.
- **GATE-10** Beside every local clause keep a global-fold sanity check (validity, and TM to a trusted scaffold where
  one exists). Why: an interface-perfect model can be globally wrong.
- **GATE-11** Flag compact single-domain folds whose assembly has more than 2 disjoint DSSR helix stacks, as an
  EXPERT-only flag, never a gate (tool: `scripts/rna_predict_select/gates/helix_architecture.py`). Why: folded RNA
  usually stacks its stems coaxially, but this heuristic has not been measured.
- **GATE-12** A physical clash gate (inter-chain, interface, ligand-site or global clash) that empties the pool on raw
  models is first a relax question, not a stop: relax the candidates (CPU), re-measure with the threshold unchanged,
  and stop (SCO-08) only if the relaxed pool still fails. Why (measured): eight large or multi-chain targets (among them
  PLIPOSTCAT, 9JFO, 9Y4J, BCI4POSTCAT, CPOIDIMER and 23VW) had every raw model fail a clash gate, and all eight
  shipped passing bundles after relax and re-gating. The same holds for one member: when a raw clash gate removes
  every model of a member (MOL11BAMHIDIMER: all 30 Distilled-2 models, the member with the highest pLDDT, on the
  < 2 A inter-chain rule), relax that member and re-gate it before selecting without it.
- **SEL-01** Only filters encoding the experiment or plain validity touch BASE; answer-encoding filters (SS, pocket,
  symmetry thresholds) are EXPERT-only, and BASE is never forked. Why: BASE is the honest automated baseline.
- **SEL-02** EXPERT = the open policy on the gated survivors, with obedience measured only against chains marked TRUST;
  on chains under ~25 nt use confidence within the template-fed cell instead of obedience. Why: confidence is the best
  within-target ranker, obedience picks need a trusted template, and TM is unreliable on short chains.
- **SEL-03** Within a member rank by pLDDT; compare members only through the open policy's one-best-per-member rule;
  never pool raw samples across checkpoints otherwise, and never rank by `ranking_score` (outlier flag only, REFERENCE
  section 12). Why: confidence scales differ between checkpoints, the per-member cap is how the open policy bounds that,
  and `ranking_score` is 0.2*pTM on a monomer. The reserved-slot selector (ESC-04) breaks this rule by design; the
  short-bundle backfill keeps it under the open policy and interface-pde (pLDDT within each cell) but ranks some cells
  by pTM under the other policies (REFERENCE section 11).
- **SEL-04** No blanket diversity hedge; hedge ranks 2-5 only across uncertainty axes the brief names, giving each
  axis real spread (interface or variable-region RMSD, not global TM). Why: the blanket hedge was net -0.014 TM.
- **SEL-05** Use obedience only where it agrees with confidence on the target, and keep a confidence pick from every
  member. Why: obedience anti-correlated with accuracy on 5 of 29 targets.
- **SEL-06** Protein-RNA complexes: BASE stays as defined. For EXPERT, gate the RNA core and the protein fold
  explicitly, then within each member pick by interface PDE (`chain_pair_gpde[protein][rna]`, lower is better) instead
  of pLDDT, and order members as the open policy does (tool: `select_picks.py --expert interface-pde --protein-chains A
  --rna-chains B`). Why: protein tokens dominate global pLDDT, interface PDE is comparable only within one cell, and
  ipTM and `chain_pair_plddt` are degenerate or interface-blind on these checkpoints.
- **SEL-07** On designed or engineered RNAs expect pLDDT and gPDE to be confidently wrong; lean on gates, hedging and
  review. Why: measured as miscalibration on 3 designed targets.
- **SEL-08** For a single-checkpoint pool (Nucleo post-CASP) the bundle is the pLDDT top 5 over all seeds and samples
  (`select_picks.py --expert open --gate SUSPECT`, which yields one open-policy pick and backfills the rest by pLDDT
  after the assembly gate); record it as that rule, not as the open policy. Why: the open policy yields one pick from
  one member. With a second member in the table the same command takes each member's top-pLDDT model, the higher first,
  then backfills round-robin across the members, each by its own pLDDT: the member with the higher best model gets ranks
  1, 3 and 5, the other ranks 2 and 4 (record it as the per-member round-robin rule).
- **SEL-09** Treat selection-policy deltas below the seed-swap null (~0.005 best-of-5 TM) as no-harm rules, not
  levers. Why: they sit inside the noise.
- **SEL-10** Do not read a feature's pool frequency as evidence until it is broken down by checkpoint and template
  cell. Why: a common feature can come from one cell and say nothing about the target.
- **SEL-11** Ensemble / two-state targets: each bundle spans the plausible states with a confident anchor in each;
  never split into two maximally distinct clusters. Why: assignment is greedy with no distinctness term.
- **SEL-12** Compare strategies on best-of-5 over the shipped ranks with model 1 the best-supported pose. Why: CASP
  scores best-of-5 and also publishes model 1.

## 7. Optional arms and escalation

- **ESC-01** Escalate (research, conditioning, ITT) only on deploy-time signals: provenance (design, selected
  aptamer, some ribozymes), low pool confidence, wide inter-sample disagreement. Why: no ground truth exists at deploy.
- **ESC-02** Escalation is off on benchmark and eval runs unless the run's campaign shape asks for it. The de novo
  contact arm (ESC-04) is on in benchmark runs: put it in the campaign shape whenever its trigger fires; on eval runs
  it stays off unless the campaign shape asks. Any pool-expanding arm sits behind an explicit campaign-shape flag
  (GEN-02) followed by re-score and re-select. Why: it changes the pool the selection was calibrated on.
- **ESC-03** Score the existing pools (and existing predictions vs any correct reference) for the wanted feature
  before steering; escalate only when a hard gate never fires. Why: the premise failed in 3 of 4 measured escalations.
- **ESC-04** De novo contact arm, an optional campaign arm rather than an escalation (tool:
  `scripts/conditioning/rnet_pk.py`; weights via `NUCLEO_RNET_WEIGHTS`):
  - trigger: a positive design signal (a named design program, series or paper) + single chain + an RNet-SS
    pseudoknot (>= 1 crossing pair, confidence >= 0.5);
  - run: RNet-SS pairs as contacts to the atom template and contacts specialist, MSA-off
    (`fleet_specs/atom_template_contacts_specialist_de_novo_contact_msaoff.yaml`, REFERENCE section 8); build_pool.py
    writes its rows as
    `ITT_contact` (REFERENCE SE-34);
  - select: `select_picks.py --reserve-conditioned 1` reserves one slot for the lowest-gPDE `ITT_contact` model and
    fills the rest with the global pLDDT top 4 after the assembly gate, not the open policy; the run exits non-zero if
    the slot stays empty, and `rationale.md` records the reserve rule. Without the flag every `ITT_contact` row is
    dropped (the log counts them). Why: +0.091 mean TM on 5 designs, 0/5 degraded.
- **ESC-05** Never auto-fire that arm on selected aptamers, ambiguous orphans or multi-chain inputs, and do not skip
  it because the pseudoknot already forms. Why: RNet-SS pseudoknot recall is ~0.30 outside designs, it is unvalidated
  on multi-chain designs, and conditioning repacks 3D around the same SS.
- **ESC-06** Force a register only when validated independently of the brief (covariation, a pre-cutoff crystal
  analog, a confident RNet-SS on a design). Why: the brief's pseudoknot register was wrong on 5 of 6 large targets.
- **ESC-07** Expect conditioning to beat the free pool only if the right fold is missing, the motif is forceable and
  the register trusted; otherwise it is a selection problem. Why: net gain over the research set was about one target.
- **ESC-08** Climb weakest to strongest and stop at the first rung that works: contacts, atom templates, supervised
  ITT. Why: each rung costs more and strips more prior.
- **ESC-09** After a rung fails twice, stop spending GPU and mine existing pools. Why: existing pools often already hold
  models that meet the ask.
- **ESC-10** Treat contacts derived from your own predictions as circular: hedge across interfaces, keep one
  unconditioned template-free model, say so in the method text. Why: self-derived contacts only reinforce the guess.
- **ESC-11** Fine-tuning on a family is a last resort run beside a no-fine-tune baseline with a pre-written revert
  criterion. Why: no family fine-tune has shipped, conditioning and ITT always did.

## 8. Local-feature steering (motif-screen-and-steer)

- **LOC-01** Contacts set proximity and register only; exact base pairs, A-minors and H-bonded motifs need an atom
  template from a donor validated with DSSR; validate any motif definition used for contacts or ITT supervision
  with DSSR on its reference too. Why: contacts are token-level distance terms, and an unvalidated motif definition
  sets a false ceiling.
- **LOC-02** Pick the MSA mode by contact regime:
  - intra-chain forced fold: contacts MSA-off on a contact-trained checkpoint;
  - local steer: keep the MSA and gap its columns at the conditioned positions (tool: `scripts/msa/mask_msa.py`);
  - inter-chain docking: keep the MSA on, use the cross-chain contact specialist, and hedge across configs, since
    it locks the register.
  Why: the MSA washes out intra-chain contacts, while global MSA-off collapses the rest of the fold.
- **LOC-03** Aim each contact at the target pair itself, use >= 2-3 contacts for a pose or ligand site, give ligand
  contacts atom names, and feed predicted maps sparse or down-weighted. Why: single contacts drift and dense predicted
  maps cost lDDT.
- **LOC-04** Send contacts and atom templates only to checkpoints shown to obey them (matched on/off smoke) and keep
  `atom_template_cif` out of fleet inputs. Why: untrained channels are no-ops or noise, and the fleet runs them anyway.
- **LOC-05** Pair an atom template with a token template over the core and motif; use atom templates for local
  geometry only (pocket, flip, pose), never a whole assembly. Why: atom templates alone collapse structures and a
  whole-assembly atom template distorts it.
- **LOC-06** Omit the conditioning block entirely for a no-conditioning control. Why: enable flags do not stop the
  features being built.
- **LOC-07** Spend conditioning where the prior partially forms the motif; for fine ligand control remove the
  ligand's `L*` key from `template_chain_mapping` and use an atom template. Why: conditioning cannot build a motif the
  prior never forms, and the ligand token key overrides the atom template.
- **LOC-08** After steering toward X, re-score native features Y too and put conflicting X and Y in different picks;
  report the enrichment against the unconditioned rate, including when there is none. Why: steering can break the
  core.
- **LOC-09** Do not run strong single atom-template conditioning or coordinate-supervised ITT unattended: each needs
  a human sign-off and a trusted reference that is not the answer. Why: both need a judgement about what to move.

## 9. Relax and validity

- **RLX-01** Relax every model of every bundle you ship, as a separate pass on a superset of candidates; keep the
  unrelaxed BASE files only for the review diff. Why: raw clashscore is ~35-40 vs ~2 after OpenMM.
- **RLX-02** Default relax: OpenMM amber14-all unrestrained, 100 iterations, 20 for RNA <= ~50 nt (REFERENCE
  SE-19); escalate per model (50, 100, 500, 2000) when clashscore stays >= 30 or rises. Why: the gain is stereochemical
  and iteration count is non-monotonic.
- **RLX-03** RNP and ligand complexes: relax the full complex with backbone restraints (GAFF ligand, pocket
  restrained), never the default RNA-only relax (REFERENCE SE-18; tool: `scripts/relax_qc/holo_relax.py`). Why: the
  default strips non-RNA chains.
- **RLX-04** After relax, on every shipped bundle:
  - restore pLDDT into B-factors, ligand atoms too (`scripts/restore_pdb_atoms_and_bfactors.py` keeps HETATM);
  - leave residue 1's 5'-phosphate off (`--drop-5p`; the raw phosphate does not fit the relaxed sugar, and outside
    CASP nothing needs it: dropping it changed lDDT by at most 0.001 and TM-score not at all on 380 shipped models).
    CASP files keep P/OP1/OP2, rebuilt onto the relaxed frame (`casp_build.py --raw`, CASP-02); `holo_relax.py`
    rebuilds it itself;
  - assert the atoms and records written.
  Why: relax zeroes B-factors and strips the phosphate, and copied raw coordinates break bonds.
- **RLX-05** Re-measure every gate, feature and reported number on the relaxed coordinates that ship, and select
  there. Why: relax destroys and creates features.
- **RLX-06** When a selected feature dies in relax, suspect the candidate first; then, after checking the feature is
  clash-free, restrain its heavy atoms stiffly but finitely (flat-bottom, ~200 kcal/mol/A^2), the backbone at ~10,
  non-feature bases free; never loosen the relax globally. Why: global loosening breaks comparability.
- **RLX-07** Arbitrate raw vs relaxed per rank among variants that pass every gate; if none passes, swap in the next
  candidate and re-run all gates (tool: `scripts/relax_qc/arbitrate_relax.py`). Why: OpenMM NaNs, stalls, amplifies bad
  inputs, and is nondeterministic.
- **RLX-08** Fix a relax-inflated base ring or residual bad bonds by replacing the candidate, not by more iterations
  or restraints. Why: the defect is identical at 100 and 2000 iterations.
- **RLX-09** A pick whose relax inverted a ribose centre the raw model had right (it fails chirality only) is
  re-relaxed from raw with the four-centre ribose guard (`runner/postprocess.py::_run_openmm(...,
  ribose_chirality_guard=True)` from a per-run script; `run_openmm_variant.py --chirality-guard` guards C3' only)
  before it is replaced; a slot that still fails is refilled from the same role (the same member's next confidence
  pick, or the next obedience pick) before any global backfill. Why: measured on 9LEC: relax failed all 15
  template-member models, 50 of 61 relax failures on chirality, and the run shipped 0.570 from a pool whose best
  (0.762) was one of its own obedience picks; MOL11BAMHIDIMER's run re-relaxed with the guard and 9 of 9 became
  eligible.
- **QC-01** Run OST stereochemistry (0 bad bonds / angles / clashes) and Phenix clashscore (< 30 required, aim < ~1.5
  relaxed) on the exact shipped files (REFERENCE SE-22; tool: `scripts/relax_qc/bundle_qc.py`). Why: the tools see
  different defects.
- **QC-02** Check all four ribose stereocentres, the 5'-phosphate clearance where a phosphate ships (>= ~3.8 A to
  heavy atoms outside residue 1's phosphate, O5', C5'; a missing one is not a defect), and base-ring planarity where
  it matters (tool: `scripts/relax_qc/bundle_qc.py`). Why: OST and Phenix are blind to all three.
- **QC-03** Ligand targets: count ligand-RNA binding-site clashes (overlap > 0.4 A; a polar N/O pair only below
  2.2 A, a covalently linked residue never) and check ~0 on the deposited holo structure (tool:
  `scripts/relax_qc/ligand_site_clash.py`). Why: OST skips non-CCD ligands and clashscore dilutes pocket clashes.
  Without
  the hydrogen-bond and covalent-link exceptions the deposited 9HRD read 22 clashes.
- **QC-04** Homo-oligomers: glycosidic chi within ~15 deg between protomers at functional residues. Why: a flipped base
  at a functional residue passes RMSD, OST, Phenix and DSSR.
- **QC-05** Never use `has_clash` as a clash check (REFERENCE section 12). Why: it covers inter-chain polymer clashes
  only and reads 0 on any monomer.
- **QC-06** Report a per-model QC table localising each violation to residue and atom, and name for each shipped
  property the check that can see it. Why: a passing gate says nothing about defects it cannot see.

## 10. Review and reporting (review-package)

- **REV-01** Regenerate every number in delivered text from the shipped files, diff method text line-for-line
  against the emitted block, and confirm pick identity by coordinate match. Why: hand-carried numbers go stale.
- **REV-02** Label template agreement as similarity, not accuracy, and mark unproven interfaces as hypotheses. Why:
  reviewer material must not overstate.
- **REV-03** Turn expert feedback into a frozen criteria contract (predicate, exact metric, threshold, baseline) and
  measure the current bundle against it before spending GPU. Why: asks are often already met.
- **REV-04** When data contradicts the expert, say so with numbers and ask; never correct silently. Why: an expert's
  description and the data can use different numbering frames.
- **REV-05** Ship ChimeraX scenes as the only 3D views, checked with `scripts/verify_cxc.py`, and state what the
  verifier does not check. Why: it checks syntax and distances, not what the reviewer sees, and the scenes are rendered
  on the reviewer's machine.
- **REV-06** Write the expert brief from `agentic/templates/expert_brief_TEMPLATE.md`: no embedded 3D viewers and no
  structure images (data plots and SS diagrams are fine), every number recomputed from the bundle, and concrete
  open questions that change the next iteration; build the HTML with `scripts/review/build_expert_brief.py`. Why: the
  brief is for a reviewer who has not seen the campaign.

## 11. CASP format (casp-format)

- **CASP-01** Chains by target type: R all numeric; M/A protein alphabetic + RNA numeric; T/H alphabetic; build with
  an explicit chain map (tool: `scripts/casp/casp_build.py`, which refuses a map that breaks the rule). Why: the server
  rejects wrong chain labels.
- **CASP-02** Keep residue 1's P/OP1/OP2 and protein OXT (omitting OXT is untested); OP3 is optional; never strip
  terminal atoms to fix a chain error. Why: missing P/OP1/OP2 is rejected, and mass "not in template" errors mean a
  chain-ID mismatch.
- **CASP-03** Varied pLDDT B-factors, element column filled, <= 80 columns, at most 5 models, the same polymer atom
  layout in every model (a ligand may be absent from some models; that was accepted once); record order PFRMAT TS,
  TARGET, AUTHOR, METHOD, then per model MODEL n, PARENT N/A, ATOM, TER per chain, ENDMDL, and a final END;
  ensemble (A) targets: one file per model plus a confidence file and a tarball (tool:
  `scripts/casp/validate_ensemble_submission.py`). Why: these are the rejection causes.
- **CASP-04** Run the format checker against the official template (and a known-accepted file) on every file, apo
  or holo, and ship only on exit 0; it checks the ligand chain label (numeric), resname (CASP id) and atom names
  (REFERENCE SE-27); never relabel a ligand chain (the next free numeric label was accepted on one M target, no
  other is known). Why: it encodes past rejections.
- **CASP-05** M targets ship the full assembly; ligands as HETATM, prime-free names, CASP ligand id as resname,
  raw pLDDT as B-factors (tool: `scripts/casp/casp_add_ligand.py`). Why: an RNA-only file scores nothing for the
  interface.
- **CASP-06** Re-cut finalised models by copying MODEL blocks verbatim, never re-relaxing; the user enters the AUTHOR
  code in their own shell each time; it appears only in the submission header, never in a script, log or command
  line. Why: OpenMM is nondeterministic and the codes are credentials.
