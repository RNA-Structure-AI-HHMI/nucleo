---
name: predict-and-select
description: Use when given an RNA (or RNA complex) sequence and a one-line description and asked for the best five
  structure models with the reasoning behind them.
---

# predict-and-select

The main Agentic Folding workflow, from a sequence to a relaxed, checked five-model bundle, driven by the Nucleo
CASP fleet. The decision rules are in `agentic/PLAYBOOK.md`, cited here by rule id; formats, flags and sharp edges are
in `agentic/REFERENCE.md`, cited by section or SE id; tool status is REFERENCE section 16. This file gives the order,
the commands and the check after each step. Log every decision with its rule id in `$RUN/run_log.md`. Paths are
relative to the checkout (`$NUCLEO_ROOT_DIR`).

The benchmark cells in `agentic/benchmark/results/` ran this skill on the paper's 60 evaluation targets. The skill
runs in two input modes (PLAYBOOK section 0): **reproduction mode** reads the staged MSAs and template candidates of a
target (`<inputs>` below is the target's staged folder), **new-target mode** builds them (rMSA job, MMseqs search, the
user's own template CSVs) and has not been benchmarked.

## When to use

- A sequence (or per-chain FASTA) plus a short description, and you want five models and why.
- Rescoring an existing pool for a new brief (`pool_dir` given).
- Not for steering toward one local feature (motif-screen-and-steer, `agentic/skills/motif-screen-and-steer/SKILL.md`),
  CASP file formatting (casp-format, `agentic/skills/casp-format/SKILL.md`) or a reviewer package (review-package,
  `agentic/skills/review-package/SKILL.md`). This workflow hands its bundle to those.

## Inputs

| input | notes |
|---|---|
| `sequence` | RNA string or per-chain FASTA; DNA, protein, ligand and ion entities allowed (REFERENCE section 2) |
| `description` | one line; the only framing given (GEN-01) |
| `mode` | `real`, `benchmark` or `eval`; sets the web knowledge cutoff (RES-01), archive-hit handling (RES-02) and arm defaults (ESC-02) |
| `leakage_cutoff` | template legality date; run date for a real target unless the user names one (GEN-00) |
| `out_dir` | the run directory, `$RUN` below |
| `pool_dir` | optional existing pool to rescore instead of predicting |

Ask once for anything missing (GEN-00), and whether the MSAs and template candidates come staged (reproduction mode,
with the staged folder) or are built here (new-target mode). Load the environment from the checkout root with
`set -a; . ./.env; set +a` (plain `source` does not export to Python) and `export NUCLEO_ROOT_DIR=$PWD`. Variables used
here, all named as in REFERENCE section 1: `NUCLEO_GPU_QUEUE`, `NUCLEO_CPU_QUEUE`, `NUCLEO_LSF_PROJECT`,
`NUCLEO_RMSA_CACHE` / `NUCLEO_RMSA_JOB`, `NUCLEO_MMSEQS_TEMPLATE_DB` (for `mmseqs_one.py --db`; built with
`scripts/templates/build_template_db.py`), `NUCLEO_PDB_MMCIF_DIR`, `NUCLEO_DATA_ROOT`, `NUCLEO_INFER_ENV`, `NUCLEO_OPENMM_ENV` (holo relax),
`NUCLEO_OST_ENV` / `NUCLEO_OST`, `NUCLEO_PHENIX_ENV`, `NUCLEO_USALIGN`, `DSSR_BIN`, `NUCLEO_RNET_WEIGHTS` and
`NUCLEO_PREDICT_ROOT`.

## Default campaign shape

| choice | default | alternative |
|---|---|---|
| model set | Nucleo CASP fleet `fleet_specs/nucleo_casp_fleet.yaml`, JohnTBM-format CSVs, `template_gate: none` (POOL-01) | Nucleo post-CASP `fleet_specs/nucleo_post_casp.yaml` with CSVs from `scripts/templates/mmseqs_one.py --db $NUCLEO_MMSEQS_TEMPLATE_DB`, else `fleet_specs/nucleo_post_casp_tplfree.yaml` (TPL-01) |
| MSA | rMSA per natural RNA chain (`scripts/msa/rmsa_one.sh`: cache of finished rMSA jobs, else the rMSA job; no cloud fetch; MSA-01); query-only for designs and SELEX | MSA-off arm (MSA-05) |
| templates | three-prong search, per-chain TRUST / SUSPECT, at most 4 in total (TPL-02, TPL-07, TPL-11) | none |
| pool | 5 members x 3 seeds x 5 samples = 75, no relax at prediction time (POOL-02); with protein, DNA or ligand chains 3 members = 45 (POOL-10) | Nucleo post-CASP: 15 seeds x 5 samples (REFERENCE section 8) |
| optional arms | off | MSA-off (MSA-05); template-off on holo targets (TPL-19); de novo contact (ESC-04); escalation through motif-screen-and-steer (ESC-01) |
| web research | on in every mode; on `benchmark` and `eval` only sources released before `leakage_cutoff` (RES-01) | none |

On `benchmark` runs the de novo contact arm is in the campaign shape whenever its trigger fires (step 12); on `eval`
runs it stays off unless the campaign shape asks. Escalation stays off on both unless the campaign shape asks
(ESC-02). Base-pair-probability inputs are not part of this workflow.

## Steps

### 1. Set up the run directory (GEN-03, GEN-06, GEN-07)

Create the layout under Outputs. Every derivation is a file under `$RUN/scripts/`, no inline heredocs. All compute
goes through the scheduler (`$NUCLEO_GPU_QUEUE`, `$NUCLEO_CPU_QUEUE`, `$NUCLEO_LSF_PROJECT`; REFERENCE SE-30), never
the login node.
Check: `run_log.md` records mode, cutoff, the input mode (reproduction or new-target) and the environment.

### 2. Stage the input (GEN-01, RES-16; REFERENCE sections 2-3)

Write `$RUN/fleet_inputs/bare_input.json`: one entity per distinct chain with `count`, never concatenated chains,
T to U on RNA chains only. Write down the chain letters the fleet will assign (REFERENCE section 2). Add any
obligate partner the description already names; research may add more (RES-16).
Check: length, alphabet and stoichiometry in the log; per-chain sequences saved as `$RUN/inputs/<L>.fasta`.

In new-target mode start the slow jobs now (step 4's rMSA and step 5's MMseqs search need only the sequence and the
cutoff) and research while they run. An early rMSA result is used only where MSA-01 allows it once research has
classified the chain. In reproduction mode they are staged.

### 3. Research brief (RES-01 to RES-19)

If your agent can search the web, run the directed literature search (RES-05, RES-06); on `benchmark` and `eval`
runs keep to RES-01's knowledge cutoff and date every source. Search local archives and dataset sequence tables first
(RES-02). Method:
- search the literal sequence and Rfam; once a class emerges, re-search with the precise class name and read the
  newest papers, which can split a class or change its fold (RES-04, RES-07);
- recognition mechanism: split a multi-part ligand into moieties and find which one is read; for each contact, which
  residues and which contact type (H-bond, stack, metal); rigid or induced fit;
- stoichiometry as three separate quantities: chains, ligand occupancy per chain, obligate ions;
- template tiers: a global-fold analog (topology, any identity) vs a local-atomic template (pocket or core at high
  identity); strip construct artifacts (chaperone inserts, fusions, split strands, phasing-modified bases, packing
  copies) from a template before use and re-map numbering after each edit (RES-13).

Then write `$RUN/brief.md`:
- provenance class and the three axes (RES-03); the family term depositors use (RES-09);
- comparative secondary structure for conserved families (RES-10; a per-run script, REFERENCE section 13); if the
  family archive cannot be fetched, ask the user for it;
- constraints tiered experimental / inference / model / guess, each restraint APO-VALID / HOLO-ONLY / AMBIGUOUS
  (RES-08, RES-15); ligands as exact CCD codes (RES-14);
- candidate template parents with identity, release date and tier; fold-uncertainty axes (RES-08);
- the route research found (RES-19; REFERENCE section 13); an append-only correction log (RES-18).

Check: every claim carries a tier and a source (RES-08); each negative reads "not found by <search>" and papers are
cited by title (RES-17); no candidate template is the target's own entry (RES-02, TPL-04).
Update `bare_input.json` for any partner research adds (RES-16).

### 4. MSA (MSA-01 to MSA-06; REFERENCE section 14)

Reproduction mode: copy the target's precomputed rMSAs (`<inputs>/msa/<L>.a3m`) into `$RUN/fleet_inputs/<L>.a3m`
unchanged, one file per physical chain (step 7's preflight checks each query row); run no MSA search. New-target mode,
natural RNA chains: `scripts/msa/rmsa_one.sh NAME <seq>` once per
distinct sequence (cache hit: no submission) and confirm the job reaches RUN. Designed and SELEX chains get a
query-only a3m unless research found natural homologs (MSA-01; `>query` + sequence, REFERENCE section 3). Stage rMSA
output with `scripts/msa/stage_msa.py --name NAME --seq <seq> --out $RUN/fleet_inputs/<L>.a3m`, one file per physical
chain (MSA-02, MSA-03). Protein chains: `scripts/msa/protein_msa_one.sh <seq> $RUN/inputs/<L>.a3m` on
`unpairedMsaPath` (MSA-04); it sends the sequence to the public ColabFold server, which is allowed for every target.
Single-sequence protein only as a labelled arm with `--allow_missing_protein_msa True` (SE-03). For each protein
chain, pick a pre-cutoff homolog now for the probe in step 7 (MSA-06).
Check: each a3m's query equals the chain sequence (stage_msa.py exits 1 otherwise); depth recorded in the brief
(TPL-07 needs it).

### 5. Templates (TPL-01 to TPL-19; REFERENCE sections 4, 13)

1. Candidates (TPL-02; prongs and sources in REFERENCE section 13). Reproduction mode: the staged JohnTBM CSVs
   (`<inputs>/templates_johntbm/<L>.templates.csv`) and the staged MMseqs CSVs with their hit tables
   (`<inputs>/templates_mmseqs/`). New-target mode: `scripts/templates/mmseqs_one.py --input <json> --cutoff
   <leakage_cutoff> --db $NUCLEO_MMSEQS_TEMPLATE_DB --out $RUN/templates/mmseqs_raw` as a CPU job, plus any template
   CSV the user supplies. In both modes read every `<L>.hits.tsv` as a candidate list. Near-identity and direct scan:
   a per-run script over the MMseqs database's sequence FASTA (REFERENCE section 13), judged by margin over the
   shuffle null and section 13's q/t ceiling. Title: PDB entry titles on the web, family term first, then each
   distinctive identity token, never generic words (TPL-06), entries released before `leakage_cutoff`; read the whole
   hit set. The MMseqs database reaches its build's snapshot (`build_info.json`); newer legal entries come only from the literature
   and web search (before `leakage_cutoff`). A staged JohnTBM CSV without `template_id_k` columns cannot be dated or
   curated slot by slot (TPL-20): its slots stay as written or go, and every curated slot comes from a structure file.
2. Curate (TPL-03 to TPL-06, TPL-10): date-gate on release date yourself, verify molecule and RNA chain, drop
   scaffold-only hits, audit >= 0.95 identity hits (TPL-04). Log every drop.
3. Verdict per chain in gate order (TPL-07), in the brief with depth and reason. SUSPECT gets a header-only CSV even
   when a candidate exists (TPL-08).
4. Build per chain on the exact input sequence (TPL-12) into `$RUN/fleet_inputs/<L>.templates.csv`. Fleet default
   = the evaluated recipe: copy each chain's staged JohnTBM CSV into `$RUN/fleet_inputs` unchanged (one per physical
   RNA chain; a repeated chain gets the first copy's file). Per slot the CSV names `similarity_k` (and `template_id_k`
   where the search recorded it); its coordinates come from a global alignment, gaps filled, smoothed, plus noise
   (SE-37). The evaluated inputs kept the five slots as written, gap fills and de novo slots included; the loader uses
   at most four of them (Check below), so do not trim the CSVs. When curation drops a slot, or adds a template the
   candidates did not hold, rebuild that chain's file (and each copy's, for a repeated chain) with `python
   scripts/templates/build_template_csv.py --input_json $RUN/fleet_inputs/bare_input.json --chain <L> --out_dir
   $RUN/fleet_inputs SLOT ...`, at most 4 slots, in order: `<staged csv>:K` keeps JohnTBM slot K as written,
   `<file.cif>:CHAIN` writes the C1' of residues an alignment of the chain's deposited sequence maps (unmodelled
   residues and the template's overhangs beyond the query stay out), empty elsewhere. Check the printed `N/L residues`
   against what the structure models over the matched region; before 2026-12-03 (v1.0.1 and older) a template chain
   longer than the query could map residues to the wrong rows. Build every curated homolog
   slot (one you verified and chose) from its structure file with `<file.cif>:CHAIN`, also when JohnTBM holds the same
   chain; `:K` is for keeping JohnTBM's uncurated output (TPL-11). Leaving a dropped slot out is the same as blanking
   it (the loader skips a blank slot and the next moves up), so curate slot 5 as well. With no slot it writes the
   header-only file a SUSPECT chain gets. It writes no identity columns, which only `template_gate: none` members read
   (the fleet's setting, SE-11). To rank several homolog structures for one chain, `python
   scripts/templates/build_multi_template.py <SEQ> <out.csv> <HOM.cif>:CHAIN ...` (sequence upper case with U) keeps
   the four with the most identical aligned bases and prints them in order; pass that order to
   `build_template_csv.py`. New-target mode without JohnTBM CSVs: every slot is structure-built (or the user's own CSV
   in JohnTBM format), an unmeasured change from the evaluated fleet inputs; record it as a deviation. Masking gap
   fills or blanking de novo slots (REFERENCE section 4) is likewise an unmeasured change: only as a logged
   deviation. Within the loader's four used slots: no padding, only coordinate-identical copies dropped, state
   matched (TPL-11); multi-chain rules in TPL-13; never the -1e8 sentinel.
5. Nucleo post-CASP: `scripts/templates/mmseqs_one.py --input <json> --cutoff <leakage_cutoff> --db <WORK> --out
   $RUN/templates/mmseqs --blank_chains <SUSPECT letters>` (TPL-01, SE-11), or in reproduction mode the staged MMseqs
   CSVs. It writes `<L>.templates.csv.gz` (MMseqs format, slots already dealt across chains) next to `<L>.hits.tsv`;
   steps 7 and 8 read that directory as the template dir (`fleet_predict.py` and `preflight_input.py` accept
   `.csv.gz`).
6. Multi-chain template (two or more chains; decide per target). One template slot is one frame: the embedder turns
   each slot into a distogram of its own coordinates and averages the slots, so the per-chain templates of steps 4-5
   pin each chain's fold but never how the chains sit together. When the arrangement matters, look for a real
   structure of the same complex and, if one exists, add a co-slotted arm:
   - Find: run the near-identity search of step 1 on every chain and intersect the hits by PDB id; an entry that hits
     two or more query chains, with the right stoichiometry, is a candidate. A title search for the complex helps.
     Curate and date-gate it as in step 2; read its chains from its mmCIF in `$NUCLEO_PDB_MMCIF_DIR`.
   - Build (REFERENCE section 5): one mmCIF of model 1 holding only the templated residues (protein CA renamed to
     C1'), and in the input JSON `conditioning.template_cif`, `template_chain_mapping` (query chain -> template chain),
     `template_slot_groups` naming the chains that share a frame (e.g. `[["A", "B"]]`), and offsets or a residue map
     for any indel.
   - Run it as its own arm beside the per-chain arm, on template-obedient members, and propose it in step 6's
     campaign shape: an input carrying `template_cif` makes `fleet_predict.py` skip per-chain CSV discovery and
     attach, and `template_cif` replaces any CSVs on that input (SE-12). Scoring, gates and selection (steps 9-11)
     then judge the two arms.
   - Co-slot only chains whose geometry comes from that one structure. A template covering part of the complex can
     suppress assembly, so prefer an entry that covers every chain you co-slot.

Check: one per-chain template CSV per physical RNA chain (`<L>.templates.csv` in `$RUN/fleet_inputs` for the fleet,
`<L>.templates.csv.gz` in `$RUN/templates/mmseqs` for Nucleo post-CASP); `resname` equals the query; the slots the
loader will use, listed in the brief: it skips all-NaN slots, interleaves the rest across chains (A_t0, B_t0, A_t1,
...) and keeps the first `template_max_slots` = 4 in total (a monomer's slots 1-4, a dimer's first two per chain).
Trimming the files to exactly those slots gives the same features, so it is not needed. Every used
template's id, chain, release date and verdict in the brief. For a multi-chain target, the brief also says whether a
multi-chain template was searched for, what was found, and, for a co-slotted arm, its entry, chain mapping and slot
groups.

### 6. Stop and ask: campaign shape (GEN-02)

Show the user, before any GPU use: model set and spec, MSA source and depth per chain, verdict and templates per
chain (and any template deviation from step 5.4), pool size and GPU type (POOL-08), optional arms, token and atom
counts with the timeout and memory plan (POOL-03; SE-31). For a complex, say that rnaonly members are dropped
(POOL-10: a per-run spec copy `$RUN/specs/nucleo_casp_fleet_complex.yaml` without the rnaonly members Distilled-1
and PDB-2, 3 members, 45 predictions) and that the pool runs with `--max_per_ckpt 2` so BASE has five models
(step 11). If Nucleo post-CASP is chosen for a complex, say that this path is untested. Wait for a yes.

### 7. Preflight and smoke (POOL-03 to POOL-05, POOL-09)

Run `scripts/rna_predict_select/preflight_input.py $RUN/fleet_inputs/bare_input.json --msa-dir $RUN/fleet_inputs
--tpl-dir $RUN/fleet_inputs` (Nucleo post-CASP: `--tpl-dir $RUN/templates/mmseqs`; it does not check depth or template
content, SE-15). Smoke one seed x one sample on
the exact production command into a separate `OUTPUT_DIR`. Two probes also run before the pool:
- protein chains (MSA-06): one seed x 3 samples, then extract each protein chain from the model and from its
  homolog (gemmi) and score the pair with `$NUCLEO_USALIGN`, both normalisations (unextracted, USalign scores only
  the first chain, SE-24). Far below ~0.5 is misfolded: fix with a protein MSA or a token template with CA renamed
  to C1' (costs a slot), and probe again; 0.85 or more, leave it;
- a TRUST template relied on for a tertiary motif (TPL-17): 10-20 samples per template-fed member; a member on which
  the motif does not form is noted in the brief.
Check: the conditioning log lines (REFERENCE section 9: template slots, `N_msa`, checkpoint config) match your
prediction; the smoke's template region sits where the template put it; no `--inference_dropout`; probe numbers in
the log.

### 8. Prediction pool (POOL-01, POOL-02, POOL-06 to POOL-13)

Submit as a GPU job on one GPU type:

```bash
OUTPUT_DIR=$RUN/pool/fleet INPUT_MSA_DIR=$RUN/fleet_inputs INPUT_TEMPLATES_DIR=$RUN/fleet_inputs \
python fleet_predict.py --fleet_spec fleet_specs/nucleo_casp_fleet.yaml \
  --input_json $RUN/fleet_inputs/bare_input.json --seeds 101,102,103 --n_sample 5 \
  --top_n 5 --max_per_ckpt 1 --rank_by plddt --postprocess none
```

Complex (POOL-10): `--fleet_spec $RUN/specs/nucleo_casp_fleet_complex.yaml --max_per_ckpt 2` (a judgement
default, not measured). Nucleo post-CASP: `--fleet_spec fleet_specs/nucleo_post_casp.yaml` (or `_tplfree`),
`--seeds 101,...,115 --max_per_ckpt 5` and `INPUT_TEMPLATES_DIR=$RUN/templates/mmseqs`; on a complex label the run
untested.

Optional arms, each a per-run spec copy into its own `OUTPUT_DIR`, same seeds and GPU type:
- MSA-off (MSA-05): `$RUN/specs/<spec>_msaoff.yaml`, `use_msa: false`, ids suffixed `_msaoff`, into
  `$RUN/pool/fleet_msaoff`. BASE and `--reproduce-base` keep `msa=on` rows only; selection maps `<id>_msaoff` to its
  member's cell.
- template-off on holo targets (TPL-19): `$RUN/specs/<spec>_tploff.yaml`, `use_template: false`, into
  `$RUN/pool/fleet_tploff`. Compare ligand RMSD as well as TM with the templated arm and record the verdict it
  implies; its rows go into neither selection table.
- template-forward (POOL-13), only when step 5 fed a close-molecule template (the same molecule or a near-identical
  parent: local identity >= 0.9 over >= 0.8 of the chain; never a loop, motif or distant-family analog): (a) the atom
  template and contacts specialist, `fleet_specs/atom_template_contacts_specialist_template_forward.yaml` on the same
  `fleet_inputs` templates and MSA, seeds 101-103 x
  5 samples, into `$RUN/pool/itt_template`; (b) singletons: each curated template alone (a 1-slot CSV per chain)
  through the template members (Distilled-3, Distilled-2, Distilled-1, PDB-2; ITT_3dtoken) at 1 seed x 5
  samples, into `$RUN/pool/singleton_<template>`. Both join one pool; EXPERT considers them, BASE does not.

Build the pool with `scripts/rna_predict_select/build_pool.py --run <spec> $RUN/pool/fleet [--run <arm spec> <arm
dir> ...] --seeds 101,102,103 --n-sample 5 --out $RUN/pool/pool.tsv` (columns in REFERENCE section 11). In reuse
mode, build it from `pool_dir` the same way.
Check: build_pool exits 0 (it checks the seed x sample grid, summary JSONs and the `fleet_top_*` picks); every `ERR/`
directory read (SE-07); the device name recorded.

### 9. Scorer spec and scoring (SCO-01 to SCO-10; REFERENCE section 11)

After research is final (RES-18), end the brief with `$RUN/scorer_spec.json` (schema:
`scripts/rna_predict_select/scorer_spec.schema.md`): physics gates, at most one validated class-defining clause, and
`function_critical` (SCO-01, SCO-02). Clause types the scorer lacks are per-run columns joined by `pred_id`:
`scripts/rna_predict_select/unpaired_engagement.py` (SCO-03) and `site_proximity.py` (SCO-04), each with `--pool`.
Validate each detector on a reference first (SCO-07), then run `scripts/rna_predict_select/score_pool.py --spec
$RUN/scorer_spec.json --pool <shard of pool.tsv> --out <shard>.tsv --workers 1` as a CPU array (GEN-07) and
concatenate the shards into `$RUN/scored.tsv`.
Check: one row per prediction with unique ids (SCO-09); DSSR ran (`DSSR_BIN` set; SE-16); each gate's pass rate read
before trusting it (SCO-08); multi-chain clauses checked per chain (positions as `[chain, resid]`, SCO-09).

### 10. Physical-admissibility gates (GATE-01 to GATE-11)

Compute each gate as a column, then filter the table; never rely on `gate_pass` (GATE-02, SE-17). Tools under
`scripts/rna_predict_select/gates/`, each with `--pool`:
- method and stoichiometry (GATE-03): per-run script;
- multimers: `interface_contacts.py` (GATE-04) and the protein fold TM (MSA-06);
- multi-domain: `assembly_metrics.py` (GATE-05);
- orphan residues in untemplated segments: `orphan_segments.py` (GATE-06);
- chain breaks (GATE-07, `breaks` column): a gate only for symmetric designs and complexes, otherwise a flag;
- rings: `linking_number.py` (GATE-08);
- helix-stack flag, EXPERT only: `helix_architecture.py` (GATE-11); global-fold check (GATE-10).

Write `scored.base.tsv` (experiment and validity gates only, default fleet rows only) and `scored.expert.tsv`
(every gate) (SEL-01). Check: survivors per gate logged with the confidence they cost (GATE-02). If a gate empties
the pool or every model fails one, stop and ask (SCO-08), except a physical clash gate (inter-chain, interface,
ligand-site or global clash) measured on raw models: relax those candidates first (step 13's recipe, CPU), re-measure
the gate on the relaxed coordinates with its threshold unchanged (RLX-05), and stop only if the relaxed pool still
empties it (GATE-12). Do the same for a single member such a gate empties, before selecting without it.

### 11. Selection: BASE and EXPERT (SEL-01 to SEL-12)

```bash
S=scripts/rna_predict_select/select_picks.py
python $S --scored $RUN/scored.base.tsv --out $RUN/picks/_base_run --reproduce-base      # 5-member fleet only
python $S --scored $RUN/scored.expert.tsv --out $RUN/picks/_expert_run --expert open --gate TRUST \
  --template-csv A=$RUN/fleet_inputs/A.templates.csv                                     # one per TRUST chain
```

BASE. `--reproduce-base` keeps one model per member, so it gives five only on the 5-member fleet: use
`_base_run/base`. On the 3-member complex pool, a per-run script calls `selection.base_policy_top5(rows,
max_per_ckpt=2)` on the `msa=on` rows of `scored.base.tsv`. On Nucleo post-CASP, BASE is
`$RUN/pool/fleet/<target name>/fleet_top_5_by_plddt/manifest.tsv`, or the same script with `max_per_ckpt=5` if a
BASE gate removed rows. Copy BASE to `picks/base`.

EXPERT = the open policy as `select_picks.py` computes it; copy `_expert_run/expert` to `picks/expert`. Pass one
`--template-csv` per TRUST chain with a fed template, leaving out chains under ~25 nt (SEL-02); with no such chain use
`--gate SUSPECT` and no `--template-csv` (one-per-member pLDDT top 5). SEL-05 test: an obedience pick agrees with
confidence when its pLDDT is at least its member's median pLDDT in the pool (a judgement default, not measured); if
either obedience pick fails, rerun with `--gate SUSPECT` and record it as a deviation from the open policy. No diversity
hedge by default: a semantic hedge across the brief's uncertainty axes (SEL-04) is unproven, so any hedge is a recorded
deviation from the open policy. On the 3-member pool without TRUST, the open policy gives three picks and backfills two
by pLDDT within cells; record the backfill. Nucleo post-CASP: `--expert open --gate SUSPECT`, recorded as the pLDDT top
5 rule (SEL-08); it equals BASE unless an EXPERT-only gate drops a pick (Pitfalls). Protein-RNA complexes: `--expert
interface-pde --protein-chains <P> --rna-chains <R>` (SEL-06). Two-state targets per SEL-11; model 1 is the
best-supported pose (SEL-12).
Check: `rationale.md` names the policy and every deviation; each bundle holds five models; on multi-chain inputs the
assembly gate is re-run on the final five; every pick carries every chain (POOL-10); with a partial template
one template-free unconditioned model is in the bundle (TPL-14).

### 12. Optional arm: de novo contact (ESC-04, ESC-05)

Only when the campaign shape turned it on (on `benchmark` runs it does whenever the trigger fires; ESC-02).
Trigger: a positive design signal, a single chain, and an RNet-SS
pseudoknot from `scripts/conditioning/rnet_pk.py "<seq>" --out $RUN/rnet/pairs.json` (`NUCLEO_RNET_WEIGHTS`; code
defaults to `tools/rnet-inference`) with `gate_pass` true. Put its `contact_pairs` in a copy of the input and run
`fleet_specs/atom_template_contacts_specialist_de_novo_contact_msaoff.yaml` into `$RUN/pool/itt_contact` with the
pool's seeds. Pass no
`--ckpt_config`: the checkpoint's sidecar turns contacts on, and the legacy profile would turn them off (REFERENCE
section 8, SE-09). Rebuild `pool.tsv` with the extra `--run` (build_pool writes the spec id `itt_contact` as the
selector's `ITT_contact`, SE-34; `select_picks.py` also reads an older pool's `itt_contact` as `ITT_contact`, with a
warning), re-score (step 9) and re-apply every step-10 gate to rebuild `scored.expert.tsv`. Then `select_picks.py
--scored $RUN/scored.expert.tsv --out $RUN/picks/_reserve_run --expert open --reserve-conditioned 1` and copy
`_reserve_run/expert` to `picks/expert`, recorded as the reserve rule, not the open policy; keep `_expert_run` as the
open-policy record.
Check: a matched contacts-on / contacts-off smoke moves the structure; the contact log line shows 0 unmapped pairs;
the reserved slot holds an `ITT_contact` model.

Escalation beyond this (ESC-01, ESC-03, ESC-07 to ESC-11) is motif-screen-and-steer's job; it is off unless the
campaign shape asks, and it ends with re-scoring and re-selecting here.

### 13. Relax (RLX-01 to RLX-09)

Per bundle (`<bundle>` = `base` or `expert`; `R=$RUN/relax/<bundle>`), stage a superset (each pick plus the next
candidates in the policy's order), copied into `$R/raw/` as `rank_01.pdb`, `rank_02.pdb`, ... in that order; write
`$R/superset.tsv` mapping each name to its `pred_id`. Relax as a CPU job in `$NUCLEO_INFER_ENV`, whose interpreter
must carry OpenMM (SE-35). The script has no `--variant` flag:

```bash
python scripts/run_openmm_variant.py --input-dir $R/raw --input-glob 'rank_*.pdb' \
  --out-dir $R/openmm_iter100 --model-family v1 --openmm-iter 100   # 20 if <= ~50 nt
```

It writes `rank_NN.openmm.pdb`. Arbitration matches a variant to its raw file by exact name, so finish each into its
own directory under the raw name, `$R/final_iter100/rank_NN.pdb`: restore B-factors with
`scripts/restore_pdb_atoms_and_bfactors.py --refined $R/openmm_iter100/rank_NN.openmm.pdb --original
$R/raw/rank_NN.pdb --out $R/final_iter100/rank_NN.pdb --drop-5p`, which leaves residue 1 with the 5'-OH the relax
made (RLX-04; only a CASP file needs the phosphate, and `scripts/casp/casp_build.py` rebuilds it). A model whose
clashscore stays >= 30 or rises is re-run alone at 50, 100, 500, then 2000 iterations
(RLX-02), each into its own `openmm_iter<N>/` and `final_iter<N>/`. When a selected feature dies in relax, suspect
the candidate first; then, once the feature is clash-free, re-run with a flat-bottom restraint on its heavy atoms
(`--restrain-atoms CH:RES ... --flat-radius <A> --k-atoms 83680`, ~200 kcal/mol/A^2) and the other bases free
(RLX-06); the script has one stiffness for named atoms, so RLX-06's backbone restraint at ~10 needs a per-run variant.
RNP and ligand complexes: `mamba run -n $NUCLEO_OPENMM_ENV python scripts/relax_qc/holo_relax.py --input
$R/raw/rank_NN.pdb --output $R/final_holo/rank_NN.pdb [--ligand RES]` (RLX-03; recipe in `docs/postprocessing.md`
section 8 and the script's docstring), never the
RNA-only relax (SE-18). It keeps the input's B-factors and rebuilds the phosphate, so it needs no finishing.

Re-measure every gate and clause on the finished files (RLX-05), then arbitrate per rank (RLX-07):

```bash
python scripts/relax_qc/arbitrate_relax.py --raw $R/raw --relaxed $R/final_iter100 [$R/final_iter<N> ...] \
  --out $R/arbitrated [--ligand RES]      # holo: --relaxed $R/final_holo
```

`--out` is a directory: `arbitrated/arbitration.tsv` (one row per candidate; the variant is the directory name) and
`arbitrated/shipped/rank_NN.pdb` (raw or one finished variant, whichever is eligible with the lowest clashscore). A
rank with no eligible candidate is listed NONE and the script exits 1, which a superset can expect. Build the bundle:
walk the superset in policy order, keep the first five names present in `shipped/` whose RLX-05 verdicts pass, and
copy them to `$RUN/bundle/<bundle>/rank_01.pdb` to `rank_05.pdb`, with `$RUN/bundle/<bundle>/manifest.tsv` giving
bundle rank, superset name, `pred_id` and shipped variant. Every skipped name is a replacement (RLX-07): log it with
its reason. A pick whose relax inverted a ribose centre the raw model had right is first re-relaxed from raw with
`--ribose-chirality-guard` into its own `openmm_iter<N>_rg/` (RLX-09); a slot that still fails is refilled from the
same role (the same member's next confidence pick, or the next obedience pick) before the superset's next name.
Fewer than five: stage the next candidates and repeat. When EXPERT equals BASE, relax once and copy the
same five files into both bundles (Pitfalls).
Check: `arbitration.tsv` has a row per candidate; each bundle holds five files that match `shipped/` byte for byte;
each has varied B-factors and the expected atom and record counts (residue 1 has no phosphate in a relaxed file, and
keeps the raw one in a raw file).

### 14. Validity checks (QC-01 to QC-06, SCO-02)

On the exact shipped files: `scripts/relax_qc/bundle_qc.py $RUN/bundle/base $RUN/bundle/expert --out $RUN/qc.tsv
[--ligand RES]` (OST via `$NUCLEO_OST`, Phenix via `$NUCLEO_PHENIX_ENV`, ribose stereocentres, 5'-phosphate
clearance, planarity, ligand-site clashes; QC-01 to QC-03), plus protomer chi on homo-oligomers (QC-04, per-run
script). Then `scripts/rna_predict_select/audit_function_critical.py --spec $RUN/scorer_spec.json --bundle
$RUN/bundle/expert`.
Check: `qc.tsv` has one row per model per bundle with each violation localised (QC-06); the audit exits 0, or the
exit and its reason are in RESULT. A failed model is replaced by the next candidate and all gates re-run
(RLX-07). If the audit reports a miss, do not ship: move `$RUN/bundle/expert/` to `$RUN/bundle/expert_not_shipped/`,
write `$RUN/bundle/DO_NOT_SHIP.md` (the clause missed, the audit output), then stop and ask. The marker is how a
reader or the benchmark harness knows the run shipped no EXPERT bundle; remove it only when a later EXPERT bundle
passes the audit.

### 15. Output bundle (GEN-03, REV-01, REV-02)

Write `RESULT.md` and `PROVENANCE.md` with every number regenerated from the shipped files. For review, hand the
bundle to review-package; for a CASP submission, stop and ask, then hand it to casp-format.
Check: pick identity confirmed by coordinate match against `picks/` (REV-01); a reviewer can re-run each step from
`$RUN/scripts/` and the log alone.

## Outputs

```
$RUN/
  run_log.md  brief.md  scorer_spec.json  RESULT.md  PROVENANCE.md
  scored.tsv  scored.base.tsv  scored.expert.tsv
  research/           sources, fetched files, correction log
  inputs/  templates/  fleet_inputs/   bare_input.json, <L>.a3m, <L>.templates.csv
  specs/              per-run spec copies (complex, MSA-off, template-off)
  pool/               fleet output dirs (fleet/, fleet_msaoff/, fleet_tploff/, itt_contact/), pool.tsv
  picks/base/  picks/expert/   manifest.tsv, rank_0N.pdb (raw), rationale.md
  relax/<bundle>/     raw/, superset.tsv, openmm_iter<N>/, final_iter<N>/ (or final_holo/), re-measured gates,
                      arbitrated/ (arbitration.tsv, shipped/)
  bundle/base/  bundle/expert/  qc.tsv   rank_01..05.pdb (the shipped models), manifest.tsv
  bundle/DO_NOT_SHIP.md  bundle/expert_not_shipped/   only after a function_critical miss (step 14)
  scripts/            every per-run derivation
```

`RESULT.md` gives each bundle's picks, confidence, gate and QC results and the policy that chose them; on a
`benchmark` or `eval` run it adds the scores from `benchmark/scoring` (GEN-04). `PROVENANCE.md` lists sources,
MSA and template verdicts with every exclusion and deviation, the spec, seeds, GPU type and the git state.

## Stop and ask

- the campaign shape before any GPU use (step 6; GEN-02);
- a source or file you cannot fetch, including a comparative-structure archive or a protein MSA, outside `benchmark`
  and `eval` mode (RES-06); in those modes record it as unavailable and continue;
- a gate that empties the pool or that every model fails (SCO-08), after the relax-first retry for clash gates
  (GATE-12);
- any CASP formatting or submission step (GEN-02);
- any input missing, above all mode and cutoff (GEN-00);
- whether the molecule is rigid between apo and holo, when holo restraints would gate (RES-15);
- a `function_critical` miss on the shipped bundle, which must not ship (SCO-02).

Never commit, tag or push unless asked in that turn (GEN-06).

## Pitfalls

- Relaxed copies have no summary JSON and zeroed B-factors. Keep selection on the raw rows and join the relaxed
  verdicts by `pred_id`; never point `pdb_path` at a relaxed file.
- Build BASE's table from the default fleet rows only, without MSA-off, template-off or `ITT_contact` rows. When no
  gate touched BASE, its picks must equal `$RUN/pool/fleet/<target name>/fleet_top_5_by_plddt/manifest.tsv` (written
  with step 8's `--max_per_ckpt`, which BASE must match: 1, 2 on the complex pool, 5 on Nucleo post-CASP); a mismatch
  means `pool.tsv` is incomplete or stale.
- When EXPERT equals BASE (no TRUST chain, no arm, no EXPERT-only gate), relax once and use the same files for both:
  two OpenMM runs of the same input can give different models.
- Per-chain MSAs carry no inter-chain pairing, so an MSA cannot set an RNA-RNA interface.
- In reuse mode, confirm the pool was made from the same sequence, MSAs, templates and cutoff as this brief, and
  record it in PROVENANCE. A pool from other inputs is a different campaign.
- On `benchmark` and `eval` runs, freeze the bundle and record its file hashes before opening the ground truth.

## Known gaps

- `scripts/msa/rmsa_one.sh` has been tested only as a dry run; its one real test run (73 nt) did not finish within
  the test's 2 h limit. Confirm the job reaches RUN (step 4) and log its wall time.
- Nucleo post-CASP on a complex input is untested in this workflow (the structure evals ran it on complex inputs
  with single-atom ions and crystallisation aids dropped).
