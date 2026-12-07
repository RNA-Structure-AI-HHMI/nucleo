---
name: motif-screen-and-steer
description: Use when a target must show a specific local motif or 3D feature (a base pair, triple, A-minor, stack,
  tertiary contact, ligand pocket or pose); it states the feature as checkable clauses, screens the existing pool for
  it, and steers toward it with contacts, atom templates or inference-time training only when no admissible model has
  it.
---

# motif-screen-and-steer

Rules are cited by id from `agentic/PLAYBOOK.md`; mechanics by section or sharp-edge id (REFERENCE SE-nn) from
`agentic/REFERENCE.md`; script flags are in REFERENCE section 10, tool status in section 16. Site paths are the
variables of REFERENCE section 1; load the environment from the repo root before any step
(`set -a; . ./.env; set +a`) and set `NUCLEO_ROOT_DIR` to the checkout. Every runner call needs
PYTHONPATH = repo root. Never pass `--inference_dropout` (POOL-09).

## When to use

- A brief, a paper or an expert names a local feature the models must have (a pair, a multiplet, a stacking
  platform, a ligand sandwich, a docking contact, a pocket).
- predict-and-select (`agentic/skills/predict-and-select/SKILL.md`) finds that a function-critical gate never
  fires (SCO-08, ESC-03), or review feedback asks for a feature (REV-03).
- On benchmark and eval runs only screening (steps 1-3) runs; steering (steps 4-8) is escalation and stays off
  unless the run's campaign shape asks for it (ESC-02).
- Not for template curation, global fold choice, bundle selection or pinning a protein domain (MSA-06, SEL-06):
  those stay in predict-and-select. The de novo contact arm (ESC-04) is a predict-and-select campaign arm, not a
  rung here.

## Inputs

- The feature statement, quoted verbatim, with its source and evidence class (RES-08, RES-15).
- The run directory (GEN-03), `mode` and `leakage_cutoff` (GEN-00). Web research is on in every mode; on benchmark
  and eval runs only sources released before `leakage_cutoff` (RES-01).
- The existing pool: `pool.tsv` built by `scripts/rna_predict_select/build_pool.py` over the runner's own files
  (POOL-07, REFERENCE section 11); holo if the feature involves a ligand.
- A reference for the feature: a legal pre-cutoff structure (TPL-03), the expert's own model, or a known structure
  of the motif. Without one no detector can be validated; ask for the file (RES-06).
- The entity map: chain letters (REFERENCE section 2), the ligand's CCD code (RES-14), numbering reconciled to the
  target (RES-13).

## Steps

1. **State the feature as clauses.** Write `feature_spec.json` in the `scorer_spec.json` format (REFERENCE section
   11): one clause per smallest checkable statement, with positions in target numbering (`[chain, resid]` on a
   multi-chain structure), detector, threshold and kind (gate, rank, flag; SCO-01). Anything that needs protons,
   charge or pKa is a flag with a heavy-atom proxy, labelled as such. Say whether each clause is about an edge
   (pairing, H-bonds) or a face or arrangement (stacking, sandwich, cradle, docking). For a count ("how many
   stacks"), take the threshold from the same metric over size-matched, RNA-only, feature-engaged analogs
   (median and IQR) with `scripts/rna_predict_select/count_ligand_interactions.py --ids <PDB ids> --ligand <CCD>
   --ring-atoms ... --edge-atoms ... --rna-only --out <tsv>` (reads `$NUCLEO_PDB_MMCIF_DIR`; pass the purine edge
   set for a nucleotide ligand), not from a guess.
   Check: the clause list and the gate are logged with their sources; they go to the user with the campaign shape
   before any GPU (GEN-02).

2. **Pick and validate detectors, DSSR first.** Use the built-in clause types where they fit (`pairs`, `a_minor`,
   `multiplet`, `stacking`, `ligand_pocket`, `ligand_sandwich` in `scripts/rna_predict_select/rna_detectors.py`)
   with DSSR from `$DSSR_BIN`, pairs and stacks per SCO-05, distances as two-sided windows (SCO-06). For what they
   cannot express, run the standalone scripts in `scripts/rna_predict_select/` beside them: `stack_faces.py`
   (tight-shell stack partner per face), `ligand_pose_check.py` (pocket-superposed ligand RMSD per moiety against a
   reference), `site_proximity.py` (SCO-04). RNA-RNA tertiary motifs go through DSSR (`a_minor`, `multiplet`); no
   other motif finder ships.
   Check: DSSR on the reference shows the named residues forming the named feature (LOC-01); every detector fires
   on the reference, misses on a negative and on a one-register-off copy, and writes NA on tool failure (SCO-07).

3. **Screen every existing pool before any GPU** (ESC-03, ESC-09).
   `python scripts/rna_predict_select/score_pool.py --spec feature_spec.json --pool pool.tsv --out
   screen/feature_scored.tsv --workers 1`, with pool.tsv split into shards run as a scheduler array on
   `$NUCLEO_CPU_QUEUE` (GEN-07); the standalone detectors run with `--pool` on the same rows. Report total, absent,
   partial and full counts and the rate, broken down by member and template cell (SEL-10), the pass rate of every
   clause beside the gate pass rate, and cross the hits with the admissibility gates (GATE-01, GATE-10). A feature
   that also forms in template-free, MSA-off cells may be recalled rather than predicted: report that breakdown
   and do not count pool agreement on it as corroboration.
   Check: one row per prediction with unique ids (SCO-09), DSSR actually ran (REFERENCE SE-16), and a rate of 0%
   or 100% is explained before it is believed (SCO-08).
   If any admissible model carries the feature, stop here and hand off (step 9's selection rule). A gate confirms
   a feature, not the right one: when the clauses do not pin the exact site or partner, the candidate site is an
   uncertainty axis (SEL-04), so the shortlist spans the plausible sites or modes, one admissible hit per realised
   site. Do not steer.

4. **Decide how to steer.** Steer only when the verified gate never fires among admissible models (ESC-03), the
   motif is forceable, and its register is validated independently of the brief (ESC-06, ESC-07). Pick the lowest
   rung that can express it (ESC-08, LOC-01): proximity, register or domain orientation -> contacts; an exact
   pair, A-minor, H-bonded motif, pocket or ligand pose -> atom template with a token pin (LOC-05); a memorized
   local geometry the inputs cannot move -> ITT. The pool stays the Nucleo CASP fleet
   (`fleet_specs/nucleo_casp_fleet.yaml`; POOL-01). Fleet members ignore contacts and must never get atom
   templates (REFERENCE section 6, LOC-04), so each steer arm is its own labelled cell on a checkpoint that obeys
   it (REFERENCE section 8), each beside an off arm on the same checkpoint, seeds and GPU type (POOL-08):
   - `release_data/checkpoints/specialists/atom_template_contacts.pt`: intra-chain contacts, atom templates, the ITT
     base;
   - `release_data/checkpoints/specialists/contact.pt`: cross-chain docking contacts;
   - Nucleo post-CASP (`fleet_specs/nucleo_post_casp.yaml`): contacts through its ContactMapModule, atom templates off;
     templates from `scripts/templates/mmseqs_one.py --input <json> --cutoff <leakage_cutoff> --db
     $NUCLEO_MMSEQS_TEMPLATE_DB
     --out <dir>` (TPL-01), or `fleet_specs/nucleo_post_casp_tplfree.yaml`. Run a matched contacts-on / contacts-off
     smoke and confirm the contacts move the structure before relying on them (LOC-04).

   Both specialists load their embedded configs (copies beside them as `<stem>.nucleo_config.yaml`: contacts on,
   token templates off with `data.template.enable_3D false`; only the atom template and contacts specialist's config
   sets `use_msa` false, the contact
   specialist's MSA mode comes from its spec, `fleet_specs/contact_specialist_msaon.yaml` / `_msaoff.yaml`, or
   the runner flag); pass no `--ckpt_config` profile, since the legacy profile turns contacts off (REFERENCE SE-09).
   Their arms therefore run template-off unless a step below turns the token channel on. MSAs come from the rMSA job
   only (MSA-01); the MSA mode follows LOC-02.
   No BPP input.
   Check: the user's go on the campaign shape (GEN-02), plus the sign-off of LOC-09 for an atom template or ITT.

5. **Rung 1: contacts.** Write `conditioning.contact_pairs` (REFERENCE section 6) with
   `scripts/conditioning/build_conditioned_inputs.py --input-json <json> --out <json> [--pairs <tsv> | --reference
   <ref> --site ... --partner ... | --ligand-pocket <CCD> --ligand-atoms ...] [--max-pairs N --weight W]`: aimed at
   the target pair itself, 2-3 or more per site, atom names on every ligand side, `weight < 0` for pairs that must
   stay apart; a predicted contact map goes in sparse or down-weighted (LOC-03). Contacts derived from your own
   pool hits are circular: hedge across interfaces, keep one unconditioned template-free model, and say so in the
   method text (ESC-10).
   - Intra-chain forced fold: `fleet_predict.py --fleet_spec
     fleet_specs/atom_template_contacts_specialist_de_novo_contact_msaoff.yaml`.
   - Local steer with the MSA on (LOC-02): gap the conditioned columns with `scripts/msa/mask_msa.py --a3m <a3m>
     --positions <list> --out <a3m>`; no MSA-on contact spec exists for the atom template and contacts specialist,
     so copy the msaoff spec into the run with `use_msa: true`, or run `runner/predict_rna.py` on it with
     `--use_msa True`.
   - Cross-chain docking: `fleet_specs/contact_specialist_msaon.yaml` (or `_msaoff`).

   Check: smoke one sample first (POOL-05); every log shows `Contact map: N in-contact ... (X mapped, 0 unmapped)`
   with N predicted beforehand (REFERENCE section 9); the satisfied fraction is higher than in the off arm
   (`scripts/conditioning/contact_satisfaction.py <structures> --input-json <json> --out <tsv> --per-pair <tsv>`,
   12 A nucleotide, 10 A ligand). Then judge the feature in step 8.

6. **Rung 2: atom template.** Find a legal donor: the pre-cutoff hits of `scripts/templates/mmseqs_one.py`
   (`<L>.hits.tsv`, same call as step 4) and the structures the brief names, read from `$NUCLEO_PDB_MMCIF_DIR`
   with each release date checked against `leakage_cutoff` (TPL-03). Add hits from the title and near-identity
   search (REFERENCE section 13) to the donor ids from the brief and the literature. Split an NMR or multi-model
   file into one mmCIF per model with gemmi (REFERENCE section 5). Confirm the motif with DSSR in every independent
   copy of it.
   Build the donor with `scripts/conditioning/build_atom_template_donor.py build --donor <cif> --target <target
   numbering pdb> --fit <receptor DONOR=TARGET> --motif <motif DONOR=TARGET> --out-cif <cif> --out-json <json>`:
   superposed on the receptor with base-type-independent atoms, phosphate dropped, only the motif and its direct
   partners mapped, at most 3 slots (REFERENCE section 7). A graft into one of your own pool models (`--graft-into`)
   is closed with `close` (all four ribose centres guarded) and measured with `check`. Merge the `--out-json`
   fragment into the input's `conditioning` block, with the core-and-motif token pin and every other pinned chain
   in one `template_cif` (LOC-05, REFERENCE section 5, SE-12).
   - Ligand pocket or pose: atom-template the donor's pocket nucleotides plus its ligand, mapped by atom name to
     the target, and add atom-wise nucleotide-ligand contacts (rung 1) to pull the pocket in. Leave the ligand's
     `L*` key out of the token pin's `template_chain_mapping`: the ligand token key overrides the atom template
     (LOC-07).
   - Combining rungs: an atom template can anchor the pair while a few contacts pull the rest of the site; keep the
     contacts light (see Pitfalls).

   Run the release file: `runner/predict_rna.py --input_json_path
   <json> --dump_dir <arm out>/<arm id> --load_checkpoint_dir release_data/checkpoints/specialists --model_name
   atom_template_contacts --use_msa True
   --data.template.enable_3D False --data.template.enable_contact False --data.template.atom_template_inject_mode
   both --seeds 101,102,103 --sample_diffusion.N_sample 5 --use_wandb False` (`both` is the validated recipe; the
   command line overrides the embedded config's de novo contact arm settings, MSA off).
   The atom-template features are built from `atom_template_cif` (REFERENCE section 7). Set
   `enable_contact true` only when the JSON carries contact pairs (combining rungs). The token pin
   needs `--data.template.enable_3D true` (not an architecture key, so the command line wins); this departs from
   the specialist's trained template-off state (REFERENCE SE-05), so run a pin-on / pin-off smoke and confirm the
   pin moves the pinned region. The control arm omits the conditioning block (LOC-06). Write a one-member spec
   copy (id = arm id) so `build_pool.py --run` can walk `<arm out>`.
   Check: DSSR calls the constructed motif and its four ribose centres are intact (QC-02 checks) before any
   generation; the logs show `N atoms matched across M residue mappings` and `Template from <file>: N slot(s), M
   mapped tokens` with the predicted counts. The template line only proves the CIF was read, not that the channel
   is live: with `enable_3D` false the model skips it. The atom channel is live by weight layout (REFERENCE
   section 7).

7. **Rung 3: ITT.** Pick the base checkpoint (header of `tutorial/launchers/itt_train.sh`):
   - `release_data/checkpoints/specialists/atom_template_contacts.pt` plus the atom-template input, in training
     and at prediction;
   - a plain fleet member (`release_data/checkpoints/casp_fleet/<member>.pt`, REFERENCE section 8), sequence only.

   Build the supervision with `scripts/conditioning/build_itt_motif.py --input-json <json> --reference <ref>
   --motif A:20-30 --out <motif dir> [--ligand <CCD>] [--atom-template]`: the reference atoms of the motif residues
   only as `coords_motif.csv`, the full sequence as `seq.csv`, and with `--atom-template` a `conditioning.json`.
   Train with `tutorial/launchers/itt_train.sh` (`BASE_CKPT=<base .pt> MOTIF_DIR=<motif dir> OUT_DIR=<dir>
   [ATOM_TPL=1] bsub < tutorial/launchers/itt_train.sh`). It carries the full recipe (train_rna.py takes only
   architecture keys from the base, REFERENCE section 8) with MSA, token templates and chemmap off, no test sets,
   `--use_wandb false` (REFERENCE SE-28) and `--base_dir`. The atom template reaches training only through
   `--data.itt_motif.base_info.conditioning_json_fpath` (ATOM_TPL=1): the `leak_atom_template_*` flags are
   no-ops on that dataset.
   Load a step for prediction (train_rna.py saves `<OUT_DIR>/<run name>/checkpoints/<step>.pt` with no config):
   per step make a directory holding a link `<base stem>.pt` to that file and a copy of the base's
   `<base stem>.nucleo_config.yaml`, then run `runner/predict_rna.py` with
   `--load_checkpoint_dir <step dir> --model_name <base stem>` from steps 9, 14 and 19; with the
   atom-template base put the same `conditioning.json` block in the input and pass `--use_msa False
   --data.template.atom_template_inject_mode both --max_atom_templates 3`.
   Check: the supervision map matches base identity at every residue (SCO-10); the training log shows `[Nucleo ITT
   conditioning] ... atom_template atoms=N` with the atom-template base; the example's coordinate mask covers
   exactly the supervised atoms; every prediction log shows `Checkpoint config: sidecar ...` (not `carries no
   config`); a sequence-only prediction from step 19 moves the motif relative to the base checkpoint; the global
   fold holds (GATE-10).

8. **Rescreen every arm.** Score each conditioned pool with the same `feature_spec.json` plus the native-feature
   clauses (LOC-08). Report per arm: structures on disk (POOL-06), feature rate against its same-checkpoint off
   arm, native-feature rate, per-clause and gate pass rates. Stop at the first rung that works; after a rung fails
   twice, stop spending GPU and mine the existing pools (ESC-09), and log it. When steering X breaks native feature
   Y, put them in different picks (LOC-08). When the feature itself costs geometry (an engulfed ligand distorting
   its pair, a crowded pocket that clashes), report the trade-off with numbers and let the expert choose.
   Check: every arm's log carries its conditioning lines (REFERENCE section 9); a conditioned rate equal to the
   off arm is reported as no enrichment.

9. **Carry hits through relax and hand off.** Relax per RLX-01 to RLX-03 and re-run every detector on the relaxed
   files (RLX-05).
   - RNA-only feature that dies in relax (RLX-06): confirm its residues are clash-free in the raw model, then
     `python scripts/run_openmm_variant.py --input-dir <raw dir> --input-glob <glob> --out-dir <out dir>
     --restrain-atoms CH:RES ... --k-atoms 83680 --flat-radius <A> --chirality-guard` (200 kcal/mol/A^2 on the
     feature, the rest free). It has one stiffness for named atoms and `--openmm-k` restrains every heavy atom, so
     RLX-06's ~10 kcal/mol/A^2 backbone term is not available there; `--chirality-guard` covers C3' only
     (REFERENCE SE-20). Log both.
   - Ligand feature: `scripts/relax_qc/holo_relax.py --input <pdb> --output <pdb> --ligand <RES> [--ligand-ref
     RES=<pdb>]` in an env carrying OpenMM, openmmforcefields, openff-toolkit, RDKit and AmberTools (RLX-03);
     `run_openmm_variant.py` has no GAFF and is untested on ligands. Relax ligand hits with
     `scripts/relax_qc/holo_relax.py` in the activated `$NUCLEO_OPENMM_ENV`, as
     predict-and-select step 13 does.
   - Then `scripts/relax_qc/bundle_qc.py <files> --out qc.tsv [--ligand <RES>]` on every candidate: four ribose
     centres, clashes, ligand-site clashes (QC-01 to QC-03).

   Selection rule for feature hits (screen hits and steer-arm rows alike): they are answer-encoding, so they are
   EXPERT-only and never enter BASE (SEL-01), and steer-arm rows never compete as open-policy members (SEL-03). Hand
   predict-and-select a labelled shortlist, one admissible hit per realised site, each the highest-pLDDT
   gate-passing row of its own cell (arm), for a named number of reserved EXPERT slots; record the rule ("feature
   reserve, N slots") in `rationale.md`. Filter the scored table by the gate yourself, since the open policy ignores
   `gate_pass` (REFERENCE SE-17). `select_picks.py --reserve-conditioned N` mechanises this only for rows labelled
   `ITT_contact` (rename from the spec id, REFERENCE SE-34) and ranks them by gPDE, not by the feature; use it
   only for a contact arm on the atom template and contacts specialist. Hand the shortlist to review-package
   (`agentic/skills/review-package/SKILL.md`) for ChimeraX scenes and the expert brief. A conditioned ligand pose
   is hedged across poses only when the brief names the pose as uncertain (SEL-04), and is labelled imposed
   (REV-02).
   Check: the feature holds on the coordinates that ship; QC-01 to QC-03 pass.

## Outputs

Under the run directory: `feature_spec.json` with a clause table (predicate, detector, threshold, kind, source);
the detector validation record (reference, negative, register-off); `screen/feature_scored.tsv` over every pool;
per-arm inputs, specs, logs and pools; an enrichment table (arm, checkpoint, n, feature rate, per-clause rates,
native-feature rate, off-arm rate); the shortlist of admissible hits, one per realised site, with a column saying
whether the feature survived relax; method text that states each clause's exact criteria and any trade-off left
to the expert. Log rule ids for every decision (GEN-03).

## Stop and ask

Only the GEN-02 points and the rules that add a stop:

- Before any GPU: the clause list and gate, rung, checkpoints, MSA mode, pool size and arms (GEN-02).
- A gate that empties the pool or that every model fails (GEN-02, SCO-08).
- No usable reference file (RES-06), or the expert's residues disagree with DSSR on the expert's own reference
  (REV-04).
- A strong atom template or any ITT (LOC-09).
- A feature that costs geometry elsewhere (step 8): the expert picks the trade-off.

## Pitfalls

- A request about how a pocket surrounds or cradles something is about stacking faces, not pairing edges; a
  pairs-only detector will score it as present while missing it.
- DSSR stacks are long columns, and `ligand_sandwich` counts every member of a column that touches the ligand.
  Restrict to a tight shell (`stack_faces.py` defaults: nearest stacking base within 4.6 A, members within 7 A
  along the ring normal) and report the nearest distance on each face.
- A contact, H-bond or stack count can fire in the wrong pocket. When a reference pose exists, superpose the
  conserved pocket by C1' and report the ligand RMSD per moiety.
- A satisfied contact is proximity, not the feature: two residues within 12 A can form the wrong pair.
- Too many strong attractors on one site collapse the pocket and distort its anchor; a hard ITT and heavy contacts
  on the same site work against each other.
- A restrained minimisation of a constructed donor can invert C1' while bond lengths, H-bonds and stacks all pass;
  QC-02 covers shipped files, so run the donor `check` too.
- A conditioned ligand pose reproduces the template pose by construction; report it as imposed, not predicted
  (REV-02).
