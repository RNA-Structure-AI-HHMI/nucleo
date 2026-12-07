---
name: review-package
description: Use when a finished, relaxed bundle goes to a human reviewer; it builds the ChimeraX scene folder and the
  expert brief, and later turns the reviewer's reply into a checked criteria contract for the next iteration.
---

# review-package

Rules are cited by id from `agentic/PLAYBOOK.md`; mechanics by section from `agentic/REFERENCE.md`. Load the
environment from the checkout root first (`set -a; . ./.env; set +a`; variable names as REFERENCE section 1 defines
them) and `export NUCLEO_ROOT_DIR=$PWD`. Paths are
relative to `$NUCLEO_ROOT_DIR`. Python steps run in `$NUCLEO_INFER_ENV`
(gemmi, matplotlib, `benchmark/scoring`). DSSR, USalign, OST and the scorers run as scheduler jobs, never on a login
node (GEN-07). A step whose tool does not ship (REFERENCE section 16) says so and names its fallback. ChimeraX is
not needed where the run works: the scenes are written and checked here and rendered only on the reviewer's
machine.

## When to use

- predict-and-select (`agentic/skills/predict-and-select/SKILL.md`) or motif-screen-and-steer
  (`agentic/skills/motif-screen-and-steer/SKILL.md`) has shipped a relaxed, QC'd bundle and a person will review it.
- A reviewer has replied and the next iteration must be planned (step 8).
- Not for CASP files: casp-format (`agentic/skills/casp-format/SKILL.md`). A CASP bundle can still get scenes here.

## Inputs

- `$RUN` with `bundle/<name>/rank_0N.pdb` (the shipped models, each raw or a relaxed variant per arbitration) and
  `bundle/<name>/manifest.tsv` (rank, superset name, `pred_id`, shipped variant), `qc.tsv`, `scored.*.tsv`,
  `pool/pool.tsv`, `picks/<name>/` (`manifest.tsv`, `rationale.md`), `relax/<name>/superset.tsv`,
  `relax/<name>/raw/`, `relax/<name>/arbitrated/arbitration.tsv`, the research brief `brief.md`
  (RES-08), `RESULT.md`, `PROVENANCE.md`, `run_log.md`, and the per-chain template CSVs that were fed
  (`fleet_inputs/<L>.templates.csv`, REFERENCE section 4).
- The reviewer's name and the questions the run could not settle (from the research brief's uncertainty axes).
- For step 8: the reviewer's reply, verbatim.

## Steps

1. **Stage the shipped coordinates.** Copy `bundle/<name>/rank_0N.pdb` (every bundle under review) into
   `$RUN/review/iterNN/viz/models/`, named `<bundle>_rank_0N.pdb`. For the `02_template` scene, stage each kept
   template one of two ways:
   - full atom: its source entry `$NUCLEO_PDB_MMCIF_DIR/<ID>.cif` (entry and chain from the run's template records
     or `<L>.hits.tsv`; decompress any `.cif.gz`, since `verify_cxc.py` reads plain `.pdb` / `.cif` only), with its
     CSV-to-entry residue map checked by sequence identity (SCO-10);
   - C1' trace: `selection._template_c1_pdb(csv)` in `scripts/rna_predict_select/selection.py` returns `(path, n)`
     for slot 1 only, chain A, residues numbered from the CSV `resid` column; `n == 0` means the slot is blank (no
     template scene for that chain). The featurizer keys rows by the `ID` suffix (SE-02): check `resid` equals it
     on every row, else renumber. Pass an uncompressed CSV. Copy the temporary file into `models/`, then superpose
     it onto the model in a per-run gemmi script on C1' (`gemmi.superpose_positions`, correspondence checked by
     sequence identity, SCO-10) and write it in the model's frame. The scene says the trace is the fed slot 1.
   Check: `sha256sum` of each staged model equals the file QC ran on (REV-01); the staged file is the one that
   shipped (raw or a relaxed variant, per `relax/<name>/arbitrated/arbitration.tsv` and the bundle manifest), never a
   relaxed variant that failed arbitration (RLX-07); each staged template's residue map (or the trace's
   superposition RMSD) is recorded in `facts.tsv`.
2. **Measure every fact a label or the brief will state** (REV-01, RLX-05), as a CPU job (GEN-07), one row per fact
   in `review/iterNN/facts.tsv` (claim, value, window, tool, file):
   - geometry, on the staged files: base pairs and H-bonds from DSSR via `rna_detectors.run_dssr(pdb)` in
     `scripts/rna_predict_select/rna_detectors.py` (`$DSSR_BIN`, `--more`, its own temporary directory per call,
     SE-33); each pair's H-bond list is its `H-bonds[n]: "N1(imino)-N3[2.92],..."` line, in which each bond's first
     atom is on nt1 and the second on nt2 of that pair's header (`O6(carbonyl)-N4(amino)[2.86]`: O6 on nt1, N4 on
     nt2). An empty return is a failed run, not "no pairs" (SCO-07);
   - template agreement: `selection.chain_obedience_tm(pred_pdb, chain, templates_csv)` on each staged model against
     the CSV that was fed (`$NUCLEO_USALIGN`). It measures slot 1 only; `None` is a failed measurement (blank slot,
     chain absent, USalign failure), never "no agreement" (SCO-07). Never reuse selection's obedience TM, which ran
     on the raw picks and only for template-fed members. Or a core C1' RMSD from a per-run gemmi script over a
     correspondence checked by sequence identity (SCO-10);
   - TM or lDDT to any related structure: `python -m scoring.score pair --model M --reference R`, run from
     `benchmark/` (it reads `$NUCLEO_OST` and `$NUCLEO_USALIGN`);
   - confidence (pLDDT, pTM, ipTM, gPDE): these do not survive relax. Take them from the raw candidate's summary
     JSON (`summary_path` of its `pred_id` in `pool/pool.tsv`) and cite the JSON in `facts.tsv`. Map by name, never
     by pick order: the bundle manifest gives each rank's superset name and variant, `relax/<name>/superset.tsv` maps
     that name to `pred_id`, and `arbitration.tsv` holds the variant's row. A rank can be a later superset candidate
     that replaced a failing pick (RLX-07), absent from `picks/<name>/` and under a superset name other than its
     rank. Confirm the mapping (REV-01) on files: the staged file's sha256 equals the `path` of the one
     `arbitration.tsv` row for that superset name with `shipped` = `yes` (its `c1_drift` 0 for `variant` raw, else
     inside `--min-drift` to `--max-drift`, default 0.01-1.0 A), and `relax/<name>/raw/<superset name>` has C1' RMSD
     0 to the `pred_id`'s `pdb_path` (`c1_coords` and `drift` in `scripts/relax_qc/arbitrate_relax.py`: no
     superposition, matched by chain and residue). Relaxed coordinates never match the raw file exactly, so a
     coordinate match against `picks/` cannot confirm a relaxed rank;
   - ligand or holo targets: pose spread and per-moiety RMSD after pocket superposition with
     `scripts/rna_predict_select/ligand_pose_check.py <shipped rank files> --reference <ref> --ligand
     <CCD|CHAIN:RES> [--moieties JSON] --out pose.tsv` on the holo-relaxed shipped files (reference: a homolog with
     the ligand, or rank_01 for the spread); the ligand-site clash count from `qc.tsv` (QC-03).
   Check: every number you plan to print has a row; proxies are labelled as such (GEN-04).
3. **Choose the scenes** for this target's quality axes. Archetypes, one `.cxc` each:
   `open_all.cxc` (all shipped models matched on the determined core, core one grey, each model's uncertain region
   its own colour; the entry scene the brief names); `01_overview` (chains, domains or segments); `02_template`
   (a top model on its template, templated vs untemplated, measured agreement in the label, which says "reproduces"
   or "obeys" the template, never "accurate", REV-02); `03_<motif>` (the defining element as sticks, residue pairs
   named); `04_<site>` (interface, pocket or catalytic site; a hypothesis labelled as one, REV-02);
   `05_<bundleA>_vs_<bundleB>` when more than one bundle ships. A region the inputs leave unconstrained is named as
   such in its scene's label, with the reason.
   Check: each scene answers one question you can write in a sentence for the README. Then stop and confirm the
   scene list with the user before writing any scene (Stop and ask).
4. **Write the scenes.** Use only the verbs `scripts/verify_cxc.py` accepts (`2dlabels close color distance graphics
   hide lighting matchmaker nucleotides open set show style transparency view`). Each file starts `close session`,
   then `set bgColor white` and `graphics silhouettes true`; opens `models/...` by relative path; carries a
   `2dlabels` legend stating what is shown and the measured value from `facts.tsv`; hides a chain with
   `transparency <spec> 100 target c`; superposes every multi-model scene of full-atom models with a chain- and
   residue-restricted `matchmaker #2-N/A:<core> to #1/A:<core>` (a template entry by its auth chain id and auth
   residue numbers); writes each `distance` with two fully qualified atoms (`#M/CHAIN:RES@ATOM`) taken from DSSR's
   H-bond line for that pair, first atom on nt1, second on nt2 (step 2). A C1' trace is never matchmakered
   (matchmaker pairs C4' atoms, which a trace lacks): open it pre-superposed from step 1, add the comment
   `# PRE-SUPERPOSED: C1' RMSD <x> A`, and draw it with `show #N atoms` and `style #N sphere` (it has no
   cartoon). This passes `verify_cxc.py`; how it renders is unconfirmed without ChimeraX, so say so in the README.
   Check: step 5.
5. **Verify.** `python3 scripts/verify_cxc.py $RUN/review/iterNN/viz` (exit 0 required; it checks vocabulary,
   arguments, paths, residue and chain specs, the start line, hide-models, the legend, the shared frame, and measures
   each drawn distance against `--max-distance`, default 3.5 A). Fix and re-run until it passes, then copy the
   script into `viz/` so the reviewer can re-run it.
   Check: its real output is pasted into the README; state that it does not check framing, colour legibility or
   whether a label's claim is true (REV-05).
6. **Write `viz/README.md`**: how to run (`open open_all.cxc` in ChimeraX), one row per scene (what it shows, what to
   judge), that the files are the shipped coordinates (raw or relaxed per rank, as the bundle manifest records),
   which `2dlabels` claims were re-measured on the staged coordinates and with which detector (from `facts.tsv`),
   that the scenes are unexecuted and the reviewer may need to adjust `view` framing and label size, and the
   target's least constrained region.
7. **Write the expert brief** (REV-06). Copy `agentic/templates/expert_brief_TEMPLATE.md` to
   `review/iterNN/expert_brief.md` and fill every section from `facts.tsv`, `qc.tsv` and the run records. No 3D
   viewer, no structure image or render: point each model row at its scene name. Figures are PNG or JPEG (the
   builder refuses SVG): draw a secondary-structure diagram as PNG, or rasterize an SVG first with `rsvg-convert`
   (system PATH). On a ligand or holo target the brief's clash column carries the ligand-site clash count from
   `qc.tsv` (QC-03) and names the check that covers the ligand (QC-06): OST skips non-CCD ligands and the global
   clashscore dilutes pocket clashes. Section 7 gets 4-8 questions, each with its alternatives and the action under
   each answer. Build and render (`$NUCLEO_HTMLPDF_ENV` is an env prefix holding `wkhtmltoimage` and
   `wkhtmltopdf`; ImageMagick `convert` is on the system PATH):
   ```
   python scripts/review/build_expert_brief.py expert_brief.md -o expert_brief.html \
       --models <staged rank files> --labels ... [--scores scores.tsv --score-cols ...] [--pdf expert_brief.pdf]
   "$NUCLEO_HTMLPDF_ENV/bin/wkhtmltoimage" -q --enable-local-file-access --width 1080 expert_brief.html full.png
   convert full.png -crop 1080x1400 +repage band_%02d.png
   ```
   `plot:confidence` reads pLDDT from the shipped files' B-factors (native on a raw rank, restored from the raw file
   on a relaxed one, SE-21).
   Check: the builder exits 0 (it fails on an unfilled placeholder or a remote image); `grep -ci
   '<script\|3dmol\|webgl'` on the HTML returns 0; every number in the brief matches a `facts.tsv` row (REV-01); on
   a ligand target `qc.tsv` and the brief carry the QC-03 count; you have looked at every `band_NN.png` and every
   figure shows. Then stop and ask before anything is sent (Stop and ask).
8. **Fold in the reply.** Record each answer, summarised and dated, under its question in
   `review/iterNN/expert_brief.md`. An answer that corrects a research fact also goes into the research brief's
   (`$RUN/brief.md`) append-only correction log, and the corrected fact is grepped through every artifact
   (GEN-03, RES-18). Then, before any restraint, template, scorer clause or GPU job:
   - audit every residue number and element name the reviewer gives against the target sequence: derive any
     renumbering offset by the uniqueness test of RES-13 as a per-run script, and where a name and range disagree
     score both readings as separate columns; send each derivation back as a question and hedge until confirmed;
   - where the data contradicts the reviewer, say so with numbers and ask (REV-04);
   - write `review/iterNN/criteria.md`, frozen: one row per ask with the exact predicate, metric authority,
     threshold and the current bundle's measured value (REV-03). For structural asks write a feature spec
     (motif-screen-and-steer steps 1-3) and score the current bundle with `scripts/rna_predict_select/score_pool.py
     --spec <spec> --pool <tsv> --out <tsv>` over a small pool TSV: the picks' rows copied from `pool/pool.tsv`,
     `pdb_path` pointed at the shipped `bundle/<name>/rank_0N.pdb`. When the bundle has several RNA chains write each
     position as `[chain, resid]` (a bare resid raises); with one RNA chain (a protein-RNA bundle too)
     positions are bare resids;
   - only unmet criteria start iteration NN+1, through motif-screen-and-steer (a local feature) or predict-and-select
     (inputs, templates, selection), under their defaults: the Nucleo CASP fleet with JohnTBM-format CSVs and
     `template_gate: none` (POOL-01). Nucleo post-CASP is a named option (TPL-01): MMseqs-format CSVs from
     `scripts/templates/mmseqs_one.py` (`--db`, a WORK dir from `scripts/templates/mmseqs_templates.py
     build-db`) through its eval gate, else the template-free spec `fleet_specs/nucleo_post_casp_tplfree.yaml`. A
     template the reviewer names is still date-gated and gets a TRUST / SUSPECT verdict (TPL-03, TPL-07), a SUSPECT
     chain stays blank (TPL-08), at most 4 templates in total (TPL-11). For the fleet, write each chain's CSV with
     `python scripts/templates/build_template_csv.py --input_json $RUN/fleet_inputs/bare_input.json --chain <L>
     --out_dir
     <dir> $NUCLEO_PDB_MMCIF_DIR/<ID>.cif:<auth chain> [... | <csv>:K]` (slots in the order given, C1' of the
     residues aligned to the chain; `<csv>:K` reuses slot K of a CSV built for this chain; no slot writes the blank
     file); its printed `identical` count per slot is the SCO-10 check. It writes no identity columns, so
     Nucleo post-CASP's eval gate passes none of its slots: for Nucleo post-CASP take the entry from `mmseqs_one.py`
     when
     its db holds it. MSAs per MSA-01; the de novo contact arm only if the campaign shape turns it on (on benchmark
     runs whenever its trigger fires, off on eval runs unless the run asks; ESC-02, ESC-04); no base-pair-probability
     input. Web research to
     check the reviewer's sources is on in every mode; on benchmark and eval runs only sources released before
     `leakage_cutoff` (RES-01).
   Check: `criteria.md` exists and shows which asks the current bundle already meets before any GPU is requested.
   The new bundle comes back through this skill as `iterNN+1`.

## Outputs

```
$RUN/review/iterNN/
  facts.tsv          every stated number with its tool and file
  viz/               open_all.cxc, 0N_*.cxc, models/, README.md, verify_cxc.py
  expert_brief.md  expert_brief.html  [expert_brief.pdf]
  criteria.md        after a reply: frozen asks, predicates, baselines, met / unmet
```

## Stop and ask

These are review-package's own stop points, in addition to GEN-02's:

- The scene list, at the end of step 3, before any scene is written.
- The open questions, before writing the expert brief's section 7.
- Before the brief or the scenes leave the run directory: who receives them and how. Do not upload or publish
  either anywhere without the user's go; targets may be unreleased.
- A reviewer number that fails the identity or offset audit, or data that contradicts the reviewer (REV-04).
- The criteria contract and the next campaign shape, before any GPU use (GEN-02).
- A reviewer-supplied figure you cannot reproduce (for example an SS diagram whose pairs or energy you cannot
  recompute): ask before embedding it.

## Pitfalls

- The verifier reads only `*.cxc` at the top of the folder it is given; scenes in a subfolder are never checked.
  Keep scenes in `viz/` and models in `viz/models/`.
- `--max-distance` applies to the whole folder. For a deliberate longer dash (salt bridge, centroid gap), first run
  at 3.5 to list every dash above it, then raise the bound and caption each listed dash with what it is.
- A proven verb with the wrong argument still fails in ChimeraX: `style` takes `stick`, `ball` or `sphere` only
  (ribbons are `show cartoon`), `nucleotides` only the forms the verifier lists. Use only these colour names, which
  have rendered correctly: black, byhetero, cornflower blue, firebrick, gainsboro, gold, gray, light gray, medium
  purple, navy, orange, orange red, red, sea green, steel blue. Keep label text plain ASCII; the verifier ignores
  label text.
- A dash to the wrong acceptor at 3.4 A passes the distance check. Take both atoms from DSSR's H-bond line for that
  pair (first atom on nt1, second on nt2), never from the pair type.
- On a permuted or multi-block template, `matchmaker` on one contiguous block only (naming both can mis-pair
  them) and say in the label that the other block is an independent check. Write the template spec with the
  entry's auth chain id and auth residue numbers (the verifier and ChimeraX read author numbering); a chainless
  range can match several chains of a multi-chain entry.
- An entry from the mirror keeps its author numbering, which can start anywhere; a shipped model is numbered 1..N.
  Map by sequence identity (SCO-10), never by number.
- The builder passing is not the page looking right: look at the rendered bands.
