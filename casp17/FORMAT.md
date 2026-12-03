# CASP17 record format

A clean, shareable RECORD of what we submitted for one CASP17 target and how it was made. It is not guaranteed to re-run
(the commit is recorded as a `dev:NN` label for a commit in the internal development repository). One folder per
target; R / M pairs and v1 / v2 variants of one molecule share a folder.

```
casp17/<TARGET>/
  README.md        what the target is (molecule, chains, length, ligands, method of the experimental structure if known),
                   the approach of each submitted arm and why, 3-5 general lessons, open questions. Expert feedback is
                   SUMMARISED in our words (no verbatim quotes, no names of reviewers). Plain, concise English.
                   Attribution terms (casp17/README.md, "Attribution and terms"): research agent, critic agent,
                   agent session, workflow choice, operator, collaborator; "expert" only for the human feedback of
                   the TS820 arm.
  inputs/          what went in: sequences / input JSONs, MSAs (or their location if > 5 MB), template CSVs and where they
                   came from, constraints (contacts, atom templates), fleet specs. Only files the final arms used.
  <arm>/           one folder per arm CASP holds: base/ (TS488 DASLAB_HHMI_BASE), server/ (TS859 DASLAB_AI_HHMI_SRV),
                   expert/ (TS820 DASLAB_AI_HHMI). Only arms CASP actually holds.
    RECIPE.md      commit (`dev:NN` label, branch label; "uncommitted diff" if so), checkpoints (file names under
                   release_data/checkpoints/), flags, seeds / samples, selection rule, relax, formatting; every step that
                   produced the submitted models, in order. "PARTIAL:" lines where the record is incomplete.
    scripts/       the minimal scripts that produced the submission, copied from the campaign as they were (records; site
                   paths and internal names are replaced by placeholders). Not exploration, not superseded versions.
    submission/    the models exactly as CASP holds them: the per-model files <TARGET>TS<grp>_<k>, the held ligand-pose
                   files <TARGET>LG<grp>_<k> where CASP holds them (and, if it is byte-identical, also our local bundle
                   file under its original name).
    models.tsv     one row per submitted model: model (1-5 or ensemble index), source (checkpoint / seed / sample, or the
                   external tool: AlphaFold3 server, MassiveFold, Protenix server, collaborator build), confidence
                   (pLDDT etc. if recorded), how it was picked, the local file it came from (as an opaque `src:` id).
  SHA256SUMS       of every file in the folder except itself.
```

## Rules

- The authority on what was submitted is the set of files CASP holds: each `submission/` folder, and CASP's public
  archive of CASP17 predictions ([README.md](README.md), "What was submitted: the authority"). When a campaign record
  disagrees with them, the held files win and the README says so in one line.
- NEVER write a CASP group registration / AUTHOR code (`dddd-dddd-dddd`). Group names (DASLAB_HHMI_BASE, ...) and model
  numbers (TS488 / TS859 / TS820) are fine.
- Do not copy: other groups' models, external predictors' run folders, publisher PDFs or figures, expert feedback
  verbatim, pools, superseded or unsubmitted bundles, memory files. A non-Nucleo model that IS in a submitted bundle
  stays in submission/ and is labelled in models.tsv.
- No reference to memory files (anything under ~/.claude, "memory"), no `[[...]]` links. A `docs/<file>` name refers
  to the Nucleo development repository; this repo's `docs/` may not have that file.
- Ground truth: CASP17 reference structures are not ours to ship; do not copy any. Not every CASP17 target we
  predicted is recorded here.
- Runs before 2026-10-16 passed `--inference_dropout True`, which was a no-op then (no dropout applied). Say so in
  RECIPE.md where it appears; a re-run drops the flag (the current runners refuse it).
- Checkpoints beyond the fleet (ITT-overfit, the contact or atom-template specialist, collaborator members): name them in
  RECIPE.md. The contact specialist and the atom template and contacts specialist are released; the others are not
  (see the glossary in [README.md](README.md)).
