---
name: casp-format
description: Use when a finished, relaxed and checked five-model bundle must become CASP TS submission files that pass
  the format checker.
---

# casp-format

Formatting and checks only: no prediction, selection or relax. Rules are in `agentic/PLAYBOOK.md` section 11 (CASP-01
to CASP-06), mechanics in `agentic/REFERENCE.md` (sections 10 and 15). Script paths are relative to the checkout
(`$NUCLEO_ROOT_DIR`). Load the
environment first (`set -a; . ./.env; set +a`, REFERENCE section 1) and run Python in `$NUCLEO_INFER_ENV`;
`bundle_qc.py` reaches OST through `$NUCLEO_OST` and Phenix through `$NUCLEO_PHENIX_ENV`. The bundle comes from
predict-and-select (`agentic/skills/predict-and-select/SKILL.md`).

## When to use

- A real CASP target with a shipped bundle: `$RUN/bundle/<name>/rank_0{1..5}.pdb` (relaxed, rank order fixed by the
  selection record), its `manifest.tsv`, and the relax superset it was built from (`$RUN/relax/<name>/raw/`,
  `superset.tsv`), which holds the raw file of each shipped rank (step 2).
- Not on benchmark or eval runs. Ensemble (A) targets: Pitfalls.

## Inputs

| input | notes |
|---|---|
| `$RUN` | the predict-and-select run directory; this skill writes under `$RUN/casp/` and logs to `$RUN/run_log.md` (GEN-03) |
| bundle(s) | one per server, with its manifest and relax superset (raw files) |
| target id | its first letter sets the chain rule (CASP-01) |
| official template | the organizers' per-target PDB; ask if absent |
| accepted file | optional known-accepted submission, the strongest atom-set check |
| CASP ligand id | holo targets: the id on the target page (e.g. `l01`), not the CCD code; one per ligand |
| TS group number | from the user, per server; used in the filename |
| AUTHOR code | the user's, entered only in the user's own shell at build time (step 6); the agent never sees, types or logs it (CASP-06) |

## Steps

1. **Confirm the job (GEN-02).** Show the user target id, type, bundle per server and the template; get the TS group
   number per server. Check: the user said yes, and `$RUN/run_log.md` records the type and chain rule.
2. **Verify the bundle and find each rank's raw file (RLX-04, RLX-07, QC-01 to QC-03).** `python
   scripts/relax_qc/bundle_qc.py $RUN/bundle/<name> --glob 'rank_*.pdb' --out $RUN/casp/qc_bundle.<name>.tsv
   [--ligand <RES>]`. Holo targets: `lig_clashes` must be 0 on every model (QC-03;
   `scripts/relax_qc/ligand_site_clash.py` on the deposited holo structure, if one exists, should read ~0). Bundle
   rank N is not always pick N: a replaced rank holds a later superset candidate. Its raw file is
   `$RUN/relax/<name>/raw/<superset name>`, with the superset name and `pred_id` read from that rank's row in
   `$RUN/bundle/<name>/manifest.tsv` (when EXPERT equals BASE and was relaxed once, use the relax directory that was
   run). Never take it from `$RUN/picks/`: the builder matches atoms by (chain, residue, name), so another model's raw
   file builds and passes the checker with that model's pLDDT and 5'-phosphate. Write `$RUN/casp/raw_map.<name>.tsv`
   (bundle rank, superset name, `pred_id`, absolute raw path). Do not patch B-factors or the 5'-phosphate by hand:
   the build (step 6) takes them from these files. Check: bundle_qc exits 0 (a failing model goes back to
   predict-and-select, RLX-07, it is not fixed here); per rank, `superset.tsv` gives the manifest's `pred_id` for
   that name, and the raw file is byte-identical (`cmp`) to that `pred_id`'s `pdb_path` in `$RUN/pool/pool.tsv`.
3. **Chain map (CASP-01).** The official template holds one copy of each unique chain. Map each source chain (fleet
   letter, REFERENCE section 2) to its template entity; the first copy takes the template's label, extra copies the
   next free label of the same type (numeric for RNA, alphabetic for protein). Write `$RUN/casp/chain_map.tsv`
   (source letter, template entity, CASP label, in the template's chain order) and the same pairs as the builder's
   `--chain-map` string (`B:A,A:0`; `X:-` drops a chain). Check: every source chain is listed and every template
   entity has a copy; the builder's own check of the map (it refuses one that breaks the target-type rule) runs in
   the step 6 dry run. Ligand chains are not in this map (step 7).
4. **Residues.** Per chain, compare model 1's (residue number, resname) list with its entity's template chain. Check:
   same numbers and identical sequence on every copy. `casp_build.py` neither renumbers nor renames: a template that
   numbers from another start, or a modified nucleotide (it must take its parent base's resname and atom set; the
   builder calls a chain with a 3-letter non-amino-acid resname protein), needs a few gemmi lines under
   `$RUN/scripts/` writing renumbered or renamed copies of every rank (and raw file) before the build, never residue
   trimming; record it in `run_log.md`. The builder reads ATOM records only: a modified nucleotide written as HETATM
   is dropped without a message (the checker then reports missing template atoms), so the script writes it as
   ATOM.
5. **METHOD text (REV-01, ESC-10).** Write `$RUN/casp/method.<server>.txt`, one paragraph per line: model set and
   spec, MSA source, template source and cutoff, optional arms and conditioning used (de novo contact arm, contact
   steering, atom templates, ITT), selection policy as recorded, relax recipe with per-rank arbitration, pLDDT and
   phosphate restore, and the self-derived-contact disclosure if one applies. The builder wraps each line at 72
   characters after `METHOD ` (records stay within 80 columns). Check: every number regenerated from the shipped
   files.
6. **Build (CASP-02, CASP-03).** The builder's record layout is in its docstring (`--help`) and CASP-03.
   - Command: `<python> <checkout>/scripts/casp/casp_build.py --target <id> --inputs <run>/bundle/<name>/rank_01.pdb
     ... rank_05.pdb --raw <the five raw paths of raw_map.<name>.tsv, in rank order> --chain-map <pairs>
     --method-file <run>/casp/method.<server>.txt --output <run>/casp/<TARGET>TS<group>.pdb`. `<python>` is
     `$NUCLEO_INFER_ENV`'s interpreter (`mamba run -n $NUCLEO_INFER_ENV python -c 'import sys;
     print(sys.executable)'`); `--raw` needs numpy. Filename: the numeric TS group, never the AUTHOR code.
   - Dry run by the agent, to a scratch file never shipped (the builder does not create the directory): `mkdir -p
     $RUN/casp/dryrun`, then the command with `--output $RUN/casp/dryrun/<server>.pdb`, prefixed `CASP_AUTHOR=DRYRUN`
     and with `</dev/null`. It tests the chain map, the atom layout across models, the 5'-phosphate rebuild and the
     80-column limit; fix any refusal before the user builds.
   - Write `$RUN/casp/build.<server>.sh` holding only the command, with no code in it and every path absolute,
     interpreter included (no `$RUN` or other variable: the user's shell may not set it). The user runs it in their
     own terminal: `read -rs CASP_AUTHOR; export CASP_AUTHOR; bash <run>/casp/build.<server>.sh; unset CASP_AUTHOR`.
     The builder reads the code from `CASP_AUTHOR` (or one line on stdin) and never prints it; the agent takes over
     once the file exists.
   - Check: the `--raw` list in `build.<server>.sh` equals raw_map's paths in rank order; MODEL 1 to 5 match the
     bundle ranks by coordinate match (all atoms but residue 1's phosphate); servers sharing picks have identical
     ATOM lines.
   - From here on the agent never prints, copies or splits the header: every read, copy, split and log of a TS file
     keeps only MODEL, PARENT, ATOM, HETATM, TER and ENDMDL records (e.g. `grep -E
     '^(MODEL|PARENT|ATOM|HETATM|TER|ENDMDL)'`), never `head`, `cat` or a whole-file copy (CASP-06).
7. **Ligands and assemblies (CASP-05).** M targets ship the full assembly; R and M targets can both be holo. Per
   ligand: `python scripts/casp/casp_add_ligand.py --ts <TS> --ligand-code <resname in the bundle> --ligand-id <CASP
   id> --sources $RUN/bundle/<name>/rank_0N.pdb ... --raw <raw_map path of rank N> ... --out <TS_holo>`, with `none`
   as the source of a model that has no ligand and `none` at the same place in `--raw` (the two lists must have the
   same length). Coordinates come from the shipped (holo-relaxed, RLX-03) bundle file, B-factors from the raw pLDDT
   by atom name (it fails if the two name sets differ). It writes the ligand as HETATM on the next free numeric
   chain label, resname = CASP id, prime-free names, then its own TER; do not pass `--chain` (CASP-04). It adds one
   ligand id, one copy, per file and refuses a file that already has HETATM: a target with several ligand ids or
   copies has no tool yet; stop and ask (fallback: a per-run script under `$RUN/scripts/` writing one chain, one id
   and one TER per ligand). Check: ligand atom count per model as recorded in `run_log.md`; no ligand B-factor is 0.
8. **Format check (CASP-04) and final QC.**
   - On every file, apo or holo: `python scripts/casp_format_check.py <file> --template <official> [--accepted
     <ok>]`, appended to `$RUN/casp/format_check.log` (it never prints the AUTHOR record); take the exit code from
     the checker itself, not from a pipe.
     Ship only on exit 0. Its ligand-chain rule is REFERENCE SE-27, its blind spots are in Pitfalls. A TER-count
     failure on a holo file means the ligand chain lost its TER. Never relabel the ligand chain.
   - Split the final file into one PDB per MODEL (a few lines under `$RUN/scripts/`, keeping only the records step 6
     lists) and re-run `bundle_qc.py` on them, with `--ligand <CASP id>` on holo files, writing
     `$RUN/casp/qc_final.<server>.tsv`: the phosphate rebuild changed coordinates, and these are the shipped ones
     (QC-01).
   - Check: one PASS per file, bundle_qc writing `qc_final.<server>.tsv` exits 0, plus the manual checks in
     Pitfalls.
9. **Hand off.** Give the user the files and the logs (holo: the ligand chain label per file; Known gaps); the
   upload is theirs. A re-cut later copies MODEL blocks verbatim (CASP-06).

## Outputs

`$RUN/casp/`: one PDB per server, `raw_map.<name>.tsv`, `chain_map.tsv`, `method.<server>.txt`, `build.<server>.sh`
(no code), `dryrun/` (dummy AUTHOR, never shipped), `qc_bundle.<name>.tsv`, `qc_final.<server>.tsv`,
`format_check.log`; entries in `$RUN/run_log.md`; per-run scripts under `$RUN/scripts/`. No AUTHOR code anywhere
except the submission header.

## Stop and ask

- Before any formatting step, and for the TS group number each time (GEN-02); the AUTHOR code only as step 6 says.
- No official template, or one that looks wrong (every atom of a valid model "not in template", wrong molecule type):
  contacting the organizers is the user's call.
- A rank whose raw file cannot be tied to its manifest `pred_id` (step 2).
- A check fails and the fix would change coordinates beyond the phosphate, or a chain label beyond the step 3 map,
  or the ligand chain beyond `casp_add_ligand.py`'s default label.
- Several ligand ids or copies (step 7), an ensemble target, a paired R / M target id; the upload itself.

## Pitfalls

- The checker keys template atoms by chain type, not chain id: RNA chains with the same numbering merge, so a missing
  copy or swapped chain order passes. Steps 3 and 4 are the check.
- The checker does not test occupancy, duplicate residues, header order, METHOD width or modified-nucleotide
  resnames; for ligands it does not test that the id matches the target page, the atom count per model, one residue
  per ligand chain or the ligand B-factors (its uniform-B check is per model); it passes 6 models (ship 5);
  `--accepted` diffs model 1 only; with no official template, a self-template makes the atom-set check vacuous, so
  pair it with `--accepted` (SE-27). Check these yourself.
- A model may lack the ligand when its checkpoint strips ligands (a holo / apo mix was accepted, measured on 1
  target); record the expected ligand count per model before the build.
- A paired R / M target gets two files from the same inputs: M the full assembly, R the RNA chains only (`--chain-map`
  with `X:-` for each protein chain). Their RNA records (coordinates, names, B-factors) are expected identical apart
  from serials, but residue 1's P/OP1/OP2 may differ when a protein chain sits near an RNA 5' end (the R build drops
  the protein before the phosphate rebuild). Diff the RNA ATOM records of the two files and accept only that
  difference.
- Ensemble (A) targets: 10 to 100 separate model files, a confidence file, a tarball and their own upload gateway.
  No builder: stop and ask; check the result with `python scripts/casp/validate_ensemble_submission.py
  <dir>/<target> --target <id> --template <official> --tarball <tgz>`. An A target may be RNA only; its RNA chains
  stay numeric.

## If an upload is rejected

| verifier message | cause | fix |
|---|---|---|
| "all chain_id's have to be alphabetic symbols" | a protein chain labelled numerically on an M / A target | protein chains A, B, ... in the chain map (CASP-01) |
| thousands of "not found in the template" on one chain | that chain's id is not in the template | fix the chain map; never strip OP3 / OXT |
| every atom of a valid model "not found in the template" | the official template is wrong | Stop and ask |
| template P/OP1/OP2 "not found in the model", or residue 1 O5' and every residue-1 atom listed | residue 1 shipped as a bare 5'-OH | rebuild with `casp_build.py --raw` (step 6) |
| a few "not found in the template" | wrong atom names, non-standard or modified residues | match template names (step 4); only OP3 / OXT are allowed extras |
| all residues have the same B-factor | B-factors not restored | rebuild with `--raw` (step 6) |

## Known gaps

- The ligand chain label CASP accepts rests on one accepted M file (next free numeric label); an alphabetic ligand
  label is untested, and the checker fails it.
- No tool for several ligand ids or copies in one file, and no builder for ensemble (A) targets (step 7, Pitfalls).
