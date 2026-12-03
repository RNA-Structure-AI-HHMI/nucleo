# A2445 expert arm (DASLAB_AI_HHMI, TS820): recipe

49 models + `confidence.txt`, uploaded 2026-07-29 and reported accepted. A2445 was an all-group target (human
deadline 2026-08-22). No expert round was run and nothing was uploaded later, so this bundle is final.

**The coordinates are identical to the server arm's `iteration_02`** (concatenated-ATOM md5
`d423656caf86424e5c75c5f2da8383b5` for both). Per model the uploaded files differ from the server's only in the
AUTHOR line; `confidence.txt` has the same scores under `A2445TS820_N` names. The science is in
`../server/RECIPE.md` steps 1-8; the upstream scripts are in `../server/scripts/`.

PARTIAL: CASP's prediction download does not contain A2445, so what CASP holds was not audited.
`submission/A2445TS820.no_author.tgz` is our uploaded bundle with the AUTHOR line removed; not byte-identical to
the uploaded tarball (md5 `23bd9e03fce065e4d54675f233f010f1`). PARTIAL: "accepted" comes from the operator's report.

## Code state

Derivation on 2026-07-29 at commit `dev:02` (branch `dev`, uncommitted edits in files not used
here); `scripts/rebuild_5p_phosphate.py` is repo `scripts/` at `dev:03` (the fixed version). The coordinates
themselves come from the 07-23 server pipeline at `dev:01`.

## Steps

1. Server arm steps 1-8 (pool, ingest, clustering selection, relax, re-relax, swaps, format): `iteration_01`.
2. **Copy to this group**, with the same METHOD correction as the server re-upload:
   ```bash
   python3 scripts/copy_ensemble_arm.py --src submission/iteration_01/A2445 --src-group 859 \
     --dst-group 820 --author <AUTHOR> --out-root submission/ai_hhmi \
     --method-sub "times pLDDT" "combined with pLDDT"
   ```
   Asserts ATOM records unchanged per model and exactly one METHOD hit per file; renames `confidence.txt`
   entries 1:1 with scores untouched.
3. **Rebuild residue 1's phosphate** with the fixed helper:
   ```bash
   python3 scripts/fix_5p_in_ts_bundle.py --bundle submission/ai_hhmi/A2445 --ens ensemble
   ```
   Changes at most 3 ATOM lines per model (P/OP1/OP2); requires >= 2.2 A to every other atom afterwards
   (minimum 2.62 A). It maps each model back to its source prediction through `ensemble/selected.tsv` and
   `ensemble/final/`, so it only runs inside the campaign folder.
4. **Re-tar** `./A2445` as `A2445TS820.tgz` (Python `tarfile`, see `PROVENANCE_AI_HHMI.md` in the campaign).
5. **Validation.** `scripts/validate_ensemble_submission.py` VALID; `scripts/check_vs_official_template.py` 49/49
   against CASP's RNA template; OST 0/0/0 and Phenix mean 0.143 / max 0.41 on MODEL-stripped copies
   (`scripts/run_qc_verify5p.sh`, LSF 153231034).

PARTIAL: steps 2-4 ran interactively and their output was not logged; the assertions are in the code.
