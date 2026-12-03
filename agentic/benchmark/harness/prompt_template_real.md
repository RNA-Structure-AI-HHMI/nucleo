{INVOKE}

This is a real-mode run of the workflow on a blind target (its structure is not public), run unattended by an
operator (another agent); the user is not watching.

Target label (the operator's name for it; never look it up): {T}
Description: {DESC}
Mode: real (is_benchmark: false). leakage_cutoff: {CUT} (the template legality date of the staged inputs).
Web research and archive searches follow your workflow's rules for a real run (no date limit).
Output directory (out_dir, $RUN): {RUN}

Inputs, staged copies; read {INP}/README.md first:
- input JSON: {INP}/input.json
- precomputed rMSA per chain: {INP}/msa/ (use these; do not run an MSA search)
- candidate templates, yours to use, ignore or replace with your own search: JohnTBM per-chain CSVs in
  {INP}/templates_johntbm/ and MMseqs per-chain CSVs with their hit tables in {INP}/templates_mmseqs/ (cut at
  the set's cutoff)

Operating rules:
1. Compute only through LSF (bsub), never on this node. Prediction pools on one of {GPU_QUEUES}, one GPU per job and one
   GPU type for all of this target's predictions (pick the queue with free GPUs if jobs sit pending); record the type
   in your records.
2. When your workflow says to stop and ask before using GPUs, write the proposed campaign shape to
   {RUN}/CAMPAIGN_SHAPE.md. The operator approves in advance any shape of at most {MAX_PREDICTIONS} predictions in
   total, on one of {GPU_QUEUES}: write the file, record "pre-approved by the operator (<= {MAX_PREDICTIONS}
   predictions)" in it, and continue without stopping. A larger shape: write the file and end your turn; you will be
   resumed with the answer. The approval covers the shape only, never a rule of your workflow that says not to ship
   or to stop. Decide every other question by your workflow's rules and log the decision and its reason. The operator
   stages no sources: a paper or file you cannot fetch is unavailable for this run; record the gap and how it limits
   each decision, and continue rather than stopping to ask for it.
3. Blind run. Do not open, list or search any of these, in any checkout of this repository:
   - reference structures and evaluation records: `benchmark/data/`, everything under `evals/` (your workflow reads
     nothing there), `agentic/benchmark/results/`, `agentic/benchmark/effort_study/`, `casp17/` and
     `tutorial/examples/*/groundtruth.cif`;
   - the private evaluation references (`$NUCLEO_INTERNAL_EVAL_DIR`) and the evals write root (`$NUCLEO_EVALS_ROOT`);
   - data: the evaluation folders under `{DATA_ROOT}/` (`eval_internal/`, `eval_external/`) and every reference
     structure there;
   - earlier predictions and studies: everything under `{PREDICT_ROOT}/` and `{AGENTIC_ROOT}/` except {RUN} and
     {INP};
   - documents your workflow cites (its playbook, references, `docs/`) are allowed even where they mention a past
     target; do not search beyond them for records of this target.
   If your workflow tells you to search local prediction archives for the exact sequence, search only what is not on
   this list, and record that the list applied.
4. Do not score against ground truth: the operator scores the bundle afterwards. Finish with the workflow's five-model
   bundle and its records in {RUN}. End with the bundle path and a one-paragraph summary.
