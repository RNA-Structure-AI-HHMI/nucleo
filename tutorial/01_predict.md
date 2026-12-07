# 01: Predict with `predict_rna.py`

Predict the RNA monomer with its MSA, with Nucleo post-CASP (a few minutes on one GPU), on a GPU host:

```bash
source tutorial/launchers/nucleo_env.sh          # nucleo, or nucleo_bw on B300 / RTX PRO 6000
python runner/predict_rna.py --use_wandb False \
  --input_json_path tutorial/examples/01_monomer_9OBM/input_msa_on_tpl_off.json \
  --dump_dir tutorial/outputs/01_monomer_9OBM/msa_on_tpl_off \
  --load_checkpoint_dir release_data/checkpoints --model_name nucleo_post_casp \
  --seeds 101 --sample_diffusion.N_sample 5 \
  --ranking.top_n 5 --ranking.rank_by plddt
```

`nucleo_env.sh` activates the env that matches the GPU ([docs/install.md](../docs/install.md), section 1). This
command needs no variable from `.env`: the input JSON names its own MSA.
`bash tutorial/scripts/run_tutorial.sh <archetype> <variant>` runs the same command with the memory settings of
[docs/troubleshooting.md](../docs/troubleshooting.md), section 2. On a cluster, run either inside a GPU job
([docs/lsf.md](../docs/lsf.md)). The output layout is in chapter 03.

## The checkpoint

`--load_checkpoint_dir release_data/checkpoints --model_name nucleo_post_casp` loads `nucleo_post_casp.pt`. The file
carries its own config (embedded `nucleo_config`; a copy sits beside it as `nucleo_post_casp.nucleo_config.yaml`),
which sets its architecture and features; the command line gives only this run's choices. The log shows
`Checkpoint config: embedded: ...` and `Checkpoint load: missing=0, unexpected=0`. Other checkpoints and how each
loads: [docs/checkpoints.md](../docs/checkpoints.md).

One seed of 5 samples checks the setup. The protocol the model card reports is 15 seeds (101-115) x 5 samples, the
five structures with the highest pLDDT, each relaxed with OpenMM (chapter 05), through
`fleet_specs/nucleo_post_casp.yaml` (chapter 06 shows `fleet_predict.py`).

## The four inputs per example

| File | MSA | Templates | Use it to |
|---|---|---|---|
| `input_msa_off_tpl_off.json` | no | no | see the model without an MSA |
| `input_msa_on_tpl_off.json` | yes | no | the usual starting point |
| `input_msa_off_tpl_on.json` | no | yes | test templates alone |
| `input_msa_on_tpl_on.json` | yes | yes | the full input |

The `tpl_on` inputs feed MMseqs2 templates through the evaluation's identity gate. No template passes for examples
1-4, so they run unconditioned; example 5 (9M6C) gets four (README, "The examples").

## Each example

Swap the directory names in the command above. Notes per archetype:

1. **RNA monomer, 9OBM** (`01_monomer_9OBM`): pre-miR-20a, 73 nt, one chain.
2. **RNA-protein, 9RVP** (`02_protein_complex_9RVP`): TMEV protein 2A (137 aa) on a 34-nt RNA pseudoknot.
   - The example has no protein MSA, so the protein folds from its sequence; add `--allow_missing_protein_msa True`
     (`run_tutorial.sh` passes it), without which `predict_rna.py` stops a target whose protein chain has no MSA.
     For a real complex attach one: a plain a3m as `proteinChain.unpairedMsaPath`. A protein MSA can change a complex
     a lot.
   - Templates attach to the RNA chain (B) only.
3. **RNA-ligand, 9HRO** (`03_ligand_9HRO`): tobramycin riboswitch, 35 nt + one tobramycin.
   - The ligand is `{"ligand": {"ligand": "CCD_TOY", "count": 1}}`; `CCD_` looks the code up in the chemical component
     dictionary ([docs/install.md](../docs/install.md), section 4).
   - For a ligand pose, check binding-site clashes too, and relax RNA and ligand together with the restrained holo
     relax ([docs/postprocessing.md](../docs/postprocessing.md), section 8).
4. **RNA homodimer, 9G4Q** (`04_dimer_9G4Q`): 52 nt x 2, written as one entry with `"count": 2`.
   - Nucleo post-CASP predicts the two copies as two entities (`data.split_identical_entities` true in its config);
     the CASP fleet predicts them as one entity of two copies ([docs/inference.md](../docs/inference.md), section 2).
   - Templates attach to both copies (A and B); each copy's templates fill only its own tokens.
   - 9G4Q is two crystal copies of one RNA, used here only to show `"count": 2`; the evaluation predicts it as a
     monomer.
5. **Template conditioning, 9M6C** (`05_templates_9M6C`): xanthine aptamer, 32 nt + GTP + xanthine, one chain.
   - Its MMseqs2 templates pass the identity gate: compare `msa_off_tpl_off` with `msa_off_tpl_on`.
   - Its MSA holds the query alone (the evaluation has no MSA for this chain), so `msa_on` featurizes as `msa_off`.

## Flags

| Flag | Default | What it controls |
|---|---|---|
| `--input_json_path` | required | the input JSON |
| `--dump_dir` | `./output` | where the outputs go |
| `--load_checkpoint_dir` | always pass it | directory holding `<model_name>.pt` |
| `--model_name` | always pass it | the `.pt` file stem; the file's config supplies its architecture |
| `--use_wandb` | True | logs to Weights & Biases; pass `False` unless you have a login |
| `--seeds` | `101` | comma-separated, e.g. `"101,102,103"` |
| `--sample_diffusion.N_sample` | 5 | samples per seed |
| `--sample_diffusion.N_step` | 200 | denoising steps per sample |
| `--use_msa` | True | read `rnaSequence.unpairedMsaPath` |
| `--data.template.enable_3D` | True | use templates when the JSON has `template_csv_files` |
| `--allow_missing_protein_msa` | False | True folds a protein without an MSA instead of stopping |
| `--ranking.top_n` / `--ranking.rank_by` | 0 / `plddt` | keep the N best (chapter 03) |
| `--postprocess.recipe` | `none` | `openmm` relaxes the outputs (chapter 05) |
| `--inference_dropout` | False | never set True: it applies training-rate dropout at inference, which no evaluation used, and the runner refuses it |

The full flag reference: [docs/inference.md](../docs/inference.md), section 5a.

## Scale up

- More samples: `--sample_diffusion.N_sample 25`.
- More seeds: `--seeds 101,102,103,104,105`. The evaluated protocol is 15 seeds x 5 samples.
- More checkpoints: the Nucleo CASP fleet (chapter 06) runs five.
- Run all four variants of one example:
  `for V in msa_off_tpl_off msa_on_tpl_off msa_off_tpl_on msa_on_tpl_on; do bash tutorial/scripts/run_tutorial.sh 01_monomer_9OBM $V; done`
