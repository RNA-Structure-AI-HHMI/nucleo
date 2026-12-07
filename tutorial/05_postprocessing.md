# 05: Relax predictions with OpenMM

Relax one prediction (CPU, about 15-30 s):

```bash
python runner/postprocess.py prediction.cif --recipe openmm --model-family v1
```

Output, next to the input: `prediction.refined.cif` and `prediction.refinement_stats.json` (clash score before and
after, RMSD moved, wall time).

## What it does, and why it is the default

- OpenMM, amber14-all, unrestrained energy minimisation, 100 iterations, non-RNA chains removed first: the recipe
  the evaluation scored at every target size.
- It removes clashes and bad stereochemistry, which CASP's stereochecked lDDT rewards. TM-score and RMSD do not
  move: the gain is stereochemical.
- Relaxation is part of Nucleo. Report relaxed structures as Nucleo, not as "Nucleo + OpenMM".

## Three ways to run it

1. **One file or a directory** (writes `<dir>/refined/` and `refinement_manifest.tsv`):
   ```bash
   python runner/postprocess.py predictions/ --glob '*.cif' --recipe openmm --model-family v1
   ```
2. **Inside a prediction run:** add `--postprocess.recipe openmm --postprocess.model_family v1` to `predict_rna.py`.
   Refined files go to `{dump_dir}/{name}/seed_*/predictions/refined/`; top-N ranking still reads the originals'
   confidence.
3. **Inside a fleet run:** add `--postprocess openmm` to `fleet_predict.py` (chapter 06).

## Before you submit to CASP

1. **Restore pLDDT into the B-factor column.** The relaxed file has every B-factor 0, and CASP rejects uniform B. The
   same script also re-adds the 5'-phosphate that OpenMM strips. Both inputs must be PDB, so convert the relaxed CIF
   first (the raw `.pdb` sits next to each raw `.cif`):
   ```bash
   python -c "import gemmi; gemmi.read_structure('prediction.refined.cif').write_pdb('prediction.refined.pdb')"
   python scripts/restore_pdb_atoms_and_bfactors.py --refined prediction.refined.pdb --original prediction.pdb --out prediction.final.pdb
   ```
   The re-added phosphate keeps its raw position on a sugar that moved, so it can clash or bend residue 1's
   P-O5'-C5' angle; check it (`bundle_qc.py` column `p5_clearance`), or use `scripts/casp/casp_build.py` (below), which
   rebuilds it on the relaxed sugar. Outside CASP, add `--drop-5p` to keep the 5'-OH the relax leaves. Details:
   [docs/postprocessing.md](../docs/postprocessing.md), section 6.
2. **Keep residue 1's P / OP1 / OP2.** A file without them fails CASP's format check, even when the biology is a
   5'-OH. OP3 is optional.
3. **Check the format:** `python scripts/casp_format_check.py <file> --template <official_template.pdb>`.

`scripts/casp/casp_build.py` restores pLDDT and rebuilds the phosphate in one step
([docs/postprocessing.md](../docs/postprocessing.md), section 6).

## Settings that change by target

| Target | Setting |
|---|---|
| RNA of 50 nt or fewer | `--openmm-iter 20` (more iterations distort small RNAs) |
| Large, low-confidence RNA | `--openmm-iter 2000` |
| RNA-ligand complex | not this recipe: the ligand interface needs a restrained holo relax (backbone restrained, free bases, soft ligand; [docs/postprocessing.md](../docs/postprocessing.md), section 8) |
| Protonated C+•G-C triples | amber14 breaks them apart; hold them with a flat-bottom distance restraint |

## Troubleshooting

- **`nan_init` in the stats JSON notes:** the input has severe clashes and OpenMM could not start. The raw structure
  is kept.
- **No Phenix on PATH:** clash numbers fall back to an in-house van der Waals count; the stats JSON's `clash_metric`
  says which. Run `phenix.clashscore` yourself for numbers you will quote.
- **Slow on targets over 20k atoms:** 2-5 minutes per structure is expected.
