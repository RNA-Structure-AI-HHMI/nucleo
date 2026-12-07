# Postprocessing

Raw Nucleo structures carry clashes and strained covalent geometry. The standard postprocess is an OpenMM energy
minimisation, then pLDDT restored into the B-factor column, then validity checks on the exact files you use. Report
relaxed structures as Nucleo, not as "Nucleo + OpenMM".

## 1. Set up

Run from the repo root, on a CPU node (relaxation is CPU only; on a cluster, inside a job):

```bash
mamba activate nucleo                     # or nucleo_bw; both ship OpenMM 8.5.1
source $NUCLEO_PHENIX_ENV                 # optional: phenix.clashscore on PATH for the relax stats
export OPENMM_CPU_THREADS=${LSB_DJOB_NUMPROC:-1}   # OpenMM's CPU platform otherwise uses every core of the node
```

| Tool | Where | Needed for |
|---|---|---|
| OpenMM | `nucleo` / `nucleo_bw` | the relax (`runner/postprocess.py`, `runner/_postprocess_openmm_worker.py`) |
| Phenix | `source $NUCLEO_PHENIX_ENV` | clashscore in the relax stats, `bundle_qc.py` |
| OpenStructure | `$NUCLEO_OST` ([install.md](install.md), section 6) | bad bonds, bad angles, OST clashes |
| OpenMM + GAFF env | `$NUCLEO_OPENMM_ENV` ([install.md](install.md), section 6) | `scripts/relax_qc/holo_relax.py` only (section 8) |

## 2. The default recipe

`runner/postprocess.py --recipe openmm`:

1. Removes every chain that has no residue named A / U / G / C / I, rA / rU / rG / rC or DA / DT / DG / DC / DU /
   DI. Protein, ligand and ion chains go; DNA chains stay; a chain made only of modified nucleotides goes. A kept
   chain keeps every residue, so a ligand, ion or modified residue inside an RNA chain stays and makes OpenMM fail
   (`openmm_failed`, "No template found for residue").
2. Removes P / OP1 / OP2 / OP3 from the first residue of each chain (amber14 has no 5'-monophosphate template).
3. Adds hydrogens; amber14-all with implicit solvent `implicit/gbn2.xml`, 1.0 nm non-periodic cutoff.
4. Minimises with no restraints (`--openmm-k 0`), tolerance 10 kJ/mol/nm, at most 100 iterations
   (`--model-family v1`). No chirality guard (section 5).
5. Strips hydrogens and writes `<stem>.refined.cif` (B-factors 0) and `<stem>.refinement_stats.json`.

What it buys: repaired geometry, not a better fold. Stereochecked lDDT rises; TM-score and RMSD do not move.

## 3. Run it

1. **One file:**
   ```bash
   python runner/postprocess.py prediction.cif --recipe openmm --model-family v1
   ```
   Writes `prediction.refined.cif` and `prediction.refinement_stats.json` next to the input (`--out-dir` to change).
2. **A directory:**
   ```bash
   python runner/postprocess.py predictions/ --glob '*.cif' --recipe openmm --model-family v1
   ```
   Writes `predictions/refined/` with one stats JSON per file and `refinement_manifest.tsv`. `--out-dir` is ignored
   for a directory input.
3. **Inside `predict_rna.py`:** `--postprocess.recipe openmm --postprocess.model_family v1`
   (`--postprocess.openmm_iter N` overrides the iterations). Output: `seed_<S>/predictions/refined/`.
4. **Inside `fleet_predict.py`:** `--postprocess openmm` (`--openmm_iter N`). Every member's predictions are relaxed
   before pooling. The `top_N` / `fleet_top_N` directories still link the raw files; take each pick's relaxed copy
   from its member's `seed_<S>/predictions/refined/` ([inference.md](inference.md), section 8).

| Option (`runner/postprocess.py`) | Default | Meaning |
|---|---|---|
| `--recipe` | `openmm` | `none` copies the input |
| `--model-family` | `auto` (= `v1`) | default iterations: 100 |
| `--openmm-iter` | 100 | maximum minimiser iterations (section 4) |
| `--openmm-k` | 0 | harmonic restraint (kJ/mol/nm^2) on every heavy atom not in a severe clash |
| `--no-phenix` | off | clash stats from the in-house van der Waals count |
| `--glob` | `*.cif` | file pattern for directory inputs |

Stats JSON: `status` (`ok`, `openmm_failed`, `skipped` for `--recipe none`, `error:<reason>`), `clash_metric`
(`phenix` only when `phenix.clashscore` is on `PATH`, else `vdw_severe_per_1000`), `clash_before`,
`clash_after_openmm`, `rmsd_vs_original_A` (heavy-atom Kabsch RMSD raw to relaxed), wall times, `notes`. On
`openmm_failed` the refined file is the raw RNA and the note gives OpenMM's error. `ok` does not prove the
minimisation did anything (section 10).

The evals `structure_internal` and `structure_external` relax every structure with this recipe (`openmm`, `v1`, 100
iterations, no guard, in-house clash stats) and score the relaxed file; an OpenMM failure is scored as the raw
structure and counted in `n_relax_fallback`. `calibration` reads their relaxed scores. Relaxed numbers at another
iteration count are not comparable with eval numbers.

## 4. Iterations by size and confidence

| Target | `--openmm-iter` |
|---|---|
| RNA of 50 nt or fewer | 20; escalate to 50, then 100, then 500 when the clashscore stays >= 30 or rises above raw |
| Larger RNAs | 100 (the default, and what the evals use at every size) |
| A large, low-confidence (mean pLDDT under about 65) or broken model still worse than raw at 100 | escalate that model to 500, 1000 or 2000 |

- The paper's numbers used the default at every size: 100 iterations. The other rows are for files you ship.
- The stereochecked-lDDT gain at 100 grows with size. More iterations move small RNAs further.
- The outcome is not monotonic in the count: a model that fails the checks at one count can pass at another. Mixed
  counts across a set of models are fine.
- Longer minimisation gets cleaner checks partly by refolding: the structure drifts further from raw. The drift
  check is two-sided: about 0.6 A heavy-atom RMSD is the ceiling, and a drift under about 0.1 A with the clashscore
  still high means the relax did not run (section 10).

## 5. Ribose chirality guard

An unrestrained minimisation can invert ribose stereocentres (C1', C2', C3', C4'). Raw predictions almost never
carry an inversion; a relaxed structure can. Neither OST nor `phenix.clashscore` reports it.

**The default relax has no ribose guard, and the published numbers used the default.**
`runner/postprocess.py` (and with it `predict_rna.py`, `fleet_predict.py` and the evals) cannot turn the guards on, and
`scripts/run_openmm_variant.py` has only the C3' `--chirality-guard`, off by default. The agentic path catches
inversions afterwards: `scripts/relax_qc/bundle_qc.py` reports them in `chir_inverted`, and
`scripts/relax_qc/arbitrate_relax.py` ships another variant or raw instead (sections 7 and 9). The evals do not check.

To relax with the four-centre guard, call the worker directly:

```bash
python runner/_postprocess_openmm_worker.py --input prediction.pdb --output prediction.relaxed.pdb \
  --iter 100 --ribose-chirality-guard
```

- Input: PDB or mmCIF; output: PDB, no hydrogens, B-factors 0, 5'-phosphate removed. Exit code 2 and a `FAILED:`
  line on error.
- The worker removes no chains: amber14-all + `implicit/gbn2.xml` has no templates for ligands, ions or modified
  residues, so remove them first or building the system fails.
- `--chirality-guard` covers C3' only and is exclusive with `--ribose-chirality-guard`. Use the four-centre guard.
- The guard is stiff: a guarded relax can fail with NaN. Check guarded failures as any other (section 10).
- The guard does not prevent stretched base-ring bonds (section 10), and guarded and unguarded results are not
  comparable.

| Worker option | Default | Meaning |
|---|---|---|
| `--iter` | 100 | maximum iterations |
| `--k` | 0 | harmonic restraint on heavy atoms not in a severe clash (kJ/mol/nm^2) |
| `--restrain-pair CH:RES:ATOM-CH:RES:ATOM[:lo:hi]` | none | flat-bottom distance restraint, free inside `[lo, hi]` A (default 2.7-3.2 A); repeatable |
| `--k-pair` | 100000 | stiffness of `--restrain-pair` (kJ/mol/nm^2) |
| `--restrain-atoms CH:RES` or `CH:RES:ATOM` | none | pin heavy atoms to their input positions; repeatable |
| `--restrain-atoms-flat-radius` | 0 | if > 0, `--restrain-atoms` is free within this radius (A) and harmonic beyond |
| `--k-atoms` | 83680 | stiffness of `--restrain-atoms` (83,680 kJ/mol/nm^2 = 200 kcal/mol/A^2) |

## 6. Restore pLDDT (and, for CASP, the 5'-phosphate)

The relaxed file has B-factors 0, no 5'-phosphate and, from `postprocess.py`, no non-RNA chains. Restore from the raw
prediction before you rank, train on or submit the file:

```bash
python -c "import gemmi; gemmi.read_structure('prediction.refined.cif').write_pdb('prediction.refined.pdb')"
python scripts/restore_pdb_atoms_and_bfactors.py \
  --refined prediction.refined.pdb --original prediction.pdb --out prediction.final.pdb --drop-5p
```

- `--drop-5p` keeps the 5'-OH the relax leaves on each chain's residue 1. Outside CASP nothing needs the phosphate:
  removing it barely changes lDDT and leaves TM-score unchanged. Without the flag the raw phosphate is re-added
  (below).
- `--original` is the raw `.pdb` the runner writes next to each `.cif`. That file is best effort: it is skipped in
  atlas mode and missing when a PDB limit is hit (long chain IDs or residue names). Convert the `.cif` with gemmi
  when it is absent. Both inputs must be PDB format.
- The output follows the raw file's records and order. Relaxed coordinates where the relaxed file has the atom; every
  other atom, `ATOM` or `HETATM`, re-injected at its raw coordinates; B-factors (per-atom pLDDT) from the raw file by
  (chain, residue number, insertion code, atom name). So protein and ligand chains removed by the relax come back
  unrelaxed, with their raw B-factors; for a ligand complex use the holo relax instead (section 8).
- Check the stderr line `restored from original N`: N should be any chain you expect back unrelaxed, plus the
  5'-phosphate atoms (3-4 per nucleic-acid chain) without `--drop-5p`. More means atoms the relax dropped were put back at raw positions.
- Without `--drop-5p`, the re-added phosphate keeps its raw position on a sugar that moved. Check its clearance: the closest heavy atom to
  P / OP1 / OP2 / OP3 outside residue 1's phosphate, O5' and C5' should be at least about 3.8 A; under about 3 A is a
  clash (`bundle_qc.py` column `p5_clearance`). When it fails, or OST flags residue 1's P-O5'-C5' angle, rebuild it
  with `rebuild_phosphate()` in `scripts/rebuild_5p_phosphate.py` (a Python function; running the script only
  self-tests it). It places P / OP1 / OP2 on the relaxed sugar (no OP3); pass `other_elements` for an element-aware
  clash sweep.
- `scripts/restore_bfactors_only.py` (same arguments) restores B-factors without re-adding atoms.

**CASP submissions:** keep residue 1's P / OP1 / OP2, even for a 5'-OH biology; a file without them fails the format
check. OP3 is optional. `scripts/casp/casp_build.py --raw <raw files>` restores pLDDT and rebuilds the phosphate
itself. Validate every file:
`python scripts/casp_format_check.py <file> --template <official_template.pdb> [--accepted <known_good.pdb>]`.

## 7. Clash and geometry checks

Run the checks on the exact files you use. Each sees defects the others miss. One command runs them all, one TSV row
per model, exit status 1 when any model fails:

```bash
python scripts/relax_qc/bundle_qc.py relaxed/ --glob 'rank_*.pdb' --out qc.tsv [--ligand RES]
```

| Column | Check | Fails at (option) |
|---|---|---|
| `ost_bad_bonds` / `ost_bad_angles` / `ost_clashes` | OST stereochemistry, heavy atoms: what CASP's stereochecked lDDT removes; the only check that sees an inflated base ring | any |
| `clashscore` | Phenix, all atoms with H added | >= 30 (`--clashscore-max`); aim under about 1.5 |
| `chir_inverted` | inverted C1' / C2' / C3' / C4' (OST and Phenix are blind to it) | any |
| `p5_clearance` | 5'-phosphate clearance (section 6), where a phosphate is present; a missing one is listed, not failed | < 3.0 A (`--p5-min`) |
| `lig_clashes` | ligand-polymer heavy-atom overlaps > 0.4 A | > 0 (`--ligand-max`) |
| `planarity_max` | full-base out-of-plane deviation (crystal max about 0.05 A, raw about 0.01, relaxed up to about 0.10) | warning only, > 0.10 A (`--planarity-max`) |

Each `*_detail` column names the residue and atom. Ligand binding-site clashes alone, with the full pair list:
`python scripts/relax_qc/ligand_site_clash.py model.pdb [--ligand RES]`. A clean relaxed RNA reads OST 0 / 0 / 0,
clashscore near 0, no inverted centre.

**Ligand complexes: count binding-site clashes separately.** The global clashscore is per 1,000 atoms, so a few
severe pocket clashes vanish in a large scaffold, and OST skips a ligand missing from its compound library and
reports no clash for it. Calibrate `ligand_site_clash.py` on a deposited holo
structure of the same or a similar ligand and set `--ligand-max` to its count: it should read about 0. A polar N/O
pair (a possible hydrogen bond) counts only below `--polar-min-dist` (2.2 A), and a residue covalently linked to the
ligand is not counted.

## 8. Complexes

The paper's benchmark used the standard recipe on every target: protein chains were removed and the RNA was relaxed
alone. The tools of this section relax a complex together and are not part of the published protocol.

**RNA + protein.** The standard recipe removes protein chains, and the restore puts them back at raw coordinates
with their clashes, so `bundle_qc.py` and `arbitrate_relax.py` can reject every model of a protein-RNA complex relaxed
that way. To ship a relaxed complex, call the worker on the complete PDB without ligands or ions (amber14-all covers
protein), then restore as in section 6:

```bash
python runner/_postprocess_openmm_worker.py --input complex.pdb --output complex.relaxed.pdb \
  --iter 100 --ribose-chirality-guard
python scripts/restore_pdb_atoms_and_bfactors.py \
  --refined complex.relaxed.pdb --original complex.pdb --out complex.final.pdb
```

The restore count should then be the 5'-phosphate atoms only; check that the protein B-factors are pLDDT, not 0.

**RNA + ligand (holo relax).** Relaxing the RNA alone leaves the ligand-RNA interface clashing: a clean RNA-only
clashscore says nothing about the pocket. Relax polymer and ligand together:

```bash
mamba activate $NUCLEO_OPENMM_ENV          # activate; calling its python by path leaves sqm off PATH
python scripts/relax_qc/holo_relax.py --input model.pdb --output model_holo.pdb [--ligand RES]
```

- amber14-all + GBn2 for the polymer, GAFF (AM1-BCC charges from AmberTools `sqm`) for the ligand. Restraints, in
  kcal/mol/A^2: polymer backbone (nucleotide phosphate and sugar atoms, protein N / CA / C / O) `--k-backbone` 10,
  ligand heavy atoms `--k-ligand` 3; bases and side chains free. `--max-iter` 3000.
- Ligand topology from its CCD entry (`--ccd`, default `$NUCLEO_DATA_ROOT/ccd_cache/components.cif`) matched by
  atom name. For a ligand without a CCD entry: `--smiles RES=SMILES`, and `--ligand-ref RES=ref.pdb` (clean geometry,
  same atom names) when the predicted pose is too distorted for RDKit.
- Without `--ligand`, every non-polymer residue with more than one heavy atom is a ligand. Waters are left unchanged.
  Ions are restrained with the backbone, but amber14-all has no ion templates and ions were not tested: remove them
  if the build fails.
- The output keeps the input's records, chain ids, numbering and B-factors, with hydrogens removed and residue 1's
  P / OP1 / OP2 rebuilt on the relaxed sugar (OP3 dropped), so no restore step follows. Keep each relaxed RNA with its
  own relaxed ligand.
- Then run `bundle_qc.py --ligand RES` and re-measure every pocket contact and ligand orientation you rely on:
  restraints pulling one rigid group in different directions can rotate it out of the intended pose.

The env needs OpenMM, openmmforcefields, openff-toolkit, RDKit, AmberTools and gemmi (`nucleo` and `nucleo_bw`
lack the GAFF parts): `mamba env create -f scripts/relax_qc/nucleo_openmm.yml`, then
`NUCLEO_OPENMM_ENV=nucleo_openmm` ([install.md](install.md), section 6). The file pins the versions of the published
runs; `holo_relax.py` names GAFF 2.2.20, which openmmforcefields 0.14 and older lack. Activate it once in the parent shell before starting parallel jobs; parallel
`mamba run -n <env>` calls collide on the environment lock.

**Feature-preserving relax.** An unrestrained relax can break non-canonical tertiary contacts (base triples,
quartets, A-minor). To keep one:

- Pin the feature's heavy atoms: `--restrain-atoms CH:RES ...` (default 200 kcal/mol/A^2, stiff but yielding); the
  rest stays free. Check first that the feature has no internal clash: a pin locks it in. A hard pin next to free
  residues strains the boundary (bad bonds there); `--restrain-atoms-flat-radius` lets the pinned atoms move freely
  within that radius. The worker has no backbone-only restraint; `--k` holds every heavy atom outside severe clashes.
- For a protonated C+.G-C Hoogsteen triple (amber14 has no protonated cytosine, so the relax opens it), restrain
  the two Hoogsteen H-bonds of the C+.G pair, e.g. cytosine A:12 and guanine A:37:
  `--restrain-pair A:12:N3-A:37:N7 --restrain-pair A:12:N4-A:37:O6` (flat bottom, default window 2.7-3.2 A).
  Restrain only the protonated pair, not every triple: restraining all triples worsens clashscore and coplanarity.
  A third pair on the far side needs its own window (`CH:RES:ATOM-CH:RES:ATOM:lo:hi`). Re-run your feature detector
  on the relaxed file.
- Restrain with a flat-bottom window, not the input distance: predictions can be over-tight and a hold locks that in.

## 9. Raw or relaxed, per model

Choose per model, never for a whole set: one degenerate input can blow up while the rest improve. Relax each model at
one or more iteration counts, restore each variant (section 6), and arbitrate:

```bash
python scripts/relax_qc/arbitrate_relax.py --raw raw/ --relaxed iter100/ iter2000/ --out arbitrated/ \
  [--glob 'rank_*.pdb'] [--ligand RES]
```

- Candidates: each raw file and the same-named file in every `--relaxed` directory. Each is gated by the `bundle_qc.py`
  hard checks, and each relaxed variant by its C1' drift from raw (no superposition): under `--min-drift` (0.01 A) is a
  no-op relax, over `--max-drift` (1.0 A) a moved fold. For the 0.6 A ceiling of section 4, pass `--max-drift 0.6`.
- The eligible candidate with the lowest clashscore ships to `arbitrated/shipped/`; `arbitration.tsv` lists every
  candidate with its reason. A tie goes to the earlier candidate: raw first, then the `--relaxed` directories in the
  order given. So a raw model that already reads clashscore 0 ships raw, and a bundle can come out part raw, part
  relaxed. For an all-relaxed bundle, ship the relaxed files that pass `bundle_qc.py` and use the arbitration only for
  the models whose relaxed copy fails. A model with no eligible candidate is listed as NONE and the script exits 1:
  replace it with another sample and re-run every gate, never ship raw by default.

## 10. Known issues

| Issue | Sign | What to do |
|---|---|---|
| OpenMM cannot start on a severely clashed input | `openmm_failed`, note `nan_init` (energy non-finite before minimisation); refined file = raw RNA | use another sample |
| NaN during minimisation | `openmm_failed`, `Particle coordinate is NaN` | relax restrained, `--openmm-k 100 --openmm-iter 200` (worker `--k 100 --iter 200`): only the severe-clash atoms stay free (a much stiffer restraint holds the clash). Else another sample |
| Relax did nothing | `ok` and a full-size file, but coordinates equal the input, or only partly minimised (drift 0.1 A, clashscore still 40-60); it can differ between repeats of one input | gate on drift and outcome: `arbitrate_relax.py --min-drift 0.1 --clashscore-max 10`; relax again |
| Base ring inflated (bonds 1.6-2.1 A) on a low-confidence residue | OST bad bonds in one base, often two adjacent residues; Phenix clean | replace the model (OST bad bonds = 0 is a hard gate); it is identical at 100 and 2000 iterations and under restraints |
| Base planarity degraded about 10x | `planarity_max` about 0.10 A relaxed vs 0.01 raw; OST, Phenix and lDDT miss it | not a reason to ship raw; report it when a pairing or stacking claim rests on it |
| Interior bonds stretched while a clashy input declashes | OST bad bonds away from residue 1 | iteration sweep; arbitration (section 9) |
| Ligand, ion or modified residue inside an RNA chain | `openmm_failed`, "No template found for residue" | remove it before the relax, then restore; for a ligand complex, holo relax (section 8) |
| Re-added 5'-phosphate on a moved sugar | `p5_clearance` < 3 A or one OST bad angle at residue 1 | `rebuild_phosphate()` (section 6) |
| Non-canonical tertiary contacts opened | your feature detector fails after relax | section 8, feature-preserving relax |

## Rules and pitfalls

- Restore pLDDT per atom after every relax; ranking, training masks and CASP read it.
- Relax new work with the four-centre guard, or check `chir_inverted` on every relaxed file; a C3'-only check misses
  most inversions.
- Heavy-atom restraints (`--openmm-k`, `--k`) are for holding a fold or a feature and for rescuing a NaN blow-up
  (k 100). They do not fix inflated rings or bad bonds: they fight the force field and add bad bonds.
- Measure every filter and every reported number on the relaxed coordinates that ship; a relax can break a model
  that passed on its raw coordinates. When a local motif matters, relax all candidates first and select on the
  relaxed files; a motif survives the relax mostly when the fold around it is right.
- Never relax a ligand complex unrestrained (the ligand drifts out of the pocket) or with every polymer atom held hard
  (a buried ligand cannot escape its clashes); `holo_relax.py`'s defaults sit between.
- A CASP `HETATM` ligand needs prime-free atom names and the CASP ligand identifier as residue name; `ATOM` records
  keep their primes.
