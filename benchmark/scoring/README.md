# `benchmark/scoring`: RNA structure scoring

TM-score, lDDT, GDT-TS and RMSD (plus the multimer channels) from `(model, reference)` to a
typed record. The module exists to avoid **seven scoring bugs**, listed below with the
measurement that shows each.

```bash
eval "$(mamba shell hook --shell bash)" && mamba activate nucleo
cd benchmark                                        # from the repo root

python -m scoring.score selftest                    # 36 checks, ~5 min
python -m scoring.score pair --model M.cif --reference GT.cif
python -m scoring.score pair --model M.cif --reference GT.cif --json
python -m scoring.score batch --list LIST.tsv --out DIR [--nshard N]   # TSV id/model/reference -> DIR/scores_<shard>.jsonl
```

`batch` skips an id whose latest row in DIR is a score of the same model and reference (paths and sha256 of both;
anything else is scored again), takes its shard from `$LSB_JOBINDEX` in an LSF array, records a failure as an error
row, never a zero, and exits 1 when any row it wrote is an error row (used by `blind_eval/summarize.py`).

Binaries: `NUCLEO_USALIGN` (USalign 20241108) and `NUCLEO_OST` (the `ost` binary of
an OpenStructure 2.11.1 env, `benchmark/env/nucleo_ost.yml`) name them; unset, `USalign` /
`ost` are taken from `PATH`, and a missing binary stops the run with an error naming the
variable; a USalign other than 20241108 or an `ost` whose `--version` is not 2.11.1 stops it too. `OST_ENV` in each
score's provenance records the `ost` binary used.

## Metric contract

Models are passed **first**, references **second**. Every value is
**reference-normalised**. Every metric carries its own `status`: a metric is either
a valid number or `None` plus a reason. `0.0` is never emitted for a failure.

Known exceptions: an empty value can still carry status `OK`. That covers
`dockq`/`irmsd`/`lrmsd`/`fnat` on some multimers (OST returns an empty list
and `tools.parse_ost` wraps it as OK). A tool error on the checked OST pass records
the failure on `lddt_ost` only and leaves the other OST columns empty with status OK.
Treat an empty value as absent whatever its status.

| column | what it is | question it answers |
|---|---|---|
| `tm` | TM-score over the **on-register** pairing (chains assigned by Hungarian NW, model residues renumbered onto reference numbering, unmatched dropped), `max(-TMscore 6, -TMscore 2)`, `-atom " C1'" -mol RNA` | How much of the *resolved* reference does this model reproduce, residue-for-residue? |
| `tm_tmscore6`, `tm_tmscore2` | the two USalign passes `tm` is the max of | Which mode won |
| `tm_seqid` | USalign's `Seq_ID`. **Must be 1.000** or `tm` is withheld | Self-check that the correspondence is the one we intended |
| `tm_mm_seqindep` | sequence-**independent** MM-align TM | Upper bound only. Never a headline: it pairs chemically different residues |
| `usalign_core_rmsd` | USalign's RMSD over its aligned core, `-TMscore 6` pass | Diagnostic only, not the headline RMSD |
| `lddt_ost` | OST stereochemistry-checked lDDT, RNA-only, 15 Å inclusion | The CASP16+ ranking metric |
| `lddt_ost_nostereo` | same, `--lddt-no-stereochecks`. On every row only with `stereo_channel="always"`. `score pair` has no stereo flag and runs `lazy`, so there it is usually `NOT_APPLICABLE` | Separates fold error from covalent-geometry error |
| `ilddt_ost` | inter-chain lDDT | Multimers only; `NOT_APPLICABLE` on a monomer |
| `rmsd_c1p_kabsch` / `rmsd_allatom_kabsch` | Kabsch RMSD over *our* correspondence, reflection excluded | Absolute deviation, in Å |
| `frac_within_2A` / `4A` | fraction of C1′ within a cutoff after superposition | What an RMSD mean hides |
| `dockq`, `irmsd`, `lrmsd`, `fnat` | CAPRI interface quality of the FIRST entry of OST's `dockq_interfaces` only (`tools._first`) | Multimers only. **The discriminating metrics for a dimer.** On a reference with more than two chains this is one interface of several, not an assembly score |
| `gdtts_ost`, `rmsd_ost` | OST rigid-superposition scores | Cross-check on our own RMSD |
| `model_clashes`, `model_bad_bonds` | counts of OST's clash and bad-bond lists for the model | Stereochemistry diagnostics |

**TM and RMSD can disagree violently and both be right.** A 740-nt target can score
TM 0.705 with `frac_within_2A` = 0.001. TM is length-normalised and tolerates large
absolute deviation on a big molecule; RMSD does not. Quote both or neither.

## The seven bugs this module exists to avoid

| # | bug | measurement |
|---|---|---|
| 1 | **USalign `-ter` defaults to 2 = "only align the first chain"**: every single-pass call scores one chain of a multimer | a homodimer at 0.951 single-pass vs 0.533 for the true dimer |
| 2 | **`-rna` is `--residue-number-alignment`, not "RNA mode"**: it forces pairing by residue number. This is the root cause of the whole `lddt 0.0 with status SUCCESS` class | a CASP-submission recipe carries it, where it is correct (below) |
| 3 | **Sequence-independent alignment pairs chemically different residues** | `Seq_ID` 0.537 on a *monomer*, 0.115 on 9G4Q |
| 4 | **No residue-number mode is safe on a RENUMBERED reference.** `-TMscore 7` runs its own global NW and collapses; `-TMscore 2`/`6` pair by a number that no longer means anything | 9NAM (129-nt model, 68 resolved reference residues renumbered 1..68): mode 7 gives 0.059, modes 2 and 6 give 0.130 at Seq_ID 0.221. The truth is 0.559 |
| 5 | **`--chem-map-seqid-thresh 0`** turns a loud `0.0` into confident garbage | lDDT 0.154 and RMSD 37.5 Å on a model whose TM is 0.945 |
| 6 | **`rc` is not a failure test**: USalign segfaults *after* printing, or returns 0 with no output | six identical runs of one input returned `139, 0, 0, 0, 0, 139` |
| 7 | **Unresolved-atom sentinels at the origin** are read as coordinates | most cryo-EM references here carry them; one turns an RMSD of 2.49 Å into 7.57 Å |

Two more that cost real numbers: `rmsd`/`oligo_gdtts` are **top-level** OST keys despite
the flag being `--rigid-scores`; and hand-written PDB is column-sensitive, so a
left-justified atom name makes `-atom " C1'"` match nothing and return 0. Everything is
written through gemmi as mmCIF.

## The stereo channel

`score_pair(..., stereo_channel="always")` computes `lddt_ost_nostereo` alongside
`lddt_ost`; `"lazy"` (the default, and what `score pair` runs) skips it and runs
about twice as fast. Lazy still runs the pass where `lddt_ost` is 0.0 at OST TM > 0.3,
to tell `STEREO_DESTROYED` from a broken correspondence, and otherwise records the
skipped pass as `NOT_APPLICABLE` (`stereo_channel=lazy`). **The no-checks channel is
what makes the raw-vs-relaxed decomposition possible**: OpenMM's gain is
stereochemical, so without it there is nothing to decompose. Do not compare the
no-checks channel across lazy and always scorings.

## Agreement with the CASP16 assessment

Checked against real CASP16 R1203 submissions and the published assessment table
(`raw_scores/RNA_monomer_results_table.csv` from the DasLab CASP16_NA assessment).

**Ground truth: the official CASP16 target coordinates** from
`casp16.targets_RNA.tgz` (94 targets, dated 2024-07-25).

| channel | reference used | mean delta vs published | Spearman | n |
|---|---|---|---|---|
| `lddt_ost` | R1203v1 | −0.0007 | 0.9994 | 183 |
| `tm` | R1203v2 | +0.0031 | 0.9963 | 167 |

The validation script and its CASP16 inputs are not part of this tree; the table
is the recorded result.

**One state per structure.** When a file carries several -- an NMR ensemble, or two
conformers concatenated, as two R1203 submissions were -- we take the FIRST and flag
`EXTRA_STATES_DROPPED_{MODEL,REFERENCE}:n`. Conformers shipped as separate FILES are
a caller-side choice the module does not make. The evaluation references are
single-state. The two rows name a reference only because this one CASP16 target was
deposited as two conformers and the published `R1203` row does not use a single one
for all its columns (lDDT tracks v1, TM tracks v2, verified on three models).

**Our lDDT is the CASP16 lDDT.** The TM offset is entirely the representative atom:
we use `-atom " C1'"`, USalign's RNA default is C3', and CASP took the default.
C1' reads +0.002 to +0.027 higher, most on short RNAs. **We keep C1' by choice**,
so a `tm` here is not directly comparable to a published CASP number
without that offset. Our sequence-dependent headline with the sequence-independent
value as an upper bound is CASP's own convention: their `tm_score` is
`USalign model ref -mol RNA -TMscore 6` and their `TM_align` is the plain call.

**`-rna` is correct in the CASP setting and wrong in ours.** All 2,751 official OST
runs used `residue_number_alignment: True`, because CASP's upload verifier enforces
the target's numbering on every submission, so 21 of 23 hybrid targets show zero
inconsistent residues. Our references are renumbered 1..N over resolved residues
only while our models span the full construct, so the same flag is catastrophic
here. The flag is not wrong; assuming its precondition is.

## Pipeline

```
load ─ first model, altlocs resolved, H dropped, RNA selected by "has a C1'"
     │   (+ an O2' in the reference; not by name: 24% of 9ZCC is B8H, and gemmi
     │   calls B8H/CBV/5MC non-nucleic). Chains under 3 residues are dropped and
     │   flagged SHORT_CHAINS_DROPPED_* (a SAM or GTP ligand has a C1')
strip ─ atoms at exactly (0,0,0), in the reference AND in the model
check ─ finite coords and unique keys (fatal); radius of gyration and distinct
     │   coords: fatal in a REFERENCE, a DEGENERATE_MODEL_GEOMETRY flag in a model,
     │   whose interface metrics are then withheld
     │   (NaN is silently absorbed by BOTH USalign and OST: neither errors)
align ─ global NW per chain pair, then Hungarian assignment on 2*n_ident/(len_m+len_r);
     │   a tie within 0.02 is broken by whole-assembly C1' RMSD, every assignment tried up to
     │   8 chains, a seeded Kabsch + Hungarian search above (CHAIN_MAP_RESOLVED_BY_GEOMETRY)
     │   over the pairs some assignment within 0.02 of the best total uses (not a per-row
     │   tolerance, which bars an unequally resolved copy everywhere);
     │   the file's chain labels never decide it (a greedy assignment or difflib mis-pairs
     │   similar chains)
  TM ─ on-register mmCIF, canonical base names, -TMscore 6 and 2, assert Seq_ID == 1
lDDT ─ ORIGINAL numbering and names, no -rna, no thresh 0; OST's NUC44 mapper does it
RMSD ─ Kabsch over our own correspondence, reflection excluded
```

## Validation

`python -m scoring.score selftest`: 36 checks, all passing.

A **skipped tier is a failure**, not a pass. The data tier is the only coverage
of OpenStructure; if its reference data is missing it exits non-zero rather than
reporting a clean run. `SELFTEST_ALLOW_SKIP=1` downgrades that deliberately.

`python -m scoring.score selftest --hermetic-only` runs the 26 hermetic checks
alone, with no OpenStructure. The data tier reads two shipped references,
`data/gt/internal/mol9.pdb` (a monomer) and `data/gt/internal/mol11bamhidimer.pdb` (a
homodimer). Run the full selftest on a compute node, not a login node.

**Hermetic (26)** synthetic structures, no external data: identity, rigid-transform
invariance, a chirality guard, offset numbering (the exact shape of bug 5), a homodimer
with swapped chain assignment, and the failure policy (collapsed geometry, NaN, missing
file, wrong sequence).

**Data-backed (10)** real references: lDDT identity, and `NOT_APPLICABLE` rather
than `0.0` for interface metrics on a monomer. lDDT checks cannot be hermetic: OST runs
stereochemistry checks against the CCD, so synthetic residues make it abort. You cannot
validate a chemistry-aware tool with fake chemistry.

## What "RNA-only" means for a protein-RNA complex

**Every metric in this module describes the RNA alone.** `prep._is_rna_residue`
keeps a residue only if it carries a C1', which drops protein and ligands, and a
reference residue additionally needs an O2', which drops DNA. Both structures are
rewritten RNA-only and *those* files are what USalign and OpenStructure receive.
So `tm`, `lddt_ost`, `gdtts_ost` and the RMSDs are RNA scores, on a model that was
conditioned on the whole assembly.

This is intended, but it changes how a score should be read on a protein-RNA target,
where the RNA is a minority of the input: a low `tm` there says the RNA is misplaced, and
it says nothing about the protein or about the interface. Nucleotide count also hides the
size of such a target: `n_ref_res` counts only the reference's RNA residues.

The interface metrics do not close that gap. `ilddt_ost`, `dockq`, `irmsd`,
`lrmsd` and `fnat` run on the same stripped structures, so they describe RNA-RNA
interfaces only (the contacts of a homodimer, say) and report
`NOT_APPLICABLE` on a monomer. **There is no protein-RNA interface metric in this
benchmark.** Adding one means keeping the protein and using OST `--ics`/`--ips`
with a chem mapping that admits both polymer types; the resulting numbers would
not be comparable to anything in the tables here.

## Deliberately out of scope

RNA-only on both sides: no protein/ligand scope, no ligand RMSD. No Phenix, no binding-site clash counting. No
selection or ranking logic. No CASP-submission
path: for models already renumbered against an official template, `-rna` is OST's own
recommendation and that path stays in `scripts/ost_score_submissions.py`.
