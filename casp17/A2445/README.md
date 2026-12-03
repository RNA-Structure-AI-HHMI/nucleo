# CASP17 A2445: group IIC intron scaffold with SAMURI (RNA ensemble target)

**Target.** One RNA chain, 456 nt, an engineered chimera solved by single-particle cryo-EM as a conformational
ensemble. The host is the *Oceanobacillus iheyensis* group IIC intron scaffold used for scaffold-enabled cryo-EM;
the guest is the SAMURI alkyltransferase ribozyme, inserted at the scaffold's Domain III. Construct map (by
alignment): 1-275 = 9C6I 1-275 (identical); 276-319 = connector with no template; 320-376 = SAMURI (56/56 identical
to 9FN2); 377-380 = GGGG linker; 381-456 = scaffold 3' arm (69/70 identical to 9C6I). The target page names no
ligand; the SAMURI crystal carries SAH and Mg2+, which we did not model. The experimental structure is not public.

**Task.** An ensemble target: 10-100 models plus a `confidence.txt` giving, per model, a score in [0, 1] for how
likely that conformation is to be found in the cryo-EM data. Uploaded as one tarball per group to a separate
ensemble gateway. Server deadline 2026-07-30, human deadline 2026-08-22.

**What CASP holds.** All three groups uploaded on 2026-07-29 and were reported accepted. A2445 is not in CASP's
prediction download, so, unlike our other targets, the held models could not be checked against it. Each
`submission/` here holds our uploaded bundle with the AUTHOR line removed; coordinates are unchanged
(concatenated-ATOM md5s match the records).

| arm | group | models | approach |
|---|---|---|---|
| `server/` | DASLAB_AI_HHMI_SRV, TS859 | 49 | target-specific ensemble engine: cluster the guest pose, cover every cluster, confidence from cluster population blended with pLDDT |
| `base/` | DASLAB_HHMI_BASE, TS488 | 48 | the frozen BASE pooling policy (equal share per checkpoint, each by its own ranker), confidence = pLDDT/100 |
| `expert/` | DASLAB_AI_HHMI, TS820 | 49 | the server arm's coordinates, unchanged (no expert round was run) |

All models are Nucleo predictions; no external tool's model is in any bundle.

## Approach

**One pool for all three arms** (BASE took it, with the 2-slot template and no MSA, through the joint run). The
scaffold is rigid and known, and the literature on this scaffold method puts the heterogeneity in the guest, which
wobbles about the Domain III junction. So the workflow templated what is known and left the hinge free: a 2-slot C1'
template (9C6I on the scaffold, 9FN2 on SAMURI), the 44-nt connector blank. Two calibrated checkpoints
(`A2_complex_tpl`, `A4_rnaonly_tpl`, MSA off) x 3 seeds x 20 samples gave 120 predictions. Every one kept the template
scaffold (1.6-2.1 A C1' RMSD to 9C6I, which measures template obedience, not accuracy), while the guest pose spread up
to ~34 A in the scaffold frame and fell into clear clusters: two dominant clusters differ by ~10 A in SAMURI orientation
with the same scaffold and the same SAMURI fold. An rMSA (depth 4,241) and five MSA-on cells were prepared, but the
MSA-on cells were queued and killed before they ran, so no submitted model has seen an MSA.

**Server arm.** Superpose each model on the scaffold, describe it by its guest C1' coordinates in that frame,
cluster greedily at 7 A (6 clusters: 85, 26, 5, 2, 1, 1), give each cluster at least one model and the rest by
population, and set confidence from population share blended with pLDDT, capped at 0.90 because the docking of
SAMURI is the uncertain part. Relaxed with OpenMM; models that stayed stereochemically bad were re-relaxed or
swapped for the next member of the same cluster; one was dropped. A re-upload corrected a wrong METHOD sentence
and a residue-1 phosphate that sat inside its own base (1.59 A), which no standard check had flagged.

**BASE arm.** The frozen policy, generalised from top-5 to 50 models: 25 per checkpoint, each ranked by the metric
its fleet spec names (pLDDT for the complex checkpoint, pTM for the RNA-only one), confidence = pLDDT/100. The
per-checkpoint cap mattered: pLDDT favoured one checkpoint while pTM, ranking score and gPDE favoured the other,
so an uncapped pLDDT ranking would have taken all 50 from one checkpoint. Relaxed at two OpenMM settings and
arbitrated per model; 2 of 50 models had no stereochemically clean relax and were dropped. It reused the server
arm's pool, so 35 of its 48 models are also in the server bundle.

**Expert arm.** The house rule is to copy the server arm unless an expert round changes the models. None was run
before the human deadline, so the copy is final.

The two selections are complementary. BASE is denser on average (mean distance from any pool member to its
nearest shipped model 1.42 A vs 1.62 A) and covers more distinct poses at a 4-5 A cluster threshold; the server
arm covers every 7 A cluster, and its worst-covered pool member is 5.4 A away, against 20.8 A for BASE (one
isolated, low-pLDDT pose). The ordering reverses between 5 A and 7 A, so neither is "better coverage" in general.

**Research agent input, in our words.** A research agent's analysis of the four SAMURI crystal copies and the
scaffold structures moved the SAMURI start to residue 319, pointed to a second motion (a ~28 degree pivot of the
SAMURI P1 helix between crystal copies), found no sign that SAMURI packs against the scaffold, and noted that a
later native intron structure (9QTJ) is a different construct. Our pool already spans the P1 pivot. A visual check
found that an odd geometry at the connector / 3' arm junction is present in 9C6I itself, and that an apparent knot
(304-308 crossing 385-389) was a crossing, not a knot (0 of 50 models knotted). Neither check changed a model.

**Gateway problems.** The first upload omitted the residue-1 phosphate; CASP checks atoms by position against its
template, so every atom was out of register and the whole upload failed. The fixed upload was rejected twice more
because CASP's template for A2445 was a protein skeleton; after we reported it and CASP fixed it, the same bundle
was accepted.

## Files

`inputs/`: sequence, input JSON, the 2-slot template CSV (built from public 9C6I and 9FN2 by
`*/scripts/build_partitioned_template.py`), the two per-cell fleet specs and their parent spec (copied from the repo; one comment line edited to drop a
reference to a private note, nothing else changed). The MSA is not
included: no submitted model used it. Each arm: `RECIPE.md`, `models.tsv`,
`scripts/`, `submission/`. The campaign folder, pool, intermediates and checkpoints are not included.
