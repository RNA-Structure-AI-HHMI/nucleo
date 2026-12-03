# CASP17 R2429: permuted intron-exon precursor of the T4 *td* group I intron

## Target

- One RNA chain, 345 nt, monomer, no ligand listed. Experimental method: cryo-EM.
- The construct is a permuted intron-exon (PIE) precursor of the bacteriophage T4 *td* (thymidylate synthase)
  group IA2 self-splicing intron. With guanosine it splices and circularises the segment between its two splice
  sites.
- Layout (construct numbering):

  | residues | what | 9KGG |
  |---|---|---|
  | 1-21 | 5' leader and designed homology arm | none |
  | 22-188 | intron 3' portion, ends at the terminal guanosine G188 (omega-G) | 101-267 |
  | 189-229 | the segment that gets circularised (region of interest, ROI); 3' splice site 188/189, 5' splice site 229/230 | none |
  | 230-322 | intron 5' portion | 3-95 (227-229 also sit on 9KGG 1-3, see below) |
  | 323-345 | clamp partner and 3' tail; 12-30 pair with 314-332 | none |

- 260 of 345 nt map at 100 % identity onto PDB 9KGG (cryo-EM, linear excised *td* intron, released 2025-11-12,
  after our training horizon). The two intron halves are in reversed order, so a sequence aligner cannot build the
  map; we wrote it block by block. Identity was first shown by Rfam `cmscan` (group I intron model hit as two
  blocks in reversed order) and the boundaries were then fixed against 9KGG and GenBank M12742.1.

## What CASP holds

All three groups, five models each (`<arm>/submission/`). Every held model matches our local bundle atom for atom.
The local multi-model bundle files carry the registration header, so they are not copied; `models.tsv` points to
the per-model source files.

| arm | group | submitted | models from |
|---|---|---|---|
| `base/` | TS488 DASLAB_HHMI_BASE | 2026-07-21 (METHOD re-upload 07-22) | calibrated_20260424_re0512, pLDDT order |
| `server/` | TS859 DASLAB_AI_HHMI_SRV | 2026-07-21 (METHOD re-upload 07-22) | calibrated_20260424_re0512 + strict_diverse_20260703 m4, exon-diversity order |
| `expert/` | TS820 DASLAB_AI_HHMI | 2026-08-02 (iter03; replaced iter02) | calibrated_20260424_re0512, expert-curated |

All 15 models are Nucleo predictions. No model comes from another predictor. The CASP download is the authority:
some campaign records say the server-arm bundles were "not yet submitted" or that no human-arm bundle was built;
CASP holds all three.

## Approach of each arm

**Base.** Fleet `calibrated_20260424_re0512` with the rMSA and the 9KGG template (t0). Template-free cells that
cannot reach the template core (median core RMSD > 5 A, i.e. all MSA-off template-free cells at 31-40 A) were
excluded by the server workflow's measured gate, which BASE took through the joint run; the rest ranked by pLDDT
with at most three models per checkpoint. Why: the fold is set by the template, and the standard slot quota for
template-free picks would have shipped models known to be ~35 A off. Models 1-3 are A2 with template (core 2.5-2.8 A
to 9KGG), 4-5 are A1 without template but with the MSA (3.4-3.5 A).

**Server.** Same pools plus strict_diverse member m4 with MSA and template. The core is near-invariant across the
template pool, so the workflow pinned the core and spread the five models over the untemplated exon: cluster exon
conformations after core superposition and take one model per cluster, from both fleets. Core 1.9-2.7 A.

**Expert.** Built with outside RNA structure experts, who asked for:

- the P1-like hairpin at the 5' end of 9KGG (P1ext) as a template in models 1-3, and left out of a couple of models;
- omega-G G188 docked in the guanosine site in four of five models, in a pose close to known group I structures;
- the base of the P1 stem as in 9KGG (U241 engaged by G264 and U265, G226 moved out) in at least two models,
  including model 1.

We rebuilt the P1 template register (t1-t3, see `inputs/README.md`) and ran 90 predictions per map. In the raw pool,
blanking the 8-nt linker 230-236 (which cannot map 1:1 onto the 7-nt loop of 9KGG) was the only change that let
omega-G dock; relax then docked omega-G in models 1 (t2) and 3 (t3), whose linker is not blanked. The docking
request matches the state of 7XD3, an apo pre-first-step group I precursor that docks its own omega-G. Construct
226-229 are exon residues, so 226:241 is the outer pair of the exon-guide helix; it and the requested P1-base
arrangement compete for the same face of U241 and never co-occur in 1,435 predictions. The bundle has omega-G docked
in 4/5 models (rank 1 included) and the requested P1-base arrangement in 1/5 (rank 2).
