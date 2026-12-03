# CASP17 M1435: METTL16 bound to the MALAT1 triple helix

CASP replaced M1435 with M2435 (entry 2026-07-30), which re-issues the same three sequences with
the stoichiometry given as A1B1C1, which is what we had assumed. CASP holds five models from each of our three
groups for M1435 (`$CASP17_ARCHIVE/ours/M1435/`). The re-issue is a separate campaign
(`20260801_CASP17_M2435`); three of its expert models are M1435 expert models 1, 3 and 4 after a crystal graft.

Related record: [`../M2435/`](../M2435/). CASP re-issued the molecule because the first round (M1435) asked
participants to guess the stoichiometry and the second (M2435) gave the true stoichiometry. Inputs duplicated in
`../M2435/inputs/` (the protein MSA, the two query-only RNA a3m, `M1435_v2_template.cif` and the contact fleet spec,
byte for byte, some renamed there) are kept in both folders so each stands alone.

## Target

- Hybrid all-group target, entry 2026-07-16, server deadline 2026-07-19, human deadline 2026-07-30. Experimental
  method: cryo-EM. 622 residues; stoichiometry given as unknown.
- Protein (our chain A, CASP chain `A`): human METTL16 (UniProt Q86W50, 562 aa), an m6A methyltransferase domain
  (MTD, about 1-291) and a C-terminal KA-1 / VCR RNA-binding region, with a disordered insert at about 411-508 and
  an arginine-rich loop (RRR, 382-388).
- RNA: the MALAT1 3' ENE+A triple helix as two strands, 18 nt (our B, CASP `0`) and 42 nt (our C, CASP `1`). They
  are exactly 4PLX chain A residues 1-18 and 35-76 with the apical hairpin removed. The helix has nine U.A-U
  Hoogsteen triples and one protonated C+.G-C triple (C12 of strand 1 with G37-C8 of strand 2), next to a C-G
  doublet (G7-C38).
- No ligand. MALAT1 binds METTL16 tightly but is not methylated by it, so no adenine belongs in the catalytic
  pocket. No structure of the complex was public at the time; the free RNA (4PLX) and each protein domain (6DU4
  MTD, 6M1U KA-1) were.
- What was known going in: the RNA fold (exact template) and the two domain folds. What was unknown: the docking of
  the protein on the RNA, and the arrangement of the two domains.

## Arms

| arm | folder | CASP model | approach |
|---|---|---|---|
| base | `base/` | TS488, DASLAB_HHMI_BASE | frozen A2 template checkpoint, global-pLDDT top 5 |
| server | `server/` | TS859, DASLAB_AI_HHMI_SRV | contact-steered docking grid, mechanism gate, interface PDE, docking-mode cover |
| expert | `expert/` | TS820, DASLAB_AI_HHMI | re-selection after expert feedback: the C+.G-C triple formed and read |

All 15 models are Nucleo predictions; none comes from an external predictor.

All three arms share one input foundation, built by the workflow; BASE took it through the joint run. Without help,
the model formed no Hoogsteen third strand in the probe runs and misfolded the KA-1 domain (TM 0.35). An RNA MSA did
not help the triplex: it lifted the duplex from 40% to 96% of samples but the third strand only from 0% to 3%. So
the RNA got the 4PLX template, and the protein got a deep MSA plus its two domain structures as templates. A small
inference change (`template_slot_groups`) put the two RNA strands in one template slot, so their inter-strand
register is conveyed, and each protein domain in its own slot, so the domain arrangement and the docking stay free.

**Base.** The frozen policy: the `calibrated_20260424` A2 template checkpoint, global-pLDDT top 5 from 345
predictions, no contacts, OpenMM relax. It is the fixed-policy comparison. All five models sit in one docking mode.

**Server.** The docking had no direct data, so the arm sampled hypotheses. Transferring the RNA face of four
fission-yeast KA-1:RNA structures put the RRR loop on the RNA; the published competitor panel put the protein at
the centre of the triplex. Eight contact configurations steered the RRR onto different RNA faces on the contact
specialist checkpoint. Out of 2,175 predictions, the five models were the two most confident unsteered ones (by
interface PDE) and the best representative of three further docking modes.

**Expert.** The arm started from the round-1 server bundle. On 2026-07-17, before the expert's review, two research
agents reviewed that bundle. They tightened some claims in our brief and suggested two scoring changes: judge the
catalytic pocket by full catalytic geometry, not by a simple distance cut, and reward contact from the KA-1 / VCR
region. None of this changed the models. The expert's review (2026-07-29), summarised as the criteria we applied:
- the C+.G-C triple must be formed, and at least four models should show a protein contact to a base of that
  triple;
- a 2:1 protein:RNA model could be tried.

Measuring the round-1 models showed that none of the five formed the triple and none touched its bases. Two causes:
- the gate counted Hoogsteen triples, 8 of 10 required, and the models dropped exactly this one;
- the force field, which has no protonated cytosine, opened the pair during relax.

We re-selected from the existing pool and required the triple to be formed and read by a structured RNA-binding
region. We restrained that pair during relax and re-measured every gate after relax. The 2:1 models were built,
but none kept the triplex and the two protein copies overlapped, so none shipped. This bundle (round 2) is what
CASP holds.

A further note from the expert, on the same day, asked for the protonated C12 to be coplanar with its own pair, and
approved the docking diversity and the 1:1 stoichiometry. In response, an atom-level template failed: it cannot set a
base's orientation. A per-target inference-time fine-tune did fix the tilt. We kept the round-2 bundle anyway:
- the triple was already formed (sub-angstrom as a unit);
- the expected score gain was small (estimated at about +0.015 best-of-5 lDDT, not re-checked);
- the fine-tuned models were worse on the KA-1 domain.
