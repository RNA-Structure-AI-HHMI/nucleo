# M2439 server arm (TS859, DASLAB_AI_HHMI_SRV): recipe

The five models are the M1439 AI_HHMI_SRV bundle "v5h" (built 2026-07-14/15, uploaded for M1439 on 2026-07-15),
re-headered to `TARGET M2439` and uploaded on 2026-07-29. R2439 TS859 is CASP's extraction of RNA chain `0`; we
uploaded nothing for R2439.

Approach: the same protein fold pin as the base arm, plus three cross-chain contacts that steer the maturase basic
patch (K258/R261/R265 in target numbering; K236/R239/R243 in the 1P8K numbering, offset +22) onto the intron's
P4-P6 domain, on the contact-specialist checkpoint. Which way the patch sits on that domain is not known, so five
input configs each steer it to a different register, and the five models were spread over the registers.

Two notes on what "server" means here:
- The SRV group is registered as a CASP server group. These models were built by the server workflow inside the
  M1439 server window, before any expert input on this target. The hedge configs, the register mapping and the
  choice among four candidate bundles (v3, v4, v5c, v5h) came from the workflow and its critic agent, run in the
  agent session.
- For M2439 nothing new was done: the expert-reviewed models went to the expert arm only.

## Code

- Branch `dev`.
- PARTIAL: no commit or gitstate was recorded for the runs (2026-07-15 00:33-00:52). The last commit on the branch
  before them is `dev:12` (2026-07-06); code commits followed later on 2026-07-15, so the working tree is
  unknown.
- Environments: `nucleo` (inference, selection), `nucleo_openmm` (relax).

## Checkpoint

`release_data/checkpoints/RNAnix-contactspecialist-base_MSA_3DT_atomT_contact_fromscratch_p@0.15_step@7999_ema_0.999.pt`
(a from-scratch contact-trained checkpoint; not a fleet member; released as the contact specialist). It was chosen over the ITT checkpoint
because in a 30-sample test on this target it satisfied two of three contacts in 97% of samples against 60%.

## Steps

1. **Shared input.** As in `../base/RECIPE.md` steps 1-3: RNA chain A + protein chain B, RNA rMSA
   (`../inputs/msa/M1439_A.a3m`), protein query only, 1P8K token-3D protein pin
   (`../inputs/templates/scaffold_prot_c1.cif`, `template_unified_slot: false`). No RNA template reached the model
   (log: `scaffold_prot_c1.cif: 1 slot(s), 254 mapped tokens`; the staged RNA CSV was ignored).
2. **Contact target.** From the literature: R239 (our R261) is the one mutationally validated RNA-binding residue
   (Bolduc 2003, PDB 1P8K paper), and the maturase footprint lies across the P4-P6 domain (Caprara 2007). The P5a
   A-rich bulge and the P4-P6 domain were located in our numbering by structure (`scripts` of the M1439 project:
   `analyze_ss_topology.py`, `verify_domain.py`; not copied, analysis only).
3. **Five hedge configs** `../inputs/json/server/M1439_hedge_reg{1..5}.json`, each with the pin and three contacts
   (RNA chain A residue to protein chain B residue, weights 1.0 / 0.6 / 0.6):

   | config | seed | R261 to | K258 to | R265 to | aim |
   |---|---|---|---|---|---|
   | reg1 | 6001 | 149 | 156 | 52 | P5a bulge |
   | reg2 | 6002 | 157 | 280 | 158 | P5b distal edge |
   | reg3 | 6003 | 86 | 87 | 178 | P4/P5 junction |
   | reg4 | 6004 | 152 | 177 | 152 | P5a, shifted |
   | reg5 | 6005 | 86 | 87 | 62 | P4/P5 junction, variant |

   The triples are the registers reached by the earlier v4 candidate picks. PARTIAL: the five JSONs were written in
   the agent session; no builder script is saved.
4. **Inference.** `scripts/single_fleet_cond.sh` with `../inputs/fleet_specs/m1439_contactspec.yaml` (MSA on,
   template on, contacts on, atom template off), `N_SAMPLE=30`, one seed per config: 150 predictions. LSF jobs
   153099542-153099546 (H100, 2026-07-15).
   - `fleet_predict.py` passed `--inference_dropout True` by default, a no-op at the time; a re-run drops it.
   - 4 recycles (checkpoint id as `--model_name`).
   - PARTIAL: the `bsub` lines are not saved; each job's environment is in its log (`hreg1..5`).
5. **Selection.** `scripts/select_m1439_v5h.py` (uses `descriptor` and `farthest_point` from
   `scripts/select_m1439_v4.py`): gate each raw prediction on (a) the mean distance from K258/R261/R265 to the
   P4-P6 domain (RNA 82-181, C1') below 15 A and (b) at most 60 cross-chain heavy-atom pairs within 2.4 A; then pick
   five by greedy farthest-point sampling on the register vector (nearest RNA nucleotide to each of the three
   residues), starting from the highest-pLDDT gated prediction. Picks: reg1 s6001/5, reg4 s6004/28, reg3 s6003/12,
   reg2 s6002/4, reg1 s6001/4. Models 1 and 5 share a register but differ in RNA conformation (C1' RMSD 7.2 A).
6. **Relax.** `scripts/relax_bundle.sh` + `scripts/relax_complex.py` (same recipe as the base arm: backbone
   restrained at 10 kcal/mol/A^2, 3,000 iterations, CUDA) + `scripts/restore_pdb_atoms_and_bfactors.py`. LSF job
   153099569 (log `relax_v5h2`; an earlier job 153099566 was killed).
7. **Format.** `scripts/build_casp_m1439.py <relaxed_dir> <registration code> method_ai_hhmi_srv_v5h.txt <out.pdb>`
   (protein `A`, RNA `0`, protein first). Output `M1439_DASLAB_AI_HHMI_SRV_v5h.pdb`.
8. **Re-header for M2439** (2026-07-29):
   `sed 's/^TARGET M1439$/TARGET M2439/' M1439_DASLAB_AI_HHMI_SRV_v5h.pdb > M2439_DASLAB_AI_HHMI_SRV.pdb`
   (anchored; one line differs). Format check against the official M2439 template passed.

## Known defect shipped

Model 2 has two broken RNA bases left by the relax: the U269 ring bonds are 1.77-2.06 A (normal about 1.4) and the
G342 C2-N2 bond is 2.33 A (G342 is the 3' splice-site guanosine, omega G, as recorded by the campaign). Re-measured here on
`submission/M2439TS859_2`. OST reported this as 7 bad bonds and 1 bad angle. It was shipped unchanged because these
coordinates were already accepted for M1439 and a fix would have been a step outside the server workflow.

## Check against CASP

`submission/M2439TS859_1..5` equal the five relaxed v5h models atom for atom; `submission/R2439TS859_1..5` equal
their chain `0`. The local multi-model file `M2439_DASLAB_AI_HHMI_SRV.pdb` is not copied (registration code in its
header).
