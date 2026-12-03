#!/usr/bin/env python3
"""Build the gen2 `cb_cspec` arm: the VALIDATED CRIT-B atom template, on the contact specialist.

The iter04 CRIT-B cell installed the A153 -> G83.C180 A-minor with an atom-level template on the
ITT checkpoint (16/200 samples carried stack + the exact register). The contact specialist has an
IDENTICALLY-SHAPED atom-template head (verified by scripts/verify_ckpt_atomtpl.py) and has never
been tested on it. This arm is that measurement.

Everything about the conditioning is copied VERBATIM from
  projects/CAMPAIGN/iterations/iter04_expert_r2/experiments/critB_atomtpl/
    inputs/critB_t3d_at/bare_input.json
i.e. the arm that carried BOTH the 206-row core+bulge token-3D pin AND the 6-residue atom template:

  * template_cif           = critB_core_bulge_prot_c1.cif  -- chain A 206 C1' rows,
                             runs [(25,101),(151,156),(166,288)]; chain B the 254-row 1P8K
                             protein pin. The extra 151-156 run is LOAD-BEARING (it pins the
                             constructed A-rich bulge) and is deliberately NOT dropped.
  * atom_template_cif      = critB_atom_tight.cif -- 6 residues 83,84,152,153,179,180 / 130 atoms
  * atom_template_mappings = the same 6, identity-mapped
  * contact_pairs          = [(A312, B261, w 0.8)] -- unchanged from the ITT cell

Two deliberate differences from the ITT cell, both of them gen2's whole point:
  1. model_name          -> the p@0.15 contact specialist (specs/m2439_gen2_cb_cspec.yaml)
  2. proteinChain gets    -> gen2/msa/M2439_prot_unpaired.a3m (7,812 seq). The iter04 cell fed a
     unpairedMsaPath        1-sequence B.a3m, i.e. the protein was single-sequence there.

Because (2) is a second changed variable, specs/m2439_gen2_cb_itt.yaml re-runs the SAME input dir
on the ITT checkpoint, so the ITT-vs-CSPEC comparison is matched on everything but the weights.

Outputs:
  inputs/_tpl_cb/{critB_core_bulge_prot_c1.cif, critB_atom_tight.cif, critB_core_bulge.templates.csv}
  inputs/cb_cspec/{bare_input.json, A.a3m, A.MSA.fasta, A.templates.csv}
  specs/m2439_gen2_cb_cspec.yaml, specs/m2439_gen2_cb_itt.yaml
  inputs/_tpl_cb/PROVENANCE.json
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

ROOT = Path("$NUCLEO_REPO")
CRITB = (ROOT / "projects/CAMPAIGN/iterations/iter04_expert_r2"
                "/experiments/critB_atomtpl")
SRC_TPL = CRITB / "inputs/tpl"
SRC_ARM = CRITB / "inputs/critB_t3d_at/bare_input.json"

GEN2 = ROOT / "projects/CAMPAIGN/gen2"
TPL = GEN2 / "inputs/_tpl_cb"
ARM = GEN2 / "inputs/cb_cspec"
SPECS = GEN2 / "specs"

RNA_MSA = ROOT / "projects/CAMPAIGN/MSA/M1439_A.a3m"
PROT_MSA = GEN2 / "msa/M2439_prot_unpaired.a3m"

# reference gen2 arm -- the source of the M2439 name + the protein MSA wiring
REF_ARM = GEN2 / "inputs/wedge_L9_r1/bare_input.json"

COPY = ["critB_core_bulge_prot_c1.cif", "critB_atom_tight.cif", "critB_core_bulge.templates.csv"]

CSPEC = ("RNAnix-contactspecialist-base_MSA_3DT_atomT_contact_fromscratch"
         "_p@0.15_step@7999_ema_0.999")
ITT = ("RNAnix-ITT-base_MSA_3DT_atomT_contact_fromscratch"
       "_p@0.95_step@23999_ema_0.999")


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


SPEC_HEAD = """name: m2439_gen2_cb_{tag}
description: >
  M2439 gen2 arm `cb_cspec` -- the ATOM-TEMPLATE MEASUREMENT cell.
  Conditioning is the iter04 CRIT-B `critB_t3d_at` recipe verbatim: the 206-row core+bulge
  token-3D pin (runs [(25,101),(151,156),(166,288)]) + the 1P8K protein pin in one combined CIF,
  the 6-residue / 130-atom atom template over 83,84,152,153,179,180, and the single A312-B261
  contact at w 0.8. The ONLY thing that differs between this spec and
  specs/m2439_gen2_cb_itt.yaml is `model_name`.
{body}
checkpoints:
  - id: {cid}
    ckpt_dir: release_data/checkpoints
    model_name: {model}
    use_msa: true
    use_template: true
    use_contact: true
    rnaonly: false
    use_atom_template: true
"""

CSPEC_BODY = """  Checkpoint: the p@0.15 contact specialist. Its atom-template head is present, TRAINED and
  shape-identical to the ITT ckpt's -- verified by scripts/verify_ckpt_atomtpl.py, which loads both
  files and prints all 7 tensors: input_embedder.atom_template_{mlp.0 (128,9), mlp.2 (128,128),
  mask_embed (128,3) -> T=3 matching configs_base.max_atom_templates, out_proj (384,128)} and
  diffusion_module.atom_attention_encoder.atom_template_{invd_proj (16,3), pair_mask_proj (16,3),
  pair_out_proj (16,16)}. No key is missing, so nothing is silently fresh-initialised under
  --load_strict False. MEASURED CAVEAT: the contact specialist's DIFFUSION-CACHE (orientation)
  weights are markedly weaker than ITT's -- invd_proj rms 0.926 vs 2.387, pair_out_proj 0.181 vs
  0.796, pair_mask_proj 0.435 vs 0.674 -- while its INPUT (position) path is comparable or slightly
  heavier (mlp.0 0.256 vs 0.118, out_proj 0.0383 vs 0.0272). 8k steps vs 24k. The prior for this
  measurement is therefore: comparable POSITION obedience, weaker ORIENTATION obedience."""

ITT_BODY = """  Checkpoint: the ITT ckpt -- the MATCHED CONTROL for cb_cspec, not a production arm. The iter04
  16/200 CRIT-B number was measured with a 1-sequence protein MSA; this arm adds the 7,812-seq
  protein MSA, so it re-measures the ITT baseline on the identical input dir."""


def main() -> None:
    TPL.mkdir(parents=True, exist_ok=True)
    ARM.mkdir(parents=True, exist_ok=True)
    SPECS.mkdir(parents=True, exist_ok=True)

    prov = {"source": str(SRC_TPL), "files": {}}
    for name in COPY:
        src, dst = SRC_TPL / name, TPL / name
        shutil.copy2(src, dst)
        h = md5(src)
        assert h == md5(dst), name
        prov["files"][name] = {"md5": h, "bytes": src.stat().st_size}
        print(f"[copy] {name}  md5 {h}")

    # ---- bare_input.json: gen2 sequence block + verbatim critB conditioning ----
    ref = json.loads(REF_ARM.read_text())
    src = json.loads(SRC_ARM.read_text())
    assert len(ref) == len(src) == 1

    def seqmap(blk):
        out = {}
        for s in blk["sequences"]:
            for k, v in s.items():
                out[k] = v["sequence"]
        return out

    sr, ss = seqmap(ref[0]), seqmap(src[0])
    assert sr == ss, "M2439 and M1439 sequences differ -- STOP"
    print(f"[seq] M2439 == M1439: RNA {len(sr['rnaSequence'])} nt, "
          f"protein {len(sr['proteinChain'])} aa")

    block = json.loads(json.dumps(ref[0]))          # keeps name=M2439 + protein unpairedMsaPath
    cond = json.loads(json.dumps(src[0]["conditioning"]))
    # re-point the two template paths at the gen2 copies; everything else verbatim
    cond["template_cif"] = str(TPL / "critB_core_bulge_prot_c1.cif")
    cond["atom_template_cif"] = str(TPL / "critB_atom_tight.cif")
    block["conditioning"] = cond
    (ARM / "bare_input.json").write_text(json.dumps([block], indent=1))

    # sanity: the parts that must have survived the copy
    assert len(cond["atom_template_mappings"]) == 6
    assert sorted(m["query_res"] for m in cond["atom_template_mappings"]) == [83, 84, 152, 153, 179, 180]
    assert cond["template_unified_slot"] is False
    assert cond["contact_pairs"] == [{"chain_i": "A", "res_i": 312,
                                      "chain_j": "B", "res_j": 261, "weight": 0.8}]
    prot_msa = next(s["proteinChain"]["unpairedMsaPath"]
                    for s in block["sequences"] if "proteinChain" in s)
    assert Path(prot_msa).exists(), prot_msa
    print(f"[arm] cb_cspec conditioning keys: {sorted(cond)}")
    print(f"[arm] protein unpairedMsaPath = {prot_msa}")

    # ---- MSA + the provenance-twin template CSV the fleet harness insists on ----
    for name in ("A.a3m", "A.MSA.fasta"):
        p = ARM / name
        if p.is_symlink() or p.exists():
            p.unlink()
        os.symlink(RNA_MSA, p)
    shutil.copy2(TPL / "critB_core_bulge.templates.csv", ARM / "A.templates.csv")
    print(f"[arm] A.a3m -> {RNA_MSA}")

    # ---- specs ----
    for tag, cid, model, body in (("cspec", "CB_CSPEC", CSPEC, CSPEC_BODY),
                                  ("itt", "CB_ITT", ITT, ITT_BODY)):
        ck = ROOT / "release_data/checkpoints" / f"{model}.pt"
        assert ck.exists(), ck
        p = SPECS / f"m2439_gen2_cb_{tag}.yaml"
        p.write_text(SPEC_HEAD.format(tag=tag, cid=cid, model=model, body=body))
        print(f"[spec] {p.name}  ckpt {ck.stat().st_size/1e9:.2f} GB OK")

    (TPL / "PROVENANCE.json").write_text(json.dumps(prov, indent=1))
    print(f"[prov] {TPL / 'PROVENANCE.json'}")


if __name__ == "__main__":
    main()
