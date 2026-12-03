#!/usr/bin/env python3
"""Prove the cb_cspec arm's conditioning reaches the model. CPU only, no GPU, no launch.

Same discipline as verify_inputs.py, plus the atom-template channel:

  1. fleet_predict.build_variant_json -- the harness-rewritten JSON (what predict_rna.py actually
     reads) must STILL carry template_cif, atom_template_cif, atom_template_mappings, contact_pairs
     and the protein's unpairedMsaPath. The harness overwrites template_csv_files; if it also
     clobbered the atom-template keys the arm would silently run without one.
  2. runner.msa_search.need_msa_search must be False, or the runner re-searches and discards our a3m.
  3. _build_template_features_from_cif -- must be 2 slots / 460 mapped tokens (206 RNA + 254 prot).
     206, NOT the 200 of the other gen2 arms: the CRIT-B pin adds the 151-156 bulge run.
  4. _build_contact_map_from_pairs -- 1 in-contact, 0 unmapped, resolving to (A312, B261, 0.8).
  5. _build_atom_template_from_cif -- 130 atoms matched across 6 residue mappings, in slot 0 of a
     T=3 tensor, and every matched atom must belong to one of 83/84/152/153/179/180 of chain A.
  6. ATOM-INDEX SEPARATION of the CRIT-B partners. The atom template's SE(3)-invariant
     (orientation) channel is windowed to |i-j| <= 48 atoms guaranteed / < 80 atoms at all
     (docs/atom_template_capability_limits.md). Only the mean-pooled POSITION channel has unlimited
     range. This prints the real per-pair atom-index gaps so the measurement is interpreted against
     the right channel.

Usage: python3 verify_cb_cspec.py
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

ROOT = Path("$NUCLEO_REPO")
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import fleet_predict as fp  # noqa: E402
from nucleo.data.infer_data_pipeline_rna import (  # noqa: E402
    _build_atom_template_from_cif,
    _build_contact_map_from_pairs,
    _build_template_features_from_cif,
)
from nucleo.data.inference.json_to_feature import SampleDictToFeatures  # noqa: E402
from runner.msa_search import need_msa_search  # noqa: E402  (development-repository module; not released)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

GEN2 = ROOT / "projects/CAMPAIGN/gen2"
ARM = GEN2 / "inputs/cb_cspec"
SPECS = [GEN2 / "specs/m2439_gen2_cb_cspec.yaml", GEN2 / "specs/m2439_gen2_cb_itt.yaml"]
VERIFY = GEN2 / "verify"

EXPECT_SLOTS = 2
EXPECT_TOKENS = 460          # 206 RNA C1' pin rows + 254 protein rows
EXPECT_ATOM_TPL = 130        # atoms of residues 83,84,152,153,179,180
ATOM_RES = [83, 84, 152, 153, 179, 180]
# the CRIT-B criterion: A153 minor-groove-docked onto the G83.C180 pair; A152 flanks
CRITB_PAIRS = [(153, 83), (153, 180), (152, 83), (152, 180), (83, 180)]


def main() -> int:
    VERIFY.mkdir(parents=True, exist_ok=True)
    data = json.loads((ARM / "bare_input.json").read_text())
    rna_letters = fp.extract_rna_chain_letters(data)
    target = fp.extract_target_name(data)
    rows = []
    ok = True
    gap_report = None

    for spec_path in SPECS:
        for ckpt in fp.load_fleet_spec(spec_path):
            # ---- 1. harness rewrite ----
            msa_paths = fp.discover_rna_paths(rna_letters, target, ARM, "msa")
            tpl_paths = fp.discover_rna_paths(rna_letters, target, ARM, "template")
            variant = fp.build_variant_json(data, ckpt, msa_paths, tpl_paths)
            (VERIFY / f"cb_cspec__{ckpt.id}.json").write_text(json.dumps(variant, indent=1))
            block = variant[0]
            cond = block["conditioning"]

            prot_msa = next(s["proteinChain"].get("unpairedMsaPath")
                            for s in block["sequences"] if "proteinChain" in s)
            rna_msa = next(s["rnaSequence"].get("unpairedMsaPath")
                           for s in block["sequences"] if "rnaSequence" in s)
            have_cif = "template_cif" in cond
            have_at = "atom_template_cif" in cond and len(cond.get("atom_template_mappings", [])) == 6
            n_pairs_in = len(cond.get("contact_pairs", []))

            # ---- 2. no re-search ----
            need = need_msa_search(block)

            # ---- featurize once ----
            s2f = SampleDictToFeatures(block)
            feats, atom_array, _ = s2f.get_feature_dict()
            n_tokens = int(feats["residue_index"].shape[0])
            asym = feats["asym_id"].numpy()
            resid = feats["residue_index"].numpy()
            a2t = feats["atom_to_token_idx"].numpy()

            # ---- 3. token-3D ----
            tf = _build_template_features_from_cif(
                cif_path=cond["template_cif"],
                chain_mapping=cond["template_chain_mapping"],
                residue_offset=cond.get("template_residue_offset", {}),
                residue_map=cond.get("template_residue_map"),
                query_features=feats,
                query_atom_array=atom_array,
                n_tokens=n_tokens,
                unified_slot=cond.get("template_unified_slot", False),
                slot_groups=cond.get("template_slot_groups"),
            )
            n_slots = int(tf.get("n_templates", 0))
            n_tok = int(tf["template_coords_mask"].sum()) if tf else 0
            mask_any = (tf["template_coords_mask"].sum(0) > 0) if tf else np.zeros(n_tokens, bool)
            n_rna_pin = int((mask_any & (asym == 0)).sum())
            n_prot_pin = int((mask_any & (asym == 1)).sum())
            pinned_rna = sorted(int(r) for r in resid[mask_any & (asym == 0)])
            bulge_pinned = all(r in pinned_rna for r in range(151, 157))

            # ---- 4. contacts ----
            cf = _build_contact_map_from_pairs(
                contact_pairs=cond["contact_pairs"], query_features=feats,
                n_tokens=n_tokens, atom_array=atom_array)
            cm = cf["contact_map"]
            n_contacts = int((cm > 0).sum()) // 2
            got = set()
            ii, jj = np.where(np.triu(cm, 1) > 0)
            for a, b in zip(ii, jj):
                got.add(("AB"[int(asym[a])], int(resid[a]), "AB"[int(asym[b])], int(resid[b]),
                         round(float(cm[a, b]), 3)))
            want = {("A", p["res_i"], "B", p["res_j"], round(p["weight"], 3))
                    for p in cond["contact_pairs"]}
            want |= {("B", p["res_j"], "A", p["res_i"], round(p["weight"], 3))
                     for p in cond["contact_pairs"]}
            pairs_ok = got <= want and len(got) == n_pairs_in

            # ---- 5. atom template ----
            atf = _build_atom_template_from_cif(
                specs=[(cond["atom_template_cif"], cond["atom_template_mappings"])],
                query_features=feats, query_atom_array=atom_array, max_atom_templates=3)
            at_mask = atf.get("atom_template_mask")
            n_at = int(at_mask.sum()) if at_mask is not None else 0
            at_T = int(at_mask.shape[0]) if at_mask is not None else 0
            at_slot0 = int(at_mask[0].sum()) if at_mask is not None else 0
            at_res = sorted({int(resid[a2t[i]]) for i in np.where(at_mask[0] > 0)[0]}) \
                if at_mask is not None else []
            at_chains = sorted({"AB"[int(asym[a2t[i]])] for i in np.where(at_mask[0] > 0)[0]}) \
                if at_mask is not None else []
            at_ok = (n_at == EXPECT_ATOM_TPL and at_T == 3 and at_slot0 == EXPECT_ATOM_TPL
                     and at_res == ATOM_RES and at_chains == ["A"])

            # ---- 6. atom-index separation (report once) ----
            if gap_report is None:
                idx = {r: np.where((asym[a2t] == 0) & (resid[a2t] == r))[0] for r in ATOM_RES}
                gap_report = {}
                for r1, r2 in CRITB_PAIRS:
                    d = int(np.abs(idx[r1][:, None] - idx[r2][None, :]).min())
                    gap_report[f"{r1}-{r2}"] = d

            good = (have_cif and have_at and need is False and prot_msa and rna_msa
                    and n_slots == EXPECT_SLOTS and n_tok == EXPECT_TOKENS and bulge_pinned
                    and n_contacts == n_pairs_in and pairs_ok and at_ok)
            ok &= good
            rows.append(dict(ckpt=ckpt.id, model=ckpt.model_name,
                             use_atom_template=ckpt.use_atom_template,
                             slots=n_slots, tokens=n_tok, rna_pin=n_rna_pin, prot_pin=n_prot_pin,
                             bulge_151_156_pinned=bulge_pinned,
                             contacts=n_contacts, pairs_ok=pairs_ok, contact_resolved=sorted(got),
                             atom_tpl_atoms=n_at, atom_tpl_T=at_T, atom_tpl_res=at_res,
                             need_msa_search=need, prot_msa=bool(prot_msa), rna_msa=bool(rna_msa),
                             verdict="PASS" if good else "FAIL"))

    print("\n" + "=" * 112)
    print(f"{'ckpt':10s} {'atomT':6s} {'slots':>5s} {'tok':>4s} {'rna':>4s} {'prot':>4s} "
          f"{'bulge':>5s} {'cmap':>4s} {'atAtoms':>7s} {'atT':>3s} {'needMSA':>7s} "
          f"{'pMSA':>4s} {'rMSA':>4s}  verdict")
    for r in rows:
        print(f"{r['ckpt']:10s} {str(r['use_atom_template']):6s} {r['slots']:5d} {r['tokens']:4d} "
              f"{r['rna_pin']:4d} {r['prot_pin']:4d} {str(r['bulge_151_156_pinned']):>5s} "
              f"{r['contacts']:4d} {r['atom_tpl_atoms']:7d} {r['atom_tpl_T']:3d} "
              f"{str(r['need_msa_search']):>7s} {str(r['prot_msa']):>4s} {str(r['rna_msa']):>4s}  "
              f"{r['verdict']}")
    print("=" * 112)
    print(f"atom-template residues in slot 0: {rows[0]['atom_tpl_res']}")
    print(f"contact resolved to: {rows[0]['contact_resolved']}")
    print("\nCRIT-B partner separation in ATOM INDEX (orientation channel: <=48 guaranteed, "
          ">=80 never visible):")
    for k, v in gap_report.items():
        vis = "visible" if v <= 48 else ("partial" if v < 80 else "NEVER VISIBLE")
        print(f"  res {k:9s} min |i-j| = {v:6d} atoms   -> {vis}")

    (VERIFY / "cb_cspec_report.json").write_text(
        json.dumps({"rows": rows, "atom_index_gaps": gap_report, "all_pass": ok}, indent=1))
    print(f"\nrewritten harness JSONs + report: {VERIFY}")
    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
