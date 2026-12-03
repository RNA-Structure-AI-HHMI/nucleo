#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Stanford University and Howard Hughes Medical Institute. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Evaluate how well Nucleo predictions satisfy input conditioning constraints.

Given prediction CIF files and the original inference JSON, computes:
  - Template RMSD (C1' RMSD to template for mapped residues, after superposition)
  - Contact satisfaction (fraction of input contacts within distance threshold)
  - Per-contact distances
  - Summary report across all samples

Usage:
    python scripts/evaluate_constraints.py \
        --input_json <run>/inference_inputs.json \
        --predictions_dir <run>/predictions \
        --output_report <run>/predictions/constraint_report.json
"""

import argparse
import json
import logging
import os
import re
from glob import glob

import numpy as np

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------
# Structure loading
# -----------------------------------------------------------------------


def load_cif_c1_coords(cif_path: str) -> dict[tuple[str, int], np.ndarray]:
    """
    Load C1' coordinates from a CIF file.

    Returns dict mapping (chain_id, res_id) -> np.array(3,).
    For ligand atoms (no C1'), uses the first atom per residue.
    """
    import biotite.structure.io.pdbx as pdbx

    pdbx_file = pdbx.CIFFile.read(cif_path)
    atom_array = pdbx.get_structure(pdbx_file, model=1)

    coords = {}
    for chain_id in sorted(set(atom_array.chain_id)):
        chain_mask = atom_array.chain_id == chain_id
        chain_atoms = atom_array[chain_mask]
        for rid in np.unique(chain_atoms.res_id):
            res_mask = chain_atoms.res_id == rid
            res_atoms = chain_atoms[res_mask]
            c1_mask = res_atoms.atom_name == "C1'"
            if np.any(c1_mask):
                coords[(chain_id, int(rid))] = res_atoms.coord[c1_mask][0]
            else:
                coords[(chain_id, int(rid))] = res_atoms.coord[0]
    return coords


def superpose_and_rmsd(coords_pred: np.ndarray, coords_ref: np.ndarray) -> tuple[float, np.ndarray]:
    """
    Compute RMSD between two coordinate sets after optimal superposition (Kabsch).

    Args:
        coords_pred: (N, 3) predicted coordinates
        coords_ref: (N, 3) reference coordinates

    Returns:
        (rmsd, superposed_pred) tuple
    """
    assert coords_pred.shape == coords_ref.shape
    n = len(coords_pred)
    if n == 0:
        return float("nan"), coords_pred

    # Center both
    center_pred = coords_pred.mean(axis=0)
    center_ref = coords_ref.mean(axis=0)
    p = coords_pred - center_pred
    q = coords_ref - center_ref

    # Kabsch: find optimal rotation
    H = p.T @ q
    U, S, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    sign_matrix = np.diag([1, 1, np.sign(d)])
    R = Vt.T @ sign_matrix @ U.T

    # Apply rotation and compute RMSD
    p_rotated = p @ R.T
    diff = p_rotated - q
    rmsd = np.sqrt((diff**2).sum() / n)

    superposed = p_rotated + center_ref
    return rmsd, superposed


# -----------------------------------------------------------------------
# Template RMSD
# -----------------------------------------------------------------------


def load_cif_residue_names(cif_path: str) -> dict[tuple[str, int], str]:
    """Load residue names from a CIF file. Returns (chain_id, res_id) -> res_name."""
    import biotite.structure.io.pdbx as pdbx

    pdbx_file = pdbx.CIFFile.read(cif_path)
    atom_array = pdbx.get_structure(pdbx_file, model=1)

    res_names = {}
    for chain_id in set(atom_array.chain_id):
        chain_atoms = atom_array[atom_array.chain_id == chain_id]
        for rid in np.unique(chain_atoms.res_id):
            res_atoms = chain_atoms[chain_atoms.res_id == rid]
            res_names[(chain_id, int(rid))] = res_atoms.res_name[0]
    return res_names


# Standard polymer residue names (DNA, RNA, protein)
_POLYMER_RES_NAMES = {
    "DA",
    "DG",
    "DC",
    "DT",  # DNA
    "A",
    "G",
    "C",
    "U",  # RNA
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",  # Protein
}


def compute_template_rmsd(
    pred_cif: str,
    template_cif: str,
    chain_mapping: dict[str, str],
    residue_offset,
    residue_map: "dict | None" = None,
) -> dict:
    """
    Compute C1' RMSD between prediction and template for mapped polymer residues.

    residue_offset: {chain: int} or one int for every chain (query residue = template residue + offset);
    residue_map: {chain: {query res: template res}} pairs residues explicitly and overrides the offset for that chain
    (unmapped residues stay out), as the featurizer reads template_residue_map / template_residue_offset.

    Only polymer residues (DNA/RNA/protein) are matched. Ligand residues in
    the template (e.g., AMP) are skipped even if they have C1' atoms, to avoid
    spurious matches with polymer residues at the same offset position.

    Computes the RMSD after optimal Kabsch superposition over the matched
    residues only, consistent with self_aligned_rmsd in nucleo/metrics/rmsd.py.

    Returns dict with rmsd, n_mapped, per_residue_distances.
    """
    pred_coords = load_cif_c1_coords(pred_cif)
    template_coords = load_cif_c1_coords(template_cif)
    template_res_names = load_cif_residue_names(template_cif)

    # Build matched coordinate arrays
    pred_list = []
    ref_list = []
    residue_labels = []

    if not isinstance(residue_offset, dict):
        residue_offset = {k: int(residue_offset or 0) for k in chain_mapping}
    residue_map = residue_map or {}
    for query_chain, template_chain in chain_mapping.items():
        if query_chain.startswith("L"):
            continue  # Skip ligand chain mappings
        if query_chain in residue_map:
            for q, t in residue_map[query_chain].items():
                pred_key, tmpl_key = (query_chain, int(q)), (template_chain, int(t))
                if (
                    template_res_names.get(tmpl_key, "") in _POLYMER_RES_NAMES
                    and pred_key in pred_coords
                    and tmpl_key in template_coords
                ):
                    pred_list.append(pred_coords[pred_key])
                    ref_list.append(template_coords[tmpl_key])
                    residue_labels.append(f"{query_chain}:{int(q)}")
            continue
        offset = residue_offset.get(query_chain, 0)

        # Find all polymer template residues for this chain
        template_res_ids = sorted(rid for (cid, rid) in template_coords if cid == template_chain)

        for template_rid in template_res_ids:
            # Skip non-polymer residues (e.g., AMP ligand in template)
            tmpl_res_name = template_res_names.get((template_chain, template_rid), "")
            if tmpl_res_name not in _POLYMER_RES_NAMES:
                continue

            query_rid = template_rid + offset
            pred_key = (query_chain, query_rid)
            tmpl_key = (template_chain, template_rid)

            if pred_key in pred_coords and tmpl_key in template_coords:
                pred_list.append(pred_coords[pred_key])
                ref_list.append(template_coords[tmpl_key])
                residue_labels.append(f"{query_chain}:{query_rid}")

    if len(pred_list) == 0:
        return {"rmsd": float("nan"), "n_mapped": 0, "per_residue": []}

    pred_arr = np.array(pred_list)
    ref_arr = np.array(ref_list)

    # Kabsch alignment + RMSD (only over matched/masked residues)
    rmsd, superposed = superpose_and_rmsd(pred_arr, ref_arr)

    # Per-residue distances after superposition
    per_res_dist = np.sqrt(((superposed - ref_arr) ** 2).sum(axis=1))

    per_residue = [{"residue": label, "distance": float(d)} for label, d in zip(residue_labels, per_res_dist)]

    return {
        "rmsd": float(rmsd),
        "n_mapped": len(pred_list),
        "per_residue": per_residue,
    }


def compute_ligand_template_rmsd(
    pred_cif: str,
    template_cif: str,
    chain_mapping: dict[str, str],
    residue_offset: dict[str, int],
) -> dict:
    """
    Compute ligand RMSD between prediction and template.

    Each ligand heavy atom is its own token. We match atoms by name within
    the mapped residue, then compute RMSD after optimal superposition.

    Two RMSD variants are returned:
      - ligand_rmsd_aligned: RMSD after aligning only the ligand atoms
        (measures internal geometry match)
      - ligand_rmsd_global: RMSD after aligning the polymer backbone first,
        then measuring ligand deviation (measures absolute placement)

    Args:
        pred_cif: Path to predicted structure CIF.
        template_cif: Path to template CIF.
        chain_mapping: Must include a ligand key like "L1": "A".
        residue_offset: Must include offset for the ligand key.

    Returns:
        Dict with ligand_rmsd_aligned, ligand_rmsd_global, n_atoms_matched,
        per_atom distances.
    """
    import biotite.structure.io.pdbx as pdbx

    # Load full atom arrays (need atom names, not just C1')
    tmpl_pdbx = pdbx.CIFFile.read(template_cif)
    tmpl_array = pdbx.get_structure(tmpl_pdbx, model=1)

    pred_pdbx = pdbx.CIFFile.read(pred_cif)
    pred_array = pdbx.get_structure(pred_pdbx, model=1)

    # Find ligand chain mappings
    ligand_mappings = {k: v for k, v in chain_mapping.items() if k.startswith("L")}
    if not ligand_mappings:
        return {
            "ligand_rmsd_aligned": float("nan"),
            "ligand_rmsd_global": float("nan"),
            "n_atoms_matched": 0,
            "per_atom": [],
        }

    # Build template atom lookup: (chain, res_id, atom_name) -> coord
    tmpl_atom_coords = {}
    for atom in tmpl_array:
        tmpl_atom_coords[(atom.chain_id, int(atom.res_id), atom.atom_name)] = atom.coord

    # Determine prediction ligand chain letter
    # Chains are assigned A, B, C, ... in sequence order
    pred_chains = sorted(set(pred_array.chain_id))

    # Match ligand atoms
    lig_pred_list = []
    lig_ref_list = []
    atom_labels = []

    if not isinstance(residue_offset, dict):  # one int: every key of the mapping, L keys included (input_json.md)
        residue_offset = {k: int(residue_offset or 0) for k in chain_mapping}
    for lig_key, tmpl_chain in ligand_mappings.items():
        lig_offset = residue_offset.get(lig_key, 0)

        # Find all ligand residues in the prediction
        # Ligand is typically the last chain (B for monomer+ligand)
        # We need to find which prediction chain corresponds to the ligand
        # Use residue names: look for non-polymer residues
        for pred_chain in pred_chains:
            pred_chain_mask = pred_array.chain_id == pred_chain
            pred_chain_atoms = pred_array[pred_chain_mask]
            res_names = set(pred_chain_atoms.res_name)
            # If any residue is non-polymer, this might be the ligand chain
            if not res_names.intersection(_POLYMER_RES_NAMES) or res_names == set():
                # This is a ligand chain
                for atom in pred_chain_atoms:
                    pred_atom_name = atom.atom_name
                    pred_res_id = int(atom.res_id)
                    # Map to template: template_res = query_res - offset
                    tmpl_res_id = pred_res_id - lig_offset
                    tmpl_key = (tmpl_chain, tmpl_res_id, pred_atom_name)
                    if tmpl_key in tmpl_atom_coords:
                        lig_pred_list.append(atom.coord)
                        lig_ref_list.append(tmpl_atom_coords[tmpl_key])
                        atom_labels.append(pred_atom_name)

    if len(lig_pred_list) == 0:
        return {
            "ligand_rmsd_aligned": float("nan"),
            "ligand_rmsd_global": float("nan"),
            "n_atoms_matched": 0,
            "per_atom": [],
        }

    lig_pred_arr = np.array(lig_pred_list)
    lig_ref_arr = np.array(lig_ref_list)

    # 1. Ligand-aligned RMSD (align ligand to itself: measures internal geometry)
    lig_rmsd_aligned, lig_superposed = superpose_and_rmsd(lig_pred_arr, lig_ref_arr)

    # 2. Global-aligned RMSD (align polymer first, then measure ligand deviation)
    # Get polymer coords for alignment
    pred_polymer_coords = load_cif_c1_coords(pred_cif)
    tmpl_polymer_coords = load_cif_c1_coords(template_cif)
    tmpl_res_names = load_cif_residue_names(template_cif)

    poly_pred = []
    poly_ref = []
    for query_chain, template_chain_id in chain_mapping.items():
        if query_chain.startswith("L"):
            continue
        offset = residue_offset.get(query_chain, 0)
        for (cid, rid), coord in tmpl_polymer_coords.items():
            if cid != template_chain_id:
                continue
            rname = tmpl_res_names.get((cid, rid), "")
            if rname not in _POLYMER_RES_NAMES:
                continue
            query_rid = rid + offset
            pred_key = (query_chain, query_rid)
            if pred_key in pred_polymer_coords:
                poly_pred.append(pred_polymer_coords[pred_key])
                poly_ref.append(coord)

    if len(poly_pred) >= 3:
        poly_pred_arr = np.array(poly_pred)
        poly_ref_arr = np.array(poly_ref)

        # Kabsch alignment on polymer
        center_pred = poly_pred_arr.mean(axis=0)
        center_ref = poly_ref_arr.mean(axis=0)
        p = poly_pred_arr - center_pred
        q = poly_ref_arr - center_ref
        H = p.T @ q
        U, S, Vt = np.linalg.svd(H)
        d = np.linalg.det(Vt.T @ U.T)
        sign_matrix = np.diag([1, 1, np.sign(d)])
        R = Vt.T @ sign_matrix @ U.T

        # Apply polymer alignment to ligand coords
        lig_global_aligned = (lig_pred_arr - center_pred) @ R.T + center_ref
        diff = lig_global_aligned - lig_ref_arr
        lig_rmsd_global = float(np.sqrt((diff**2).sum() / len(diff)))
    else:
        lig_rmsd_global = float("nan")

    # Per-atom distances (from ligand-aligned superposition)
    per_atom_dist = np.sqrt(((lig_superposed - lig_ref_arr) ** 2).sum(axis=1))
    per_atom = [{"atom": name, "distance": round(float(d), 2)} for name, d in zip(atom_labels, per_atom_dist)]

    return {
        "ligand_rmsd_aligned": round(float(lig_rmsd_aligned), 2),
        "ligand_rmsd_global": round(float(lig_rmsd_global), 2),
        "n_atoms_matched": len(lig_pred_list),
        "per_atom": per_atom,
    }


# -----------------------------------------------------------------------
# Contact satisfaction
# -----------------------------------------------------------------------


def compute_contact_satisfaction(
    pred_cif: str,
    contact_pairs: list,
    threshold: float = 12.0,
) -> dict:
    """
    Check how many input contact pairs are satisfied in the prediction.

    A contact is "satisfied" if the C1' distance between the two residues
    is below the threshold.

    Returns dict with satisfaction_rate, n_satisfied, n_total, per_contact details.
    """
    pred_coords = load_cif_c1_coords(pred_cif)

    results = []
    n_satisfied = 0
    n_total = 0
    n_unmapped = 0

    for pair in contact_pairs:
        if isinstance(pair, (list, tuple)):
            chain_i, res_i = "A", int(pair[0])
            chain_j, res_j = "A", int(pair[1])
        elif isinstance(pair, dict):
            chain_i = pair["chain_i"]
            res_i = int(pair["res_i"])
            chain_j = pair["chain_j"]
            res_j = int(pair["res_j"])
        else:
            continue

        key_i = (chain_i, res_i)
        key_j = (chain_j, res_j)

        if key_i not in pred_coords or key_j not in pred_coords:
            results.append(
                {
                    "pair": f"{chain_i}:{res_i}-{chain_j}:{res_j}",
                    "distance": None,
                    "satisfied": None,
                    "status": "unmapped",
                }
            )
            n_unmapped += 1
            continue

        dist = float(np.linalg.norm(pred_coords[key_i] - pred_coords[key_j]))
        satisfied = dist < threshold
        n_total += 1
        if satisfied:
            n_satisfied += 1

        results.append(
            {
                "pair": f"{chain_i}:{res_i}-{chain_j}:{res_j}",
                "distance": round(dist, 2),
                "satisfied": satisfied,
                "status": "ok",
            }
        )

    satisfaction_rate = n_satisfied / n_total if n_total > 0 else float("nan")

    return {
        "satisfaction_rate": round(satisfaction_rate, 3),
        "n_satisfied": n_satisfied,
        "n_total": n_total,
        "n_unmapped": n_unmapped,
        "threshold": threshold,
        "per_contact": results,
    }


# -----------------------------------------------------------------------
# Main evaluation
# -----------------------------------------------------------------------


def find_prediction_cifs(predictions_dir: str, sample_name: str) -> list[dict]:
    """Find all CIF prediction files for a given sample name."""
    pattern = os.path.join(predictions_dir, sample_name, "seed_*", "predictions", "*.cif")
    cif_files = sorted(glob(pattern))

    results = []
    for cif_path in cif_files:
        # Extract seed and sample index from filename
        basename = os.path.basename(cif_path)
        # Pattern: {name}_seed_{seed}_sample_{idx}.cif
        match = re.search(r"seed_(\d+)_sample_(\d+)\.cif$", basename)
        if match:
            results.append(
                {
                    "path": cif_path,
                    "seed": int(match.group(1)),
                    "sample_idx": int(match.group(2)),
                }
            )
    return results


def evaluate_sample(
    sample_dict: dict,
    predictions_dir: str,
    contact_threshold: float = 12.0,
) -> dict:
    """
    Evaluate all predictions for a single sample against its conditioning.

    Returns dict with sample_name, conditioning_type, and per-prediction metrics.
    """
    sample_name = sample_dict["name"]
    conditioning = sample_dict.get("conditioning", {})

    # Find prediction files
    pred_files = find_prediction_cifs(predictions_dir, sample_name)
    if not pred_files:
        logger.warning(f"No predictions found for {sample_name}")
        return {"sample_name": sample_name, "predictions": [], "error": "no predictions found"}

    has_template = "template_cif" in conditioning
    has_contacts = "contact_pairs" in conditioning and len(conditioning.get("contact_pairs", [])) > 0

    # Also load confidence JSON for each prediction
    prediction_results = []

    for pred in pred_files:
        pred_cif = pred["path"]
        result = {
            "seed": pred["seed"],
            "sample_idx": pred["sample_idx"],
            "cif_path": pred_cif,
        }

        # Load confidence
        conf_path = (
            pred_cif.replace(".cif", "").replace(
                f"_sample_{pred['sample_idx']}", f"_summary_confidence_sample_{pred['sample_idx']}"
            )
            + ".json"
        )
        if os.path.exists(conf_path):
            with open(conf_path) as f:
                conf = json.load(f)
            result["plddt"] = round(conf.get("plddt", 0), 1)
            result["ranking_score"] = round(conf.get("ranking_score", 0), 4)
            result["ptm"] = round(conf.get("ptm", 0), 4)
            result["chain_plddt"] = [round(x, 2) for x in conf.get("chain_plddt", [])]
        else:
            result["plddt"] = None
            result["ranking_score"] = None

        # Template RMSD
        if has_template:
            try:
                tmpl_result = compute_template_rmsd(
                    pred_cif=pred_cif,
                    template_cif=conditioning["template_cif"],
                    chain_mapping=conditioning.get("template_chain_mapping", {}),
                    residue_offset=conditioning.get("template_residue_offset", {}),
                    residue_map=conditioning.get("template_residue_map"),
                )
                result["template_rmsd"] = round(tmpl_result["rmsd"], 2)
                result["template_n_mapped"] = tmpl_result["n_mapped"]
                result["template_per_residue"] = tmpl_result["per_residue"]
            except Exception as e:
                logger.warning(f"Template RMSD failed for {pred_cif}: {e}")
                result["template_rmsd"] = None

        # Ligand template RMSD
        if has_template:
            # Check if there's a ligand chain mapping
            has_lig_mapping = any(k.startswith("L") for k in conditioning.get("template_chain_mapping", {}))
            if has_lig_mapping:
                try:
                    lig_result = compute_ligand_template_rmsd(
                        pred_cif=pred_cif,
                        template_cif=conditioning["template_cif"],
                        chain_mapping=conditioning.get("template_chain_mapping", {}),
                        residue_offset=conditioning.get("template_residue_offset", {}),
                    )
                    result["ligand_rmsd_aligned"] = lig_result["ligand_rmsd_aligned"]
                    result["ligand_rmsd_global"] = lig_result["ligand_rmsd_global"]
                    result["ligand_n_atoms"] = lig_result["n_atoms_matched"]
                    result["ligand_per_atom"] = lig_result["per_atom"]
                except Exception as e:
                    logger.warning(f"Ligand RMSD failed for {pred_cif}: {e}")
                    result["ligand_rmsd_aligned"] = None
                    result["ligand_rmsd_global"] = None

        # Contact satisfaction
        if has_contacts:
            try:
                contact_result = compute_contact_satisfaction(
                    pred_cif=pred_cif,
                    contact_pairs=conditioning["contact_pairs"],
                    threshold=contact_threshold,
                )
                result["contact_satisfaction"] = contact_result["satisfaction_rate"]
                result["contacts_satisfied"] = contact_result["n_satisfied"]
                result["contacts_total"] = contact_result["n_total"]
                result["contact_details"] = contact_result["per_contact"]
            except Exception as e:
                logger.warning(f"Contact eval failed for {pred_cif}: {e}")
                result["contact_satisfaction"] = None

        prediction_results.append(result)

    # Conditioning summary
    cond_type = []
    if has_template:
        cond_type.append("template")
    if has_contacts:
        cond_type.append(f"contacts({len(conditioning['contact_pairs'])})")
    if not cond_type:
        cond_type.append("unconditioned")

    return {
        "sample_name": sample_name,
        "conditioning_type": " + ".join(cond_type),
        "n_predictions": len(prediction_results),
        "predictions": prediction_results,
    }


def print_summary_table(report: list[dict]) -> None:
    """Print a human-readable summary table."""
    print()
    print("=" * 150)
    print(
        f"{'Sample':<40s} {'Cond Type':<25s} {'Seed':>4s} {'#':>2s} "
        f"{'pLDDT':>6s} {'Rank':>7s} {'TmplRMSD':>9s} "
        f"{'LigAlign':>9s} {'LigGlobal':>10s} {'ContactSat':>11s}"
    )
    print("-" * 150)

    for sample in report:
        name = sample["sample_name"]
        cond = sample["conditioning_type"]
        for pred in sample["predictions"]:
            seed = pred["seed"]
            idx = pred["sample_idx"]
            plddt = f"{pred['plddt']:.1f}" if pred.get("plddt") is not None else "N/A"
            rank = f"{pred['ranking_score']:.4f}" if pred.get("ranking_score") is not None else "N/A"
            tmpl = f"{pred['template_rmsd']:.2f}A" if pred.get("template_rmsd") is not None else "-"
            lig_a = f"{pred['ligand_rmsd_aligned']:.2f}A" if pred.get("ligand_rmsd_aligned") is not None else "-"
            lig_g = f"{pred['ligand_rmsd_global']:.2f}A" if pred.get("ligand_rmsd_global") is not None else "-"
            contact = f"{pred['contact_satisfaction']:.1%}" if pred.get("contact_satisfaction") is not None else "-"

            print(
                f"{name:<40s} {cond:<25s} {seed:>4d} {idx:>2d} "
                f"{plddt:>6s} {rank:>7s} {tmpl:>9s} "
                f"{lig_a:>9s} {lig_g:>10s} {contact:>11s}"
            )

    print("=" * 150)
    print()


def main():
    parser = argparse.ArgumentParser(description="Evaluate constraint satisfaction in Nucleo predictions")
    parser.add_argument("--input_json", required=True, help="Inference JSON with conditioning blocks")
    parser.add_argument("--predictions_dir", required=True, help="Directory containing prediction outputs")
    parser.add_argument(
        "--output_report",
        default=None,
        help="Output JSON report path (default: predictions_dir/constraint_report.json)",
    )
    parser.add_argument(
        "--contact_threshold", type=float, default=12.0, help="Distance threshold for contact satisfaction (A)"
    )
    parser.add_argument("--compact", action="store_true", help="Omit per-residue/per-contact details from report")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    with open(args.input_json) as f:
        samples = json.load(f)

    report = []
    for sample in samples:
        logger.info(f"Evaluating {sample['name']}...")
        result = evaluate_sample(
            sample_dict=sample,
            predictions_dir=args.predictions_dir,
            contact_threshold=args.contact_threshold,
        )
        report.append(result)

    # Print summary
    print_summary_table(report)

    # Optionally strip verbose details for compact mode
    if args.compact:
        for sample in report:
            for pred in sample["predictions"]:
                pred.pop("template_per_residue", None)
                pred.pop("contact_details", None)
                pred.pop("cif_path", None)

    # Save report
    output_path = args.output_report or os.path.join(args.predictions_dir, "constraint_report.json")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Report saved to {output_path}")


if __name__ == "__main__":
    main()
