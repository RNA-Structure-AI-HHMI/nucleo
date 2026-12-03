"""RRE-basin analysis: pairwise C1' RMSD over residues 31-150 for three
top-5 bundles:
  (1) current BASE bundle (frozen — for reference only)
  (2) current AI_HHMI_SRV bundle (to be replaced)
  (3) candidate top-5 after rank-4 swap (proposed new AI_HHMI_SRV / AI_HHMI)

Output: prints three RRE-RMSD matrices + a unified 15×15 cross-bundle matrix
+ a TSV.
"""
from __future__ import annotations
import csv
from pathlib import Path

import numpy as np

PROJ = Path("$NUCLEO_REPO/projects/CAMPAIGN")
RRE = list(range(31, 151))   # 120 nt RRE insert positions (1-indexed)

# Bundle 1: current BASE (frozen). OpenMM-relaxed.
BASE = {
    f"rank{i}": PROJ / "submissions/fleet0424/strategy_1_one_per_ckpt_plddt/R2341/openmm" / f"rank_0{i}_pdb.openmm.full.pdb"
    for i in range(1, 6)
}

# Bundle 2: current AI_HHMI_SRV (to be replaced). OpenMM-relaxed.
# Note: rank 5 of AHS_SRV is BASE rank 3's OpenMM (per the substitution noted
# in PROVENANCE.md). So bundle2.rank5 ≈ bundle1.rank3.
AHS_SRV = {
    f"rank{i}": PROJ / "submissions/fleet0424_msa_both/strategy_S1cap_combined_plddt/R2341/openmm" / f"rank_0{i}_pdb.openmm.full.pdb"
    for i in range(1, 6)
}

# Bundle 3: candidate top-5 with rank-4 swap. RAW (not OpenMM-yet).
CAND = {
    "rank1": PROJ / "submissions/candidate_top5_4fresh_swap/rank_01.pdb",
    "rank2": PROJ / "submissions/candidate_top5_4fresh_swap/rank_02.pdb",
    "rank3": PROJ / "submissions/candidate_top5_4fresh_swap/rank_03.pdb",
    "rank4": PROJ / "submissions/candidate_top5_4fresh_swap/rank_04.pdb",
    "rank5": PROJ / "submissions/candidate_top5_4fresh_swap/rank_05.pdb",
}


def parse_c1prime(pdb_path: Path, chain: str = "A") -> dict[int, np.ndarray]:
    out = {}
    for line in pdb_path.open():
        if not line.startswith("ATOM"):
            continue
        # Some shipped PDBs use chain "0" or numeric chain ids; accept '*' to skip filter
        if line[21] != chain and chain != "*":
            continue
        if line[12:16].strip() != "C1'":
            continue
        resid = int(line[22:26])
        out[resid] = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return out


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    Pc = P - P.mean(axis=0); Qc = Q - Q.mean(axis=0)
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return float(np.sqrt(np.mean(np.sum((Pc @ R.T - Qc) ** 2, axis=1))))


def load_bundle(name: str, paths: dict[str, Path]) -> dict[str, dict[int, np.ndarray]]:
    out = {}
    for label, p in paths.items():
        # Try chain 'A' first, then '0' (some OpenMM-relaxed PDBs use numeric chain id)
        coords = parse_c1prime(p, "A")
        if not coords:
            coords = parse_c1prime(p, "0")
        if not coords:
            coords = parse_c1prime(p, "*")
        if not coords:
            raise SystemExit(f"No C1' atoms parsed from {p}")
        out[f"{name}_{label}"] = coords
    return out


def matrix(labels: list[str], coords: dict[str, dict[int, np.ndarray]]) -> np.ndarray:
    n = len(labels)
    M = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j: continue
            ci, cj = coords[labels[i]], coords[labels[j]]
            common = [r for r in RRE if r in ci and r in cj]
            P = np.stack([ci[r] for r in common])
            Q = np.stack([cj[r] for r in common])
            M[i, j] = kabsch_rmsd(P, Q)
    return M


def print_matrix(name: str, labels: list[str], M: np.ndarray) -> None:
    print(f"\n=== {name} — RRE-only C1' RMSD (Å, residues 31-150, 120 nt) ===")
    label_short = [l.split("_", 1)[-1] for l in labels]
    print(f"{'':>20} " + ' '.join(f"{s:>6}" for s in label_short))
    for i, li in enumerate(labels):
        row = f"{li:>20} " + ' '.join(f"{M[i,j]:>6.2f}" for j in range(len(labels)))
        print(row)
    # Distinct-basin summary: count pairs with RMSD < 10 Å (same basin)
    same_basin_pairs = []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            if M[i, j] < 10:
                same_basin_pairs.append((labels[i], labels[j], M[i, j]))
    n_basins = len(labels) - len(same_basin_pairs)  # rough estimate
    print(f"  pairs with RMSD < 10 Å (same basin): {len(same_basin_pairs)}")
    for a, b, r in same_basin_pairs:
        print(f"    {a} ↔ {b}: {r:.2f} Å")


def main() -> int:
    coords = {}
    coords.update(load_bundle("BASE", BASE))
    coords.update(load_bundle("AHS_SRV", AHS_SRV))
    coords.update(load_bundle("CAND", CAND))

    base_labels = [f"BASE_rank{i}" for i in range(1, 6)]
    ahs_labels  = [f"AHS_SRV_rank{i}" for i in range(1, 6)]
    cand_labels = [f"CAND_rank{i}" for i in range(1, 6)]

    M_base = matrix(base_labels, coords)
    M_ahs  = matrix(ahs_labels, coords)
    M_cand = matrix(cand_labels, coords)

    print_matrix("Bundle 1: current BASE (FROZEN)", base_labels, M_base)
    print_matrix("Bundle 2: current AI_HHMI_SRV (to be REPLACED)", ahs_labels, M_ahs)
    print_matrix("Bundle 3: candidate top-5 after rank-4 swap (proposed new AHS / AHS_SRV)",
                 cand_labels, M_cand)

    # Cross-bundle 15×15 matrix to see basin overlap between bundles
    all_labels = base_labels + ahs_labels + cand_labels
    M_all = matrix(all_labels, coords)

    # Save full 15×15 to TSV
    out_tsv = PROJ / "output" / "rre_basin_matrix_15x15.tsv"
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    with out_tsv.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow([""] + all_labels)
        for i, li in enumerate(all_labels):
            w.writerow([li] + [f"{M_all[i,j]:.3f}" for j in range(len(all_labels))])
    print(f"\nwrote full 15×15 -> {out_tsv}")

    # Print cross-bundle BASE↔AHS_SRV (5×5) and CAND↔AHS_SRV (5×5)
    print(f"\n=== CROSS: BASE vs AHS_SRV (which AHS_SRV ranks overlap BASE basins) ===")
    print(f"{'':>15} " + ' '.join(f"AHS{r}" for r in range(1, 6)))
    for i in range(5):
        row = f"{base_labels[i]:>15} " + ' '.join(f"{M_all[i, j+5]:>5.2f}" for j in range(5))
        print(row)

    print(f"\n=== CROSS: CAND vs AHS_SRV (overlap between proposed top-5 and current AHS_SRV) ===")
    print(f"{'':>15} " + ' '.join(f"AHS{r}" for r in range(1, 6)))
    for i in range(5):
        row = f"{cand_labels[i]:>15} " + ' '.join(f"{M_all[i+10, j+5]:>5.2f}" for j in range(5))
        print(row)

    print(f"\n=== CROSS: BASE vs CAND (how the proposed CAND complements frozen BASE) ===")
    print(f"{'':>15} " + ' '.join(f"CAND{r}" for r in range(1, 6)))
    for i in range(5):
        row = f"{base_labels[i]:>15} " + ' '.join(f"{M_all[i, j+10]:>5.2f}" for j in range(5))
        print(row)

    # Combined basin count for the joint BASE + CAND (10 ranks total) submission
    print("\n=== Joint BASE+CAND diversity (10-rank union) ===")
    joint_labels = base_labels + cand_labels
    joint_idx = list(range(5)) + list(range(10, 15))
    same = []
    for ai, gi in enumerate(joint_idx):
        for bi, gj in enumerate(joint_idx):
            if bi <= ai: continue
            if M_all[gi, gj] < 10:
                same.append((joint_labels[ai], joint_labels[bi], M_all[gi, gj]))
    print(f"  pairs with RMSD < 10 Å (same basin) across BASE + CAND: {len(same)}")
    for a, b, r in same:
        print(f"    {a} ↔ {b}: {r:.2f} Å")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
