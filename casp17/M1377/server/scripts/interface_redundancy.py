"""Interface-only redundancy among M1377 picks (vs global complex TM).

Global TM is dominated by the 276-nt scaffold; what matters for scoring/biology is
the aptamer-arm <-> HBD binding interface. Two metrics, per pair of structures:

  1. CONTACT JACCARD — set of (aptamer_nt, chain, HBD_res) heavy-atom contacts < 5 A
     (arm1 nt57-79 <-> chain-A HBD 111-165; arm2 nt194-216 <-> chain-B HBD). Jaccard
     of the two structures' contact sets. 1 = identical interface contacts, 0 = disjoint.
  2. IFACE-POSE RMSD — superpose the two structures on the HBD chain (CA of res 111-165),
     then RMSD of the aptamer arm C1' atoms in that frame = how differently the arm is
     docked onto the HBD. Mean over the two arms. Low = same binding pose.

Args = list of pdb paths (chains A,B protein; C RNA). Needs gemmi + numpy.
"""
from __future__ import annotations
import sys, itertools
import numpy as np
import gemmi

ARM1, ARM2 = (57, 79), (194, 216)
HBD = (111, 165)
CUT = 5.0


def load(pdb):
    m = gemmi.read_structure(pdb)[0]
    heavy = {}   # (chain,res) -> list[xyz]
    ca = {}      # (chain,res) -> CA xyz
    c1 = {}      # rna res -> C1' xyz
    for ch in m:
        p = bool(gemmi.find_tabulated_residue(ch[0].name) and gemmi.find_tabulated_residue(ch[0].name).is_amino_acid())
        for r in ch:
            xs = [np.array([a.pos.x, a.pos.y, a.pos.z]) for a in r if not a.element.is_hydrogen]
            heavy[(ch.name, r.seqid.num)] = xs
            if p:
                for a in r:
                    if a.name == "CA":
                        ca[(ch.name, r.seqid.num)] = np.array([a.pos.x, a.pos.y, a.pos.z])
            else:
                for a in r:
                    if a.name == "C1'":
                        c1[r.seqid.num] = np.array([a.pos.x, a.pos.y, a.pos.z])
    return heavy, ca, c1


def contacts(heavy):
    """set of (nt, chain, res) interface contacts < CUT."""
    s = set()
    for (arm, pch) in [(ARM1, "A"), (ARM2, "B")]:
        for nt in range(arm[0], arm[1] + 1):
            rna = heavy.get(("C", nt))
            if not rna:
                continue
            A = np.array(rna)
            for res in range(HBD[0], HBD[1] + 1):
                pr = heavy.get((pch, res))
                if not pr:
                    continue
                B = np.array(pr)
                if np.linalg.norm(A[:, None] - B[None], axis=-1).min() < CUT:
                    s.add((nt, pch, res))
    return s


def kabsch(P, Q):
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    U, S, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, Q.mean(0) - R @ P.mean(0)


def iface_rmsd(a, b):
    """superpose b->a on each HBD chain, RMSD of that arm's C1'. Mean over arms."""
    (ha, caa, c1a) = a
    (hb, cab, c1b) = b
    rmsds = []
    for (arm, pch) in [(ARM1, "A"), (ARM2, "B")]:
        common = [r for r in range(HBD[0], HBD[1] + 1) if (pch, r) in caa and (pch, r) in cab]
        if len(common) < 4:
            continue
        P = np.array([cab[(pch, r)] for r in common])  # b
        Q = np.array([caa[(pch, r)] for r in common])  # a
        R, t = kabsch(P, Q)
        arm_nts = [nt for nt in range(arm[0], arm[1] + 1) if nt in c1a and nt in c1b]
        if not arm_nts:
            continue
        pb = np.array([c1b[nt] for nt in arm_nts])
        pa = np.array([c1a[nt] for nt in arm_nts])
        mapped = (R @ pb.T).T + t
        rmsds.append(float(np.sqrt(((mapped - pa) ** 2).sum(1).mean())))
    return float(np.mean(rmsds)) if rmsds else float("nan")


def main():
    import re
    pdbs = sys.argv[1:]
    def lab(p):
        m = re.search(r"_(a|b)(?:_msa)?_seed_(\d+)_sample_(\d+)", p)
        if m:
            msa = "1" if "_msa_seed" in p else "0"
            return f"{m.group(1)}{msa}_{m.group(2)}.{m.group(3)}"
        return p.split("/")[-1][:12]
    labels = [lab(p) for p in pdbs]
    data = [load(p) for p in pdbs]
    csets = [contacts(d[0]) for d in data]
    n = len(pdbs)
    print("contact-set sizes:", {labels[i]: len(csets[i]) for i in range(n)})
    print("\n=== CONTACT JACCARD (1 = identical interface contacts) ===")
    print("        " + "".join(f"{labels[j][:8]:>9s}" for j in range(n)))
    for i in range(n):
        row = []
        for j in range(n):
            u = csets[i] | csets[j]
            row.append(len(csets[i] & csets[j]) / len(u) if u else 1.0)
        print(f"{labels[i][:8]:8s}" + "".join(f"{v:9.2f}" for v in row))
    print("\n=== IFACE-POSE RMSD (A; arm C1' after HBD superpose; low = same binding pose) ===")
    print("        " + "".join(f"{labels[j][:8]:>9s}" for j in range(n)))
    for i in range(n):
        row = []
        for j in range(n):
            row.append(0.0 if i == j else iface_rmsd(data[i], data[j]))
        print(f"{labels[i][:8]:8s}" + "".join(f"{v:9.1f}" for v in row))


if __name__ == "__main__":
    main()
