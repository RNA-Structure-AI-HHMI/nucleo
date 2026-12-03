"""Build conditioned alternative-pose generation arms for the pose-hedge redesign.

Clones the single-stage cond_b input (RBD 2VPF atom-template + HBD 1VGH token-template
+ full A2R1 assembly, all PINNED) and changes ONLY the contact_pairs, so the protein
fold / HBD placement / scaffold are held fixed and only the aptamer<->HBD interface
REGISTER varies. This removes the 'unconditioned model is just bad' confound: the only
thing not imposed is the contested pose.

Arms (basic patch on each protein chain = R123/R124/K125/H126; crosslink Cys = 137;
aptamer display loops carry the crosslink U at C:67 / C:204):
  epitope_d    pose-D: loop -> basic patch (R123/K125), U left free (no Cys137)
  epitope_b    pose-B: loop -> basic patch + SOFT U-near-Cys137 (w=0.3, near not stacked)
  shifted_reg  pose-C: register shifted +2 so a NEIGHBOR nt (69/206) contacts Cys137
  contact_free diversity feeder: contacts removed entirely (scaffold still pinned)
"""
from __future__ import annotations
import copy, json, os

SRC = "$NUCLEO_REPO/projects/CAMPAIGN/fleet_inputs/M1377_cond_b/bare_input.json"
OUT = "$NUCLEO_REPO/projects/CAMPAIGN/strategy_posehedge/fleet_inputs"

# loop residues flanking the crosslink U on each arm (within display windows 57-79 / 194-216)
ARMS = {"arm1": {"prot": "A", "loop_lo": 65, "u": 67, "loop_hi": 69},
        "arm2": {"prot": "B", "loop_lo": 202, "u": 204, "loop_hi": 206}}


def c(ci, ri, cj, rj, w=1.0):
    return {"chain_i": ci, "res_i": ri, "chain_j": cj, "res_j": rj, "weight": w}


def patch_contacts(soft_cys=None):
    """loop -> basic patch (R123 + K125), optional soft U<->Cys137 at weight soft_cys."""
    out = []
    for a in ARMS.values():
        p = a["prot"]
        out += [c("C", a["loop_lo"], p, 123), c("C", a["loop_hi"], p, 125)]
        if soft_cys is not None:
            out.append(c("C", a["u"], p, 137, soft_cys))
    return out


def shifted_contacts():
    """neighbor nt (loop_hi) contacts Cys137 instead of the labeled crosslink U."""
    return [c("C", a["loop_hi"], a["prot"], 137) for a in ARMS.values()]


ARM_CONTACTS = {
    "epitope_d":    patch_contacts(soft_cys=None),
    "epitope_b":    patch_contacts(soft_cys=0.3),
    "shifted_reg":  shifted_contacts(),
    "contact_free": [],
}


def main():
    base = json.load(open(SRC))
    for arm, contacts in ARM_CONTACTS.items():
        j = copy.deepcopy(base)
        e = j[0]
        e["name"] = f"M1377_{arm}"
        e["conditioning"]["contact_pairs"] = contacts
        d = os.path.join(OUT, f"M1377_{arm}")
        os.makedirs(d, exist_ok=True)
        json.dump(j, open(os.path.join(d, "bare_input.json"), "w"), indent=2)
        print(f"{arm:14s} -> {len(contacts)} contacts: "
              + ", ".join(f'{p["chain_i"]}{p["res_i"]}-{p["chain_j"]}{p["res_j"]}'
                          f'@{p["weight"]}' for p in contacts) or "(none)")


if __name__ == "__main__":
    main()
