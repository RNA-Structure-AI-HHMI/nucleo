#!/usr/bin/env python3
"""Split the 10-cell re0512_msa_both fleet spec into per-cell single-ckpt specs, keeping only the
cells useful for the A2445 ENSEMBLE (scaffold must be correct in every model):

  KEEP (7):
    templated (scaffold guaranteed by 9C6I, + wobble backbone): A2/A4 x msaon/msaoff  (4)
    untemplated MSA-on (diversity arms, scaffold has a chance from deep intron MSA): A1_msaon,
      A3_msaon, A3_wildcard_msaon  (3)
  DROP (3): untemplated MSA-OFF (A1/A3/A3wild msaoff) -> would misfold the 456-nt scaffold with
    neither template nor MSA.

Writes fleet_specs_a2445/<cell_id>.yaml (one ckpt each). Run each as its own GPU job.
"""
import os, copy, yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
SRC = os.path.join(PROJ, "..", "..", "fleet_specs", "calibrated_20260424_re0512_msa_both.yaml")
OUT = os.path.join(PROJ, "fleet_specs_a2445")

KEEP = {
    "A2_complex_tpl_msaon", "A2_complex_tpl_msaoff",
    "A4_rnaonly_tpl_msaon", "A4_rnaonly_tpl_msaoff",
    "A1_complex_no_tpl_msaon",
    "A3_rnaonly_no_tpl_msaon",
    "A3_rnaonly_no_tpl_wildcard_msaon",
}


def main():
    os.makedirs(OUT, exist_ok=True)
    spec = yaml.safe_load(open(SRC))
    ckpts = spec["checkpoints"]
    kept = []
    for c in ckpts:
        if c["id"] not in KEEP:
            continue
        one = copy.deepcopy(spec)
        one["name"] = f"a2445_{c['id']}"
        one["checkpoints"] = [c]
        path = os.path.join(OUT, f"{c['id']}.yaml")
        yaml.safe_dump(one, open(path, "w"), sort_keys=False)
        kept.append(c["id"])
        print("wrote", path, "(use_msa=%s use_template=%s rnaonly=%s)" %
              (c.get("use_msa"), c.get("use_template"), c.get("rnaonly")))
    print("\nKEPT %d cells:" % len(kept))
    for k in kept:
        print("  ", k)
    missing = KEEP - set(kept)
    if missing:
        raise SystemExit("MISSING expected cells: %s" % missing)


if __name__ == "__main__":
    main()
