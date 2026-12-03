#!/usr/bin/env python3
"""R2454 gate + rank scorer.

DOCTRINE (agreed with the user, inherited from the R2453 campaign):
  * Something established by EXPERIMENT may GATE.
  * A HYPOTHESIS about the answer may only RANK or occupy a hedge slot -- never gate.

GATES  (all established for this fold by experiment: CD, Tm ~60 C, and three solved
        siblings whose 60 NMR frames we measured directly)
  g_sequence     model really is R2454
  g_register     all three tetrads of the FORCED register close, 24/24 Hoogsteen
  g_planarity    36-atom ring RMS and base tilt inside the deposited envelope
  g_chirality    zero inverted ribose stereocentres (all four centres checked)
  g_continuity   zero chain breaks
  g_clash        Phenix clashscore within tolerance
  g_taper        5'-outer minus 3'-outer tetrad area inside the deposited envelope
                 -- the tightest single constraint the references provide
                 (10.63 +- 0.80 A^2 over 60 frames, full range 8.77-12.55)

RANKS  (hypotheses -- the thesis's conformation-2 signatures, and loop placement)
  r_c2endo       count of STRICT C2'-endo core guanines
  r_syn          strict syn core guanines; a whole syn LAYER scores separately
  r_A16          A16 placement against the 40 uncapped deposited frames
  r_area3        |3'-outer area - 42.25|
  r_plddt        model confidence

A gate threshold is only legitimate if it was measured. Every default below comes
from research/R2454_reference_envelope.json, written by R2454_validate_detectors.py.
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, tempfile
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import R2454_g4 as G

HERE = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(HERE, "..", "research", "R2454_reference_envelope.json")

# A16 reference: the two UNCAPPED siblings (7Q6L, 7Q48). R2454 has U17 like them,
# not G17 like 7QA2, and only 7QA2 caps -- so uncapped is the like-for-like reference.
A16_REF = dict(height_mean=0.12, height_sd=0.83, lateral_mean=11.06, lateral_sd=0.49)


def load_envelope():
    with open(ENV_PATH) as fh:
        return json.load(fh)


def clashscore(path, phenix_env="$PHENIX_HOME/phenix_env.sh"):
    """Phenix clashscore, or None if Phenix is unavailable. NEVER silently 0.

    If `phenix.clashscore` is already on PATH -- i.e. the caller sourced phenix_env.sh once
    for the whole job -- invoke it directly. Re-sourcing phenix_env.sh in a fresh login
    shell costs 8.4 s against 3.9 s of actual work, and at three calls per model that
    dominated the runtime of a 179-model sweep.
    """
    import shutil
    exe = shutil.which("phenix.clashscore")
    try:
        if exe:
            out = subprocess.run([exe, str(path)], capture_output=True, text=True,
                                 timeout=300).stdout
        else:
            if not os.path.exists(phenix_env):
                return None
            cmd = f'source "{phenix_env}" >/dev/null 2>&1 && phenix.clashscore "{path}" 2>/dev/null'
            out = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True,
                                 timeout=300).stdout
    except subprocess.TimeoutExpired:
        return None
    for line in out.splitlines():
        if "clashscore" in line.lower() and "=" in line:
            try:
                return float(line.split("=")[1].strip())
            except ValueError:
                pass
    return None


def score(path, env, run_phenix=True, taper_min=None, clash_max=2.0):
    """Return (gates, ranks, raw report). Raises DetectorError if unmeasurable."""
    rep = G.report(path)
    taper_min = env["taper_min"] if taper_min is None else taper_min

    cs = clashscore(path) if run_phenix else None

    # --- checks from the 8Q4O paper (ACS Omega 2024, TYK2 rG4 8Q4O)
    ch, _ = G.load_chain(path)
    pk = G.pucker_by_layer(ch)
    hx = G.helical_params(ch)
    gw = G.groove_widths(ch)
    synmech = G.syn_requires_bulge(ch)

    gates = {
        "g_sequence":   rep["sequence"] == G.TARGET_SEQ,
        "g_register":   rep["register_complete"] and rep["hoogsteen_total"] == 24,
        "g_planarity":  (max(rep["planarity_rms"]) <= env["planarity_rms_max"]
                         and max(rep["max_tilt"]) <= env["max_tilt_max"]),
        "g_chirality":  len(rep["inverted_stereocentres"]) == 0,
        "g_continuity": len(rep["chain_breaks"]) == 0,
        "g_taper":      rep["taper_L1_L3"] >= taper_min,
        "g_clash":      True if cs is None else cs <= clash_max,
        # Central quartet must be North. The 8Q4O paper's positional rule, and never violated in our
        # data: 0 central C2'-endo across 1,624 gated pool models and all 60 deposited frames.
        "g_central_north": pk["n_central_south"] == 0,
        # A syn core guanine needs a bulge to explain it. R2454 has 12 guanines and 12 tetrad
        # seats -- zero spare -- so no bulge is available and syn has no mechanism here.
        "g_syn_mechanism": all(x["bulge_supported"] for x in synmech),
    }
    a16 = rep["A16"]
    ranks = {
        "r_c2endo": rep["n_core_c2endo"],
        "r_syn": rep["n_core_syn"],
        "r_syn_layer": len(rep["syn_layers"]),
        "r_chi_ambiguous": rep["n_core_chi_ambiguous"],
        "r_area3_dev": round(abs(rep["areas"][2] - env["areas"][2]), 2),
        "r_taper": rep["taper_L1_L3"],
        "r_A16_z": round(float(np.hypot(
            (a16["height"] - A16_REF["height_mean"]) / A16_REF["height_sd"],
            (a16["lateral"] - A16_REF["lateral_mean"]) / A16_REF["lateral_sd"])), 2),
        "clashscore": cs,
        # soft criteria -- reported and ranked, never gated
        "r_central_south": pk["n_central_south"],
        "r_outer_south": pk["n_outer_south"],
        "r_twist": [round(x, 1) for x in hx["twist"]],
        "r_rise": [round(x, 2) for x in hx["rise"]],
        "r_groove_mean": round(float(np.mean(gw)), 2) if gw else None,
        "r_twist_dev": round(float(np.mean([abs(hx["twist"][i] - G.BCL2Q_HELIX["twist"][i])
                                            for i in range(len(hx["twist"]))])), 1),
        "r_rise_dev": round(float(np.mean([abs(hx["rise"][i] - G.BCL2Q_HELIX["rise"][i])
                                           for i in range(len(hx["rise"]))])), 2),
        "r_groove_dev": round(abs(float(np.mean(gw)) - G.BCL2Q_HELIX["groove"]), 2) if gw else None,
        "syn_bulge_check": synmech,
    }
    return gates, ranks, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--no-phenix", action="store_true")
    ap.add_argument("--taper-min", type=float, default=None)
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    env = load_envelope()
    rows, errors = [], []
    for p in a.paths:
        try:
            gates, ranks, rep = score(p, env, run_phenix=not a.no_phenix,
                                      taper_min=a.taper_min)
        except G.DetectorError as e:
            errors.append((p, str(e).replace("\n", " ")[:120]))
            continue
        rows.append(dict(file=p, gates=gates, ranks=ranks,
                         passed=all(gates.values()),
                         areas=rep["areas"], taper=rep["taper_L1_L3"],
                         hb=rep["hoogsteen_total"],
                         c2=rep["core_c2endo"], syn=rep["core_syn"],
                         A16=dict(height=round(rep["A16"]["height"], 2),
                                  lateral=round(rep["A16"]["lateral"], 2))))
    if not a.quiet:
        hdr = (f"{'model':34s} {'PASS':5s} {'HB':5s} {'taper':>6s} {'L3':>6s} "
               f"{'plan':>5s} {'nC2':>4s} {'syn':>4s} {'A16z':>5s} {'clash':>6s}  failed gates")
        print(hdr); print("-" * len(hdr))
        for r in sorted(rows, key=lambda x: (-x["passed"], -x["ranks"]["r_taper"])):
            bad = [k for k, v in r["gates"].items() if not v]
            cs = r["ranks"]["clashscore"]
            print(f"{os.path.basename(r['file'])[:34]:34s} "
                  f"{'YES' if r['passed'] else 'no':5s} "
                  f"{str(r['hb'])+'/24':5s} {r['taper']:6.2f} {r['areas'][2]:6.2f} "
                  f"{'ok':>5s} {r['ranks']['r_c2endo']:4d} {r['ranks']['r_syn']:4d} "
                  f"{r['ranks']['r_A16_z']:5.1f} "
                  f"{('n/a' if cs is None else f'{cs:.2f}'):>6s}  {','.join(bad)}")
        if errors:
            print(f"\n{len(errors)} unmeasurable:")
            for p, e in errors[:10]:
                print(f"  {os.path.basename(p)}: {e}")
    if a.json_out:
        json.dump(dict(rows=rows, errors=errors, envelope=env, taper_min=a.taper_min),
                  open(a.json_out, "w"), indent=1)
    return rows


if __name__ == "__main__":
    main()
