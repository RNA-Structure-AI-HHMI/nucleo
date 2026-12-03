#!/usr/bin/env python3
"""Verified corrected target->reference residue correspondence for the R2350-R2353 TLR targets.

Supersedes the +2-shifted first-strand map in the 06-02 campaign's graft_tlr.py (`rec`) and
score_pool.py (`rmap`). See RMAP_BUG_ANALYSIS.md.

Verification status (base-matching slide; R2350 also cross-checked by the SWM-direct Bio.Align aligner):
  R2350: VERIFIED clean (first strand +2 -> 7/7 base match; loop + strand2 already correct).
  R2351: VERIFIED clean (first strand +2 -> 6/6 base match; loop + strand2 already correct).
  R2352: PARTIAL  (first strand +2 fixes 5/7; residues 208,209 still mismatch -> receptor BULGE,
                   needs a gapped/structural (DSSR) alignment; do NOT use a naive offset).
  R2353: PARTIAL  (first strand +2 fixes 5/7; residues 213,214 still mismatch -> receptor BULGE,
                   needs a gapped/structural (DSSR) alignment; do NOT use a naive offset).
"""

# target_residue -> reference_residue (reference = CFG[t]["ref"], chain CFG[t]["ref_chain"])
CORRECTED_RMAP = {
    "R2350": {  # ref: watkins_swm/c7.2_model1.pdb chain A — VERIFIED
        129: 150, 130: 151, 131: 152, 132: 153,                                  # loop (unchanged)
        203: 224, 204: 225, 205: 226, 206: 227, 207: 228, 208: 229, 209: 230,    # strand1 (+2, was ->222..)
        227: 247, 228: 248, 229: 249, 230: 250, 231: 251,                        # strand2 (unchanged)
    },
    "R2351": {  # ref: watkins_swm/R1_model1.pdb chain A — VERIFIED
        129: 150, 130: 151, 131: 152, 132: 153,                                  # loop
        203: 224, 204: 225, 205: 226, 206: 227, 207: 228, 208: 229,              # strand1 (+2, was ->222..)
        226: 247, 227: 248, 228: 249, 229: 250, 230: 251, 231: 252,              # strand2 (unchanged)
    },
    # R2352 / R2353 intentionally omitted: their first strand has a receptor bulge that a uniform shift
    # does not resolve. Build via DSSR base-pairing of the reference, verified per-residue, before use.
}

VERIFIED = {"R2350", "R2351"}
NEEDS_STRUCTURAL_ALIGNMENT = {"R2352", "R2353"}  # receptor bulge — see RMAP_BUG_ANALYSIS.md §5
