#!/usr/bin/env python3
"""measure_ext: verify_v10.measure plus the G16-disposition fields v11 needs."""
from __future__ import annotations
import sys
from pathlib import Path
import gemmi

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "scripts"))
from g4_metrics import chi_and_pucker          # noqa: E402
from audit_bundle import REGISTERS             # noqa: E402
from verify_v10 import measure                 # noqa: E402
from scan_conf2b import g16_disp               # noqa: E402


def measure_ext(f):
    m = measure(f)
    st = gemmi.read_structure(str(f)); st.setup_entities(); ch = st[0][0]
    tets = REGISTERS[m["reg"]]
    m["g16_core"] = 16 in m["core"]
    if m["g16_core"]:
        m["g16_h"] = m["g16_lat"] = None
    else:
        h, lat = g16_disp(ch, tets)
        m["g16_h"], m["g16_lat"] = round(h, 2), round(lat, 2)
    c = chi_and_pucker(ch[15])[0]
    m["chi16"] = round(c, 1) if c is not None else None
    m["res1"] = [a.name.strip() for a in ch[0]]
    m["has_5p"] = {"P", "OP1", "OP2"} <= set(m["res1"])
    return m
