#!/usr/bin/env python3
"""Fetch a protein MSA for METTL16 from the public ColabFold MSA server.

Why this exists: Nucleo's fleet has no protein-MSA step, so protein chains fold
single-sequence -- and the M1435 probe showed that leaves METTL16 at MTD TM ~0.55 /
KA-1 TM ~0.35. The usual fix is a token-3D fold-pin, but for M1435 the template
budget is needed for the RNA triplex (which is inter-chain and therefore requires
`template_unified_slot: true`, which would co-slot the protein and imply a docking
pose). An MSA gives the protein its prior through a different channel, leaving the
template free for the RNA.

`make_msa_feature` reads a protein MSA from an `unpairedMsaPath` key on the
proteinChain entry (nucleo/data/msa/msa_featurizer.py); the fleet harness
preserves that key. There is just no auto-discovery.

Usage:
    python3 fetch_protein_msa.py --out MSA/M1435_A_protein.a3m
"""
from __future__ import annotations

import argparse
import random
import re
import tarfile
import time
from io import BytesIO
from pathlib import Path

import requests

HOST = "https://api.colabfold.com"
SEQ = ("MALSKSMHARNRYKDKPPDFAYLASKYPDFKQHVQINLNGRVSLNFKDPEAVRALTCTLLREDFGLSIDIPLERLIPTVP"
       "LRLNYIHWVEDLIGHQDSDKSTLRRGIDIGTGASCIYPLLGATLNGWYFLATEVDDMCFNYAKKNVEQNNLSDLIKVVKV"
       "PQKTLLMDALKEESEIIYDFCMCNPPFFANQLEAKGVNSRNPRRPPPSSVNTGGITEIMAEGGELEFVKRIIHDSLQLKK"
       "RLRWYSCMLGKKCSLAPLKEELRIQGVPKVTYTEFCQGRTMRWALAWSFYDDVTVPSPPSKRRKLEKPRKPITFVVLASV"
       "MKELSLKASPLRSETAEGIVVVTTWIEKILTDLKVQHKRVPCGKEEVSLFLTAIENSWIHLRRKKRERVRQLREVPRAPE"
       "DVIQALEEKKPTPKESGNSQELARGPQERTPCGPALREGEAAAVEGPCPSQESLSQEENPEPTEDERSEEKGGVEVLESC"
       "QGSSNGAQDQEASEQFGSPVAERGKRLPGVAGQYLFKCLINVKKEVDDALVEMHWVEGQNRDLMNQLCTYIRNQIFRLVA"
       "VN")


def submit(seq: str, mode: str = "env") -> str:
    while True:
        r = requests.post(f"{HOST}/ticket/msa", data={"q": f">101\n{seq}\n", "mode": mode},
                          timeout=60)
        try:
            j = r.json()
        except Exception:
            raise SystemExit(f"non-JSON from server ({r.status_code}): {r.text[:300]}")
        if j.get("status") == "RATELIMIT":
            time.sleep(5 + random.random() * 5)
            continue
        if j.get("status") in ("PENDING", "RUNNING", "COMPLETE"):
            return j["id"]
        raise SystemExit(f"submit failed: {j}")


def wait(tid: str, timeout_s: int = 3600) -> None:
    t0 = time.time()
    last = ""
    while time.time() - t0 < timeout_s:
        j = requests.get(f"{HOST}/ticket/{tid}", timeout=60).json()
        s = j.get("status")
        if s != last:
            print(f"  [{int(time.time()-t0):5d}s] status={s}")
            last = s
        if s == "COMPLETE":
            return
        if s == "ERROR":
            raise SystemExit(f"server ERROR on ticket {tid}")
        time.sleep(8)
    raise SystemExit("timed out")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", default="env", choices=["env", "all", "nofilter"])
    args = ap.parse_args()

    print(f"submitting {len(SEQ)} aa to {HOST} (mode={args.mode}) ...")
    tid = submit(SEQ, args.mode)
    print(f"  ticket {tid}")
    wait(tid)
    blob = requests.get(f"{HOST}/result/download/{tid}", timeout=300).content
    print(f"  downloaded {len(blob)} bytes")

    a3ms = []
    with tarfile.open(fileobj=BytesIO(blob), mode="r:gz") as tf:
        for m in tf.getmembers():
            if m.name.endswith(".a3m"):
                a3ms.append((m.name, tf.extractfile(m).read().decode()))
    print("  a3m members:", [n for n, _ in a3ms])

    # Concatenate all a3m blocks, keep the query first, drop ColabFold's
    # "#len\tcard" header lines and any null/duplicate records.
    seen: set[str] = set()
    out_lines: list[str] = [">query", SEQ]
    n = 0
    for name, txt in a3ms:
        hdr = None
        for line in txt.splitlines():
            if not line or line.startswith("#"):
                continue
            if line.startswith(">"):
                hdr = line
                continue
            if hdr is None:
                continue
            ungapped = re.sub(r"[a-z\-]", "", line)
            if ungapped == SEQ or line in seen or not ungapped:
                hdr = None
                continue
            seen.add(line)
            out_lines += [hdr, line]
            n += 1
            hdr = None
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(out_lines) + "\n")

    # Validate: the query must be the first record and match SEQ exactly.
    lines = args.out.read_text().splitlines()
    assert lines[0] == ">query" and lines[1] == SEQ, "query record is wrong"
    print(f"\nwrote {args.out}: depth = {n+1} sequences (query + {n})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
