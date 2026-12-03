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

"""Batch-fetch protein MSAs from the public ColabFold MSA server for a dir of FASTAs.

For each <name>.fasta in --in_dir: submit the sequence -> wait -> download the tar ->
assemble an a3m (>query + SEQ + deduped homologs) -> write <name>.a3m in --in_dir.
Rate-limit aware; skips already-done; continues on per-protein error.

Usage: python scripts/msa/fetch_protein_msa_batch.py --in_dir <dir> [--mode env]
"""

import argparse, io, os, re, time, random, tarfile, glob
import requests

HOST = "https://api.colabfold.com"


def submit(seq, mode="env"):
    """Submit one sequence to the MSA server and return its ticket id; waits and retries while rate-limited."""
    while True:
        r = requests.post(f"{HOST}/ticket/msa", data={"q": f">q\n{seq}\n", "mode": mode}, timeout=60)
        try:
            j = r.json()
        except Exception:
            raise RuntimeError(f"non-JSON {r.status_code}: {r.text[:200]}")
        if j.get("status") == "RATELIMIT":
            time.sleep(5 + random.random() * 10)
            continue
        if j.get("status") in ("PENDING", "RUNNING", "COMPLETE"):
            return j["id"]
        raise RuntimeError(f"submit failed: {j}")


def wait(tid, timeout_s=5400):
    """Poll ticket `tid` until the server reports it complete; raises on a server error or after `timeout_s`."""
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        s = requests.get(f"{HOST}/ticket/{tid}", timeout=60).json().get("status")
        if s == "COMPLETE":
            return
        if s == "ERROR":
            raise RuntimeError(f"server ERROR {tid}")
        time.sleep(8)
    raise RuntimeError("wait timeout")


def fetch_a3ms(tid):
    blob = requests.get(f"{HOST}/result/download/{tid}", timeout=600).content
    out = []
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tf:
        for m in tf.getmembers():
            if m.name.endswith(".a3m"):
                out.append((m.name, tf.extractfile(m).read().decode()))
    return out


def assemble(seq, a3ms):
    """(a3m lines with the query first, then every distinct homolog of the fetched a3ms, number of homologs);
    copies of the query are dropped.
    """
    seen, out, n = set(), [">query", seq], 0
    for _, txt in a3ms:
        hdr = None
        for line in txt.splitlines():
            if not line or line.startswith("#"):
                continue
            if line.startswith(">"):
                hdr = line
                continue
            if hdr is None:
                continue
            ung = re.sub(r"[a-z\-]", "", line)
            if ung == seq or line in seen or not ung:
                hdr = None
                continue
            seen.add(line)
            out += [hdr, line]
            n += 1
            hdr = None
    return out, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True)
    ap.add_argument("--mode", default="env", choices=["env", "all", "nofilter"])
    a = ap.parse_args()
    fastas = sorted(glob.glob(f"{a.in_dir}/*.fasta"))
    ok = skip = fail = 0
    for fa in fastas:
        nm = os.path.basename(fa)[:-6]
        out = f"{a.in_dir}/{nm}.a3m"
        if os.path.exists(out):
            skip += 1
            continue
        seq = open(fa).read().splitlines()[1].strip()
        try:
            tid = submit(seq, a.mode)
            wait(tid)
            lines, n = assemble(seq, fetch_a3ms(tid))
            open(out, "w").write("\n".join(lines) + "\n")
            print(f"[ok] {nm}: depth {n + 1} (len {len(seq)})", flush=True)
            ok += 1
        except Exception as e:
            print(f"[FAIL] {nm}: {e}", flush=True)
            fail += 1
        time.sleep(2 + random.random() * 3)
    print(f"DONE: ok={ok} skip={skip} fail={fail}")


if __name__ == "__main__":
    main()
