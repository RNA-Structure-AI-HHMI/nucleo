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

"""Every fleet-spec checkpoint still resolves to the settings it was recorded with, so a change of the repo defaults
does not change how a shipped checkpoint runs.

For each record fleet_specs/resolved/<spec>/<member>.yaml (the record's first line names the spec and member), resolve
the member's predict_rna config with the current code, its checkpoint config (embedded or sidecar) included, and compare the
forward-pass and featurization keys (scripts/ckpt_config_flags.select). Training-only knobs, paths and per-run choices
are not compared. A member whose checkpoint file is missing on this machine is skipped.
    python tests/test_ckpt_config_records.py
"""

import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.ckpt_config_flags import record_spec, select  # noqa: E402
from scripts.resolve_ckpt_config import resolve  # noqa: E402


def test_records():
    bad, n, skipped = [], 0, []
    for rec in sorted((REPO / "fleet_specs/resolved").glob("*/*.yaml")):
        spec, member = record_spec(rec)
        spec = REPO / spec
        try:
            _, now = resolve(spec, member)
        except FileNotFoundError as e:
            skipped.append(f"{rec.parent.name}/{member}: {e}")
            continue
        old, now = select(yaml.safe_load(rec.read_text())), select(now)
        diff = sorted(k for k in set(old) | set(now) if repr(old.get(k)) != repr(now.get(k)))
        bad += [
            f"{rec.parent.name}/{member} {k}: recorded {old.get(k, '<absent>')!r} -> now {now.get(k, '<absent>')!r}"
            for k in diff
        ]
        n += 1
    for s in skipped:
        print("skipped", s)
    assert not bad, "\n".join(bad)
    print(f"PASS {n} records ({len(skipped)} skipped)")


# data.split_identical_entities per checkpoint: true only for Nucleo post-CASP, false for the Nucleo CASP fleet and the
# specialists.
SPLIT_KEY = "data.split_identical_entities"
SPLIT_ON = {"nucleo_post_casp.pt"}  # the post-CASP release file
MERGE_ON = SPLIT_ON


def test_split_identical_entities_per_checkpoint():
    from scripts.ckpt_config_flags import read_sidecar

    sidecars = sorted((REPO / "release_data/checkpoints").glob("**/*.nucleo_config.yaml"))
    assert sidecars
    bad, on = [], []
    for sc in sidecars:
        pt = Path(str(sc)[: -len(".nucleo_config.yaml")] + ".pt")
        flags = read_sidecar(pt)["flags"]
        want = pt.name in SPLIT_ON
        if flags.get(SPLIT_KEY) is not want:
            bad.append(f"{sc.relative_to(REPO)}: {flags.get(SPLIT_KEY, '<absent>')!r}, want {want}")
        if "msa_pair_as_unpair" in flags:
            bad.append(f"{sc.relative_to(REPO)}: still pins the removed msa_pair_as_unpair")
        on += [sc.name] if want else []
    for prof, want in (("protenix_v1", False), ("conditioning_arch", True)):
        flags = yaml.safe_load((REPO / f"configs/ckpt_profiles/{prof}.yaml").read_text())["flags"]
        if flags.get(SPLIT_KEY) is not want:
            bad.append(f"profile {prof}: {flags.get(SPLIT_KEY, '<absent>')!r}, want {want}")
    for rec in sorted((REPO / "fleet_specs/resolved").glob("*/*.yaml")):
        doc = yaml.safe_load(rec.read_text())
        if SPLIT_KEY not in doc:
            bad.append(f"record {rec.relative_to(REPO)} has no {SPLIT_KEY}")
        elif doc[SPLIT_KEY] is not rec.parent.name.startswith("nucleo_post_casp"):
            bad.append(f"record {rec.relative_to(REPO)}: {SPLIT_KEY} {doc[SPLIT_KEY]!r}")
    assert not bad, "\n".join(bad)
    assert len(on) == 1, on  # the post-CASP file
    print(f"PASS {SPLIT_KEY}: {len(sidecars)} sidecars ({len(on)} on: {', '.join(on)}), 2 profiles, records all set")


# data.merge_single_protein_paired_msa per checkpoint: true only for Nucleo post-CASP, false for every other checkpoint
# and the legacy profile; every record carries it (true exactly in the nucleo_post_casp* records).
MERGE_KEY = "data.merge_single_protein_paired_msa"


def test_merge_single_protein_paired_msa_per_checkpoint():
    from scripts.ckpt_config_flags import TOP_LEVEL, read_sidecar

    assert MERGE_KEY in TOP_LEVEL
    sidecars = sorted((REPO / "release_data/checkpoints").glob("**/*.nucleo_config.yaml"))
    bad, on = [], []
    for sc in sidecars:
        pt = Path(str(sc)[: -len(".nucleo_config.yaml")] + ".pt")
        flags = read_sidecar(pt)["flags"]
        want = pt.name in MERGE_ON
        if flags.get(MERGE_KEY) is not want:
            bad.append(f"{sc.relative_to(REPO)}: {flags.get(MERGE_KEY, '<absent>')!r}, want {want}")
        on += [sc.name] if want else []
    for prof, want in (("protenix_v1", False), ("conditioning_arch", True)):
        flags = yaml.safe_load((REPO / f"configs/ckpt_profiles/{prof}.yaml").read_text())["flags"]
        if flags.get(MERGE_KEY) is not want:
            bad.append(f"profile {prof}: {flags.get(MERGE_KEY, '<absent>')!r}, want {want}")
    for rec in sorted((REPO / "fleet_specs/resolved").glob("*/*.yaml")):
        doc = yaml.safe_load(rec.read_text())
        if MERGE_KEY not in doc or doc[MERGE_KEY] is not rec.parent.name.startswith("nucleo_post_casp"):
            bad.append(f"record {rec.relative_to(REPO)}: {MERGE_KEY} {doc.get(MERGE_KEY, '<absent>')!r}")
    assert not bad, "\n".join(bad)
    assert len(on) == 1, on  # the post-CASP file
    print(f"PASS {MERGE_KEY}: {len(sidecars)} sidecars ({len(on)} on: {', '.join(on)}), 2 profiles, records all set")


if __name__ == "__main__":
    test_records()
    test_split_identical_entities_per_checkpoint()
    test_merge_single_protein_paired_msa_per_checkpoint()
