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

"""Copy benchmark/scoring into evals/lib/vendor/scoring: each file byte for byte below a line-1 header naming its
source. The evals import the scorer from the copy, so a change to benchmark/scoring reaches them only through this
script, and test_vendor_current (evals/tests/test_render.py) fails while the copy is stale.

    python -m evals.lib.vendor.sync
"""

import sys

from evals.lib.util import EVALS, REPO

SOURCE = REPO / "benchmark" / "scoring"
DEST = EVALS / "lib" / "vendor" / "scoring"
FILES = ("__init__.py", "align.py", "contract.py", "exclusions.py", "prep.py", "score.py", "tools.py")


def header(name):
    return (
        f"# Copied from benchmark/scoring/{name} by evals/lib/vendor/sync.py. Do not edit here: re-copy. "
        f"Never run its main().\n"
    )


def text(name):
    return header(name) + (SOURCE / name).read_text()


def stale():
    """The vendor files that differ from a fresh copy, or that are not in FILES."""
    out = [n for n in FILES if not (DEST / n).exists() or (DEST / n).read_text() != text(n)]
    return out + sorted(p.name for p in DEST.glob("*.py") if p.name not in FILES)


def main():
    for n in FILES:
        (DEST / n).write_text(text(n))
    print(f"copied {len(FILES)} files from {SOURCE} to {DEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
