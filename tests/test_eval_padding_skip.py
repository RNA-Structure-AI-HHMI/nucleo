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

"""The eval loops (runner/train_rna.py, runner/inference_rna.py) skip DistributedSampler's padded copies by global
position: rank + index * world_size >= len(dataset). Check that this flags exactly the padding and that the kept items
cover the set once, for sets smaller and larger than the world size."""

from torch.utils.data import DistributedSampler


def test_position_rule():
    for n in range(1, 81):
        for w in (2, 3, 8, 32):
            kept = []
            for r in range(w):
                idx = list(DistributedSampler(range(n), num_replicas=w, rank=r, shuffle=False))
                for i, x in enumerate(idx):
                    pad = r + i * w >= n
                    if not pad:
                        kept.append(x)
            assert sorted(kept) == list(range(n)), (n, w)


if __name__ == "__main__":
    test_position_rule()
    print("ok")
