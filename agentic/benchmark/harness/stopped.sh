#!/bin/bash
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

# List the runs whose latest segment ended without a full EXPERT bundle (and no resume queued): TARGET rep<k> segment
# expert=<n> [do_not_ship: the workflow withheld its EXPERT bundle, bundle/DO_NOT_SHIP.md] result.
. "$(dirname "$0")/common.sh"
for T in $(awk -F'\t' 'NR>1{print $1}' "$TARGETS"); do
  r=$(latest_rep "$T"); [ -n "$r" ] || continue
  m=$(last_meta "$r"); [ -n "$m" ] && grep -q "^end" "$m" || continue
  queued "$r" && continue
  [ "$(n_expert "$r")" -lt 5 ] && echo "$T $(basename "$r") $(basename "$m") expert=$(n_expert "$r")$([ -e "$r/bundle/DO_NOT_SHIP.md" ] && echo ' do_not_ship') $(grep '^result' "$m" | tail -1)"
done
