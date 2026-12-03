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

# Sourced by the harness scripts inside a campaign (<campaign>/harness/): the campaign root C, the source checkout's
# .env (config/site.env: NUCLEO_* variables, if present), the campaign's harness settings (config/harness.env) and its
# frozen design (config/campaign.env, written by new_campaign.sh; it wins over both).
C=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CHECKOUT=$C/checkout
[ -f "$C/config/site.env" ] && { set -a; . "$C/config/site.env"; set +a; }
. "$C/config/harness.env"
. "$C/config/campaign.env"   # CAMPAIGN AGENT MODEL EFFORT MODE SKILL PREFIX AGENTIC_ROOT INPUTS ...
TARGETS=$C/inputs/targets.tsv
# -P only when the site needs a project
PFLAG=(); [ -n "${LSF_PROJECT:-}" ] && PFLAG=(-P "$LSF_PROJECT")

# col NAME: the 1-based column of NAME in targets.tsv (empty if absent)
col() { awk -F'\t' -v n="$1" 'NR==1{for(i=1;i<=NF;i++) if($i==n) print i; exit}' "$TARGETS"; }
# field TARGET NAME: one target's value in column NAME of targets.tsv
field() { awk -F'\t' -v t="$1" -v c="$(col "$2")" 'NR>1 && c && $1==t{print $c}' "$TARGETS"; }
# latest_rep TARGET: the highest rep<k> directory of a target (empty if none)
latest_rep() { ls -d "$C/runs/$1"/rep* 2>/dev/null | sort -V | tail -1; }
# last_meta RUN: the run's latest segment meta file (empty if none)
last_meta() { ls "$1"/_harness/segment_*.meta 2>/dev/null | sort -V | tail -1; }
# n_expert RUN: number of EXPERT bundle ranks the run shipped (5 = a full bundle; 0 under a do-not-ship marker)
n_expert() { [ -e "$1/bundle/DO_NOT_SHIP.md" ] && { echo 0; return; }; ls "$1"/bundle/expert/rank_0[1-5].pdb 2>/dev/null | wc -l; }
# queued RUN: a resume of the run is submitted (resume.sh: _harness/segment_<n>.queued) and its job has not started
queued() { local f; for f in "$1"/_harness/segment_*.queued; do [ -f "$f" ] || continue
  case $(bjobs -noheader -o stat "$(cut -d' ' -f2 "$f")" 2>/dev/null) in PEND|RUN|PSUSP|USUSP|SSUSP) return 0;; esac; done; return 1; }
# active: this campaign's agent jobs pending or running
active() { bjobs -noheader -o job_name 2>/dev/null | grep -c "^${PREFIX}_"; }
