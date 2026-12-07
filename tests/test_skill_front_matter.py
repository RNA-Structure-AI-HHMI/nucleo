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

"""Every agentic skill's front matter is valid YAML with a name and a description: Codex registers no skill and
Claude Code shows none of its description when the front matter does not parse (found 2026-12-03)."""

from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


def test_skill_front_matter_parses():
    skills = sorted((REPO / "agentic" / "skills").glob("*/SKILL.md"))
    assert skills
    for path in skills:
        text = path.read_text()
        assert text.startswith("---\n"), path
        meta = yaml.safe_load(text.split("---\n", 2)[1])
        assert meta["name"] == path.parent.name, path
        assert isinstance(meta["description"], str) and meta["description"].strip(), path
