# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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


from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]


def test_formal_review_rubric_is_inert_and_uses_formal_submission():
    rubric = (ROOT / "skills/pr-review/SKILL.md").read_text()
    metadata = yaml.safe_load(rubric.split("---", 2)[1])
    assert metadata["name"] == "pr-review"
    assert metadata["disable-model-invocation"] is True
    assert metadata["user-invocable"] is False
    assert "mode=light" in rubric
    assert "mode=strict" in rubric
    assert "Do not run GitHub commands or" in rubric
    assert "Never approve an incomplete" in rubric


def test_automatic_review_is_replaced_with_least_privilege_guidance():
    source = (ROOT / ".github/workflows/claude-review.yml").read_text()
    workflow = yaml.safe_load(source)
    assert set(workflow[True]) == {"workflow_run"}
    assert set(workflow["jobs"]) == {"review-hint"}
    assert workflow["permissions"] == {}
    job = workflow["jobs"]["review-hint"]
    assert "github.event_name == 'workflow_run'" in job["if"]
    assert "github.event.workflow_run.event == 'push'" in job["if"]
    assert "github.event.workflow_run.actor.login == 'copy-pr-bot[bot]'" in job["if"]
    assert job["permissions"] == {"pull-requests": "write"}
    assert job["concurrency"]["cancel-in-progress"] is False
    assert "github.event.workflow_run.head_branch" in job["concurrency"]["group"]
    assert len(job["steps"]) == 1
    step = job["steps"][0]
    assert step["uses"].startswith("actions/github-script@")
    for text in ("/review", "model=claude", "model=codex", "mode=light|strict", "/review help"):
        assert text in step["with"]["script"]
    assert "${{" not in step["with"]["script"]
    assert "secrets." not in source
    assert "actions/checkout@" not in source
    assert "anthropics/claude-code-action@" not in source
