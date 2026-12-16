# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""Run the EOL workflow's actual JavaScript against offline GitHub API doubles."""

import json
import subprocess
import unittest
from pathlib import Path
from typing import TypedDict, cast

import yaml


ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = yaml.safe_load((ROOT / ".github/workflows/pr-eol.yml").read_text())
TARGETS = WORKFLOW["jobs"]["targets"]
POLICY = WORKFLOW["jobs"]["draft-and-notify"]


class CallArgs(TypedDict, total=False):
    """GitHub REST operands captured by the JavaScript harness."""

    owner: str
    repo: str
    pull_number: int
    issue_number: int
    body: str
    per_page: int
    state: str
    username: str


class Call(TypedDict, total=False):
    """One recorded REST, GraphQL or pagination operation."""

    name: str
    args: CallArgs
    query: str
    variables: dict[str, str]


class HarnessResult(TypedDict, total=False):
    """Output contract emitted by the deterministic JavaScript harness."""

    calls: list[Call]
    outputs: dict[str, str]
    error: str


def execute(script: str, inputs: dict[str, object]) -> HarnessResult:
    """Execute a github-script step with deterministic, side-effect-free API doubles."""
    harness = r"""
const input = JSON.parse(process.argv[1]);
const result = {calls: [], outputs: {}};
const context = {
  repo: {owner: 'NVIDIA-NeMo', repo: 'Megatron-Bridge'},
  eventName: input.event || 'pull_request_target',
  payload: input.payload || {},
};
const core = {
  info: () => {},
  setOutput: (name, value) => {result.outputs[name] = value;},
  error: () => {},
  setFailed: message => {result.error = message;},
};
process.env.PR_BUCKET = '10';
process.env.NOTICE_PR = input.noticePr || '';
const method = name => async args => {
  result.calls.push({name, args});
  if (input.fail === name) throw new Error(`API failure: ${name}`);
  if (name === 'getPermission') return {data: {permission: input.permission || 'read'}};
  return name === 'get' ? {data: input.prs?.find(pr => pr.number === args.pull_number) || input.pr} : {};
};
const github = {
  rest: {
    repos: {getCollaboratorPermissionLevel: method('getPermission')},
    pulls: {get: method('get'), list: method('list')},
    issues: {listComments: method('listComments'), createComment: method('createComment')},
  },
  graphql: async (query, variables) => {
    result.calls.push({name: 'graphql', query, variables});
    if (input.fail === 'graphql' || variables.id === input.failId) throw new Error('API failure: graphql');
  },
  paginate: async (fn, args) => {
    if (fn === github.rest.pulls.list) {
      result.calls.push({name: 'paginatePulls', args});
      return input.prs || [input.pr];
    }
    if (fn !== github.rest.issues.listComments) throw new Error('Unexpected API');
    result.calls.push({name: 'paginateComments', args});
    return input.comments || [];
  },
};
const AsyncFunction = Object.getPrototypeOf(async () => {}).constructor;
(async () => {
  try {
    await new AsyncFunction('github', 'context', 'core', input.script)(github, context, core);
  } catch (error) {
    result.error = error.message;
  }
  console.log(JSON.stringify(result));
})();
"""
    output = subprocess.run(
        ["node", "-e", harness, json.dumps(dict(inputs, script=script))],
        check=True,
        capture_output=True,
        text=True,
    )
    # The harness above owns this JSON schema; no provider response is cast here.
    return cast(HarnessResult, json.loads(output.stdout))


class EOLWorkflowTests(unittest.TestCase):
    """Cover routing, release exceptions, mutations, deduplication and trust boundaries."""

    def setUp(self) -> None:
        self.script = POLICY["steps"][0]["with"]["script"]
        self.pr = {"number": 42, "state": "open", "draft": False, "node_id": "PR_42", "labels": []}

    def apply(self, **overrides: object) -> HarnessResult:
        """Apply policy to a fresh open PR unless a test overrides its live state."""
        return execute(self.script, dict({"pr": self.pr}, **overrides))

    def test_ready_pr_is_notified_then_drafted(self) -> None:
        result = self.apply()
        self.assertNotIn("error", result)
        self.assertEqual(
            [call["name"] for call in result["calls"]],
            ["paginatePulls", "get", "paginateComments", "createComment", "graphql"],
        )
        mutation = result["calls"][-1]
        self.assertIn("convertPullRequestToDraft", mutation["query"])
        self.assertEqual(mutation["variables"], {"id": "PR_42"})
        self.assertEqual(result["calls"][1]["args"]["pull_number"], 42)
        body = result["calls"][-2]["args"]["body"]
        self.assertIn("\n\nPlease submit", body)
        self.assertNotIn("\\n", body)
        for expected in (
            "end of life",
            "https://github.com/NVIDIA/Megatron-LM",
            "NeMo 26.12 release",
            "ask a maintainer to apply the `26.12` label",
            "Repository policy requires PRs without that exception to remain in draft",
            "December 21, 2026",
            "https://docs.nvidia.com/nemo/megatron-bridge/nightly/unified-megatron.html",
            "https://github.com/NVIDIA-NeMo/Megatron-Bridge/issues/6888",
        ):
            self.assertIn(expected, body)

    def test_already_draft_pr_still_gets_notice(self) -> None:
        self.pr["draft"] = True
        result = self.apply()
        self.assertEqual(
            [call["name"] for call in result["calls"]], ["paginatePulls", "get", "paginateComments", "createComment"]
        )

    def test_live_release_exception_and_closed_pr_are_untouched(self) -> None:
        for state, labels in (("open", [{"name": "26.12"}]), ("closed", [])):
            for draft in (True, False):
                with self.subTest(state=state, labels=labels, draft=draft):
                    pr = dict(self.pr, state=state, labels=labels, draft=draft)
                    result = self.apply(pr=pr)
                    self.assertEqual([call["name"] for call in result["calls"]], ["paginatePulls", "get"])

    def test_other_labels_do_not_exempt_pr(self) -> None:
        self.pr["labels"] = [{"name": "bug"}, {"name": "performance/release"}]
        self.assertEqual(self.apply()["calls"][-2]["name"], "createComment")

    def test_only_bot_owned_marker_deduplicates_notice(self) -> None:
        body = "<!-- megatron-bridge-eol-policy -->"
        for login, kind, skip in (
            ("github-actions[bot]", "Bot", True),
            ("contributor", "User", False),
            ("other[bot]", "Bot", False),
            ("github-actions[bot]", "User", False),
        ):
            with self.subTest(login=login, kind=kind):
                comments = [{"body": body, "user": {"login": login, "type": kind}}]
                result = self.apply(comments=comments)
                self.assertEqual(any(call["name"] == "createComment" for call in result["calls"]), not skip)
                self.assertIn("graphql", [call["name"] for call in result["calls"]])
                pagination = next(call for call in result["calls"] if call["name"] == "paginateComments")
                self.assertEqual(pagination["args"]["per_page"], 100)

    def test_missing_comment_author_does_not_suppress_notice(self) -> None:
        result = self.apply(comments=[{"body": "<!-- megatron-bridge-eol-policy -->", "user": None}])
        self.assertEqual(result["calls"][-2]["name"], "createComment")

    def test_api_failure_propagates(self) -> None:
        for method in ("get", "graphql", "createComment"):
            with self.subTest(method=method):
                result = self.apply(fail=method)
                self.assertIn("EOL policy failed for PRs: 42", result["error"])
                if method == "get":
                    self.assertNotIn("createComment", [call["name"] for call in result["calls"]])

    def test_pr_event_targets_its_stable_bucket(self) -> None:
        script = TARGETS["steps"][0]["with"]["script"]
        for action in ("opened", "reopened", "ready_for_review", "labeled", "unlabeled"):
            with self.subTest(action=action):
                payload = {"action": action, "pull_request": {"number": 42}, "label": {"name": "26.12"}}
                result = execute(script, {"payload": payload})
                self.assertEqual(json.loads(result["outputs"]["buckets"]), [10])
                self.assertEqual(result["calls"], [])

    def test_unrelated_label_events_are_ignored(self) -> None:
        script = TARGETS["steps"][0]["with"]["script"]
        for action in ("labeled", "unlabeled"):
            payload = {"action": action, "label": {"name": "bug"}}
            self.assertEqual(execute(script, {"payload": payload})["outputs"]["buckets"], "[]")

    def test_manual_sweep_paginates_all_open_prs(self) -> None:
        script = TARGETS["steps"][0]["with"]["script"]
        for prs in ([], [{"number": number} for number in range(1, 301)]):
            with self.subTest(prs=prs):
                result = execute(script, {"event": "workflow_dispatch", "prs": prs})
                buckets = json.loads(result["outputs"]["buckets"])
                self.assertLessEqual(len(buckets), 16)
                self.assertEqual(set(buckets), {pr["number"] % 16 for pr in prs})
                self.assertEqual(result["calls"][0]["name"], "paginatePulls")
                self.assertEqual(result["calls"][0]["args"]["state"], "open")
                self.assertEqual(result["calls"][0]["args"]["per_page"], 100)

    def test_bucket_reconciliation_covers_replaced_events(self) -> None:
        prs = [dict(self.pr, number=number, node_id=f"PR_{number}") for number in (42, 58, 74, 43)]
        result = self.apply(prs=prs)
        self.assertNotIn("error", result)
        gets = [call["args"]["pull_number"] for call in result["calls"] if call["name"] == "get"]
        self.assertEqual(gets, [42, 58, 74])
        self.assertEqual(sum(call["name"] == "createComment" for call in result["calls"]), 3)

    def test_failed_pr_does_not_abort_bucket(self) -> None:
        prs = [dict(self.pr, number=number, node_id=f"PR_{number}") for number in (42, 58)]
        result = self.apply(prs=prs, failId="PR_42")
        self.assertIn("42", result["error"])
        self.assertNotIn("58", result["error"])
        gets = [call["args"]["pull_number"] for call in result["calls"] if call["name"] == "get"]
        self.assertEqual(gets, [42, 58])
        self.assertEqual(result["calls"][-2]["name"], "createComment")
        self.assertEqual(result["calls"][-2]["args"]["issue_number"], 58)

    def test_draft_permission_failure_still_posts_notice(self) -> None:
        result = self.apply(fail="graphql")
        self.assertIn("error", result)
        self.assertEqual([call["name"] for call in result["calls"]][-2:], ["createComment", "graphql"])

    def test_notice_command_checks_current_permission(self) -> None:
        script = TARGETS["steps"][0]["with"]["script"]
        payload = {
            "issue": {"number": 42, "pull_request": {}},
            "comment": {"body": "/deprecation", "user": {"login": "maintainer", "type": "User"}},
        }
        for permission in ("read", "triage", "none", "write", "maintain", "admin"):
            with self.subTest(permission=permission):
                result = execute(script, {"event": "issue_comment", "payload": payload, "permission": permission})
                allowed = permission in {"write", "maintain", "admin"}
                self.assertEqual(result["outputs"]["buckets"], "[10]" if allowed else "[]")
                self.assertEqual(result["outputs"].get("notice_pr"), "42" if allowed else None)
                self.assertEqual(result["calls"][0]["args"]["username"], "maintainer")
        result = execute(script, {"event": "issue_comment", "payload": payload, "fail": "getPermission"})
        self.assertIn("error", result)
        self.assertEqual(result["outputs"]["buckets"], "[]")

    def test_noncommands_issues_and_bot_comments_are_ignored(self) -> None:
        script = TARGETS["steps"][0]["with"]["script"]
        for issue, body, kind in (
            ({"number": 42}, "/deprecation", "User"),
            ({"number": 42, "pull_request": {}}, "please /deprecation", "User"),
            ({"number": 42, "pull_request": {}}, "/deprecation extra", "User"),
            ({"number": 42, "pull_request": {}}, "/deprecation\nmalicious code", "User"),
            ({"number": 42, "pull_request": {}}, "/deprecation", "Bot"),
        ):
            payload = {"issue": issue, "comment": {"body": body, "user": {"login": "contributor", "type": kind}}}
            result = execute(script, {"event": "issue_comment", "payload": payload, "permission": "admin"})
            self.assertEqual(result["outputs"]["buckets"], "[]")
            self.assertEqual(result["calls"], [])

    def test_notice_only_touches_requested_pr_without_drafting(self) -> None:
        self.pr["labels"] = [{"name": "26.12"}]
        other_pr = dict(self.pr, number=58)
        result = self.apply(noticePr="42", prs=[self.pr, other_pr])
        self.assertNotIn("error", result)
        self.assertEqual([call["name"] for call in result["calls"]], ["get", "paginateComments", "createComment"])
        self.assertEqual(result["calls"][-1]["args"]["issue_number"], 42)
        comments = [
            {"body": "<!-- megatron-bridge-eol-policy -->", "user": {"login": "github-actions[bot]", "type": "Bot"}}
        ]
        result = self.apply(noticePr="42", comments=comments)
        self.assertEqual([call["name"] for call in result["calls"]], ["get", "paginateComments"])
        self.pr["state"] = "closed"
        self.assertEqual([call["name"] for call in self.apply(noticePr="42")["calls"]], ["get"])

    def test_workflow_security_and_event_contract(self) -> None:
        # PyYAML's YAML 1.1 loader treats the unquoted `on` key as True.
        events = WORKFLOW[True]
        self.assertEqual(
            events["pull_request_target"]["types"], ["opened", "reopened", "ready_for_review", "labeled", "unlabeled"]
        )
        self.assertIn("workflow_dispatch", events)
        self.assertEqual(WORKFLOW["permissions"], {})
        self.assertIn("github.repository == 'NVIDIA-NeMo/Megatron-Bridge'", TARGETS["if"])
        self.assertEqual(events["issue_comment"]["types"], ["created"])
        self.assertEqual(TARGETS["permissions"], {"pull-requests": "read"})
        self.assertEqual(POLICY["permissions"], {"pull-requests": "write", "issues": "write"})
        self.assertEqual(POLICY["needs"], "targets")
        self.assertEqual(POLICY["if"], "needs.targets.outputs.buckets != '[]'")
        self.assertEqual(
            POLICY["concurrency"],
            {"group": "mbridge-eol-bucket-${{ matrix.bucket }}", "cancel-in-progress": False, "queue": "max"},
        )
        for job in WORKFLOW["jobs"].values():
            for step in job["steps"]:
                self.assertEqual(step["uses"], "actions/github-script@f28e40c7f34bde8b3046d885e986cb6290c5673b")
                self.assertNotIn("${{", step["with"]["script"])
                self.assertNotIn("github-token", step["with"])
        main = yaml.safe_load((ROOT / ".github/workflows/cicd-main.yml").read_text())
        lint = main["jobs"]["lint-check"]["steps"]
        self.assertTrue(any("python3 .github/scripts/test_pr_eol.py" in step.get("run", "") for step in lint))


if __name__ == "__main__":
    unittest.main()
