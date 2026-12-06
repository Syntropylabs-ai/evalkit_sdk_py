import os
import unittest
from unittest import mock

import evalkit
from evalkit.eval import ci_revision
from tests.helpers import RunServer, fresh, reset_context

RULE = "665f0c1234567890abcdef12"
SHA = "4f1c2a9e0b7d6c5a3e2f1d0c9b8a7f6e5d4c3b2a"
CI_VARS = ("GITHUB_SHA", "GITHUB_REF", "CI_COMMIT_SHA", "CI_MERGE_REQUEST_IID")


def _clean_env(**values):
    env = {k: v for k, v in os.environ.items() if k not in CI_VARS}
    env.update(values)
    return mock.patch.dict(os.environ, env, clear=True)


class TestCiRevision(unittest.TestCase):
    """The commit and pull request a CI run gates, so the server never picks a run of the same
    code as its automatic baseline."""

    def test_github_pull_request(self):
        with _clean_env(GITHUB_SHA=SHA, GITHUB_REF="refs/pull/42/merge"):
            self.assertEqual(ci_revision(), {"commit": SHA, "pullRequest": "42"})

    def test_github_branch_push_sends_the_commit_only(self):
        with _clean_env(GITHUB_SHA=SHA, GITHUB_REF="refs/heads/main"):
            self.assertEqual(ci_revision(), {"commit": SHA})

    def test_gitlab_merge_request(self):
        with _clean_env(CI_COMMIT_SHA=SHA, CI_MERGE_REQUEST_IID="7"):
            self.assertEqual(ci_revision(), {"commit": SHA, "pullRequest": "7"})

    def test_outside_ci_there_is_none(self):
        with _clean_env():
            self.assertEqual(ci_revision(), {})


class TestEvalSendsTheRevision(unittest.TestCase):
    def setUp(self):
        reset_context()
        fresh([])

    def _create_bodies(self, server, **kwargs):
        evalkit.Eval("ci", [{"input": "q", "output": "a"}], evaluators=[RULE], api_url=server.url, **kwargs)
        return [b for b in server.bodies("/evaluation-runs")]

    def test_detected_from_the_ci_environment_on_open(self):
        with _clean_env(GITHUB_SHA=SHA, GITHUB_REF="refs/pull/42/merge"), RunServer() as server:
            bodies = self._create_bodies(server)
        self.assertEqual(bodies[0]["revision"], {"commit": SHA, "pullRequest": "42"})

    def test_sent_on_the_one_call_path_too(self):
        with _clean_env(GITHUB_SHA=SHA, GITHUB_REF="refs/pull/42/merge"), RunServer(mode="no-rows-endpoint") as server:
            bodies = self._create_bodies(server)
        legacy = [b for b in bodies if "rows" in b]
        self.assertEqual(legacy[0]["revision"], {"commit": SHA, "pullRequest": "42"})

    def test_an_explicit_revision_wins_and_an_empty_one_sends_none(self):
        with _clean_env(GITHUB_SHA=SHA), RunServer() as server:
            bodies = self._create_bodies(server, revision={"commit": "abc123", "pullRequest": "9"})
            self.assertEqual(bodies[0]["revision"], {"commit": "abc123", "pullRequest": "9"})
        with _clean_env(GITHUB_SHA=SHA), RunServer() as server:
            bodies = self._create_bodies(server, revision={})
            self.assertNotIn("revision", bodies[0])

    def test_no_revision_outside_ci(self):
        with _clean_env(), RunServer() as server:
            bodies = self._create_bodies(server)
        self.assertNotIn("revision", bodies[0])

    def test_a_malformed_revision_is_refused_before_anything_is_sent(self):
        with _clean_env(), RunServer() as server:
            for bad in ({"commit": 42}, {"pullRequest": ""}, {"branch": "main"}, "abc"):
                with self.assertRaises((TypeError, ValueError), msg=repr(bad)):
                    self._create_bodies(server, revision=bad)
            self.assertEqual(server.requests, [])


class TestCliSpec(unittest.TestCase):
    def test_revision_is_an_eval_argument_in_a_json_config(self):
        from evalkit_cli.evaluation import normalise_spec

        self.assertEqual(normalise_spec({"name": "n", "revision": {"commit": SHA}})["revision"], {"commit": SHA})


if __name__ == "__main__":
    unittest.main()
