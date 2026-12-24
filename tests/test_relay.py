"""Offline contract tests. The CLI launcher and executable discovery are replaced."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".agents" / "skills" / "research-relay" / "scripts"))
import relay


def result(stdout="", stderr="", code=0):
    return subprocess.CompletedProcess([], code, stdout, stderr)


class RelayTest(unittest.TestCase):
    def setUp(self):
        self.queue = []
        self.sent = []
        self.status = {"agy": result('{"limits":[]}'),
                       "claude": result('{"loggedIn":true, "authMethod":"claude.ai"}'),
                       "codex": result(stderr="Logged in using ChatGPT\n")}
        for stub in [patch.dict(os.environ, {}, clear=True),
                     patch("relay.shutil.which", side_effect=lambda n: "/fake/" + n),
                     patch("relay.subprocess.run", side_effect=self.simulate)]:
            stub.start()
            self.addCleanup(stub.stop)

    def simulate(self, argv, **kwargs):
        name = Path(argv[0]).name
        self.assertIs(kwargs["shell"], False)
        self.assertFalse(list(Path(kwargs["cwd"]).iterdir()))
        self.assertIs(kwargs["stdin"], subprocess.DEVNULL)
        if argv[1:] == relay.CHECKS[name]:
            return self.status[name]
        self.sent.append((name, json.loads(argv[-1].split("\n", 1)[1])))
        if self.queue:
            response = self.queue.pop(0)
            if isinstance(response, Exception):
                raise response
            return response
        text = name + " answer"
        return result({"agy": json.dumps({"status": "SUCCESS", "response": text}),
                       "claude": json.dumps({"is_error": False, "result": text}),
                       "codex": text}[name])

    def call(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = relay.main(list(args))
        self.out, self.err = out.getvalue(), err.getvalue()
        return rc

    def names(self):
        return [x[0] for x in self.sent]

    def test_classification(self):
        for task, kind in [("Review my tests", "review"), ("Teach torch shapes", "learn"),
                           ("Literature review on ASR", "research"), ("Fix Python", "code")]:
            self.assertEqual(relay.classify(task), kind)

    def test_preview_and_demo_never_launch_a_process(self):
        self.assertEqual(self.call("--team", "Compare speech datasets"), 0)
        self.assertIn("agy -> codex -> claude", self.out)
        self.assertEqual(self.call("--demo"), 0)
        self.assertIn("50%", self.out)
        relay.subprocess.run.assert_not_called()

    def test_full_chain_preserves_unicode_and_passes_both_drafts(self):
        task = 'Design "नागौर" vs नागपुर | $(echo test)'
        self.assertEqual(self.call("--team", "--run", task), 0)
        self.assertEqual(self.names(), ["agy", "codex", "claude"])
        self.assertEqual(self.sent[-1][1]["task"], task)
        self.assertEqual([x["text"] for x in self.sent[-1][1]["prior"]],
                         ["agy answer", "codex answer"])

    def test_critical_review(self):
        self.assertEqual(self.call("--review", "--run", "Design a study"), 0)
        self.assertEqual(self.names(), ["agy", "claude"])

    def test_host_excluded_and_stdin(self):
        with patch("sys.stdin", io.StringIO("Debug this metric")):
            self.assertEqual(self.call("--run", "--skip", "agy", "--review", "-"), 0)
        self.assertEqual(self.names(), ["codex", "claude"])
        self.assertEqual(self.sent[1][1]["prior"][0]["text"], "codex answer")

    def test_skip_conflicting_environment(self):
        os.environ["ANTHROPIC_API_KEY"] = "test-marker"
        self.assertEqual(self.call("--run", "Critique the paper"), 2)
        self.assertNotIn("test-marker", self.err)
        relay.subprocess.run.assert_not_called()
        self.assertEqual(self.call("--skip", "claude", "--run", "Critique the paper"), 0)
        self.assertEqual(self.names(), ["codex"])

    def test_missing_cli(self):
        relay.shutil.which.side_effect = lambda n: "/fake/claude" if n == "claude" else None
        self.assertEqual(self.call("--run", "--team", "Study"), 2)
        relay.subprocess.run.assert_not_called()
        self.assertEqual(self.call("--run", "Study"), 0)
        self.assertEqual(self.names(), ["claude"])

    def test_ambiguous_or_key_login_fails_closed(self):
        for name, kind in [("claude", "review"), ("codex", "code"), ("agy", "research")]:
            self.status[name] = result('{"authMethod":"api_key"}' if name == "claude" else "", code=0)
            self.assertEqual(self.call("--run", "--kind", kind, "Question"), 1)
        self.assertEqual(self.names(), [])

    def test_limit_then_review(self):
        self.queue = [result(stderr="ERROR: You've hit your usage limit", code=1)]
        self.assertEqual(self.call("--run", "--review", "Debug the scorer"), 0)
        self.assertEqual(self.names(), ["codex", "claude", "agy"])
        self.assertEqual(len(self.sent[2][1]["prior"]), 1)

    def test_json_limit(self):
        self.queue = [result('{"status":"ERROR","error":{"code":"RESOURCE_EXHAUSTED"}}', code=1)]
        self.assertEqual(self.call("--run", "Study ASR"), 0)
        self.assertEqual(self.names(), ["agy", "codex"])

    def test_all_limited_stops(self):
        self.queue = [result(stderr="HTTP 429 Too Many Requests", code=1)] * 3
        self.assertEqual(self.call("--run", "Design ASR pilot"), 1)
        self.assertEqual(self.names(), ["agy", "codex", "claude"])

    def test_no_replay_on_success_discussing_limits(self):
        self.queue = [result("HTTP 429 means too many requests.")]
        self.assertEqual(self.call("--run", "Explain HTTP 429"), 0)
        self.assertEqual(self.names(), ["codex"])

    def test_stop_on_timeout_bad_json_ambiguous_or_billing(self):
        for bad in [subprocess.TimeoutExpired("fake", 30), result("[]"), result('{"status":"SUCCESS"}'),
                    result(stderr="billing failed, quota exceeded", code=1),
                    result(stderr="Authentication failed", code=1), result(stderr="other error", code=1)]:
            self.queue = [bad]
            self.sent.clear()
            self.assertEqual(self.call("--run", "Study"), 1)
            self.assertEqual(self.names(), ["agy"])

    def test_missing_final_reviewer_keeps_draft(self):
        self.queue = [result("draft retained"), result('{"is_error":true,"result":"rate_limit_error"}')]
        self.assertEqual(self.call("--run", "--skip", "agy", "--review", "Code"), 1)
        self.assertIn("draft retained", self.out)
        self.assertIn("Incomplete", self.err)

    def test_prior_is_bounded(self):
        self.queue = [result("क" * 6100)]
        self.assertEqual(self.call("--run", "--review", "Implement"), 0)
        t = self.sent[1][1]["prior"][0]["text"]
        self.assertEqual(t, "क" * 5000 + " [truncated]")

    def test_mutually_exclusive_flags_and_size(self):
        for args in [("--run", "--demo"), ("--review", "--team", "hello"),
                     ("--run", "क" * 2001), ("--run", " ")]:
            with self.assertRaises(SystemExit):
                self.call(*args)
        relay.subprocess.run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
