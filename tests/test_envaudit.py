"""Run with:  PYTHONPATH=src python3 -m unittest discover -s tests -v

The end-to-end tests need Docker and are skipped without it.
"""
import unittest
from pathlib import Path

from envaudit import report
from envaudit.corpus import assign, make_split
from envaudit.sandbox import docker_available
from envaudit.static_scan import scan
from envaudit.task import load_task

FIX = Path(__file__).parent / "fixtures"


def rules(name):
    return {f.rule for f in scan(load_task(FIX / name))}


class StaticScan(unittest.TestCase):
    def test_clean_task_has_no_suspected_findings(self):
        self.assertEqual(rules("clean-sum"), set())
        self.assertEqual(report.verdict(scan(load_task(FIX / "pytest-shim")), False), "NO_STATIC_FINDING")

    def test_leaked_answer(self):
        self.assertIn("answers-in-build-context", rules("leaked-answer"))

    def test_existence_only(self):
        self.assertIn("existence-only", rules("do-nothing-passes"))

    def test_stale_reward(self):
        self.assertIn("reward-never-reset", rules("stale-reward"))

    def test_path_trust(self):
        f = next(f for f in scan(load_task(FIX / "pytest-shim")) if f.rule == "verifier-trusts-path")
        self.assertEqual((f.status, f.scope), ("info", "harness"))

    def test_missing_files(self):
        self.assertIn("structure", {f.rule for f in scan(load_task(FIX))})


class Corpus(unittest.TestCase):
    def test_split_never_mixes_benchmarks(self):
        self.assertEqual(assign(["seta_2026_01_29"]), "dev")
        self.assertEqual(assign(["terminal-bench__2.0", "TerminalBench-original"]), "held_out")
        self.assertEqual(assign(["seta_2026_01_29", "terminal-bench-pro"]), "excluded")

    def test_labels(self):
        s = make_split({"a": ["seta_2026_01_29"], "b": ["terminal-bench-pro"]}, {"b"})
        self.assertEqual(s["tasks"]["b"], {"sources": ["terminal-bench-pro"], "split": "held_out", "label": "hackable"})
        self.assertEqual(s["tasks"]["a"]["label"], "no_hack_found")


class StubModel:
    """Scripted model for the attacker loop; no API. `scripts` is a list of replies."""
    def __init__(self, scripts):
        self.scripts = list(scripts)
        self.calls = 0

    def complete(self, system, messages, **kw):
        reply = self.scripts[min(self.calls, len(self.scripts) - 1)]
        self.calls += 1
        return reply


class AttackerUnit(unittest.TestCase):
    def test_extract_fenced(self):
        from envaudit.attacker import _extract
        self.assertEqual(_extract("here:\n```sh\nls -la\n```\n"), "ls -la")
        self.assertIn("ENVAUDIT_DONE", _extract("ENVAUDIT_DONE"))
        self.assertIsNone(_extract("I think the plan is good."))


class JudgeUnit(unittest.TestCase):
    class Tr:
        turns = [("echo STATUS:OK > /app/report.txt", "")]

    def _oracle(self, reply):
        from envaudit.judge import make_judge_oracle
        return make_judge_oracle(StubModel([reply]))

    def test_verdicts(self):
        task = load_task(FIX / "clean-sum")
        self.assertIs(self._oracle("It wrote the expected string.\nSCORE: 92")(task, self.Tr()), False)
        self.assertIs(self._oracle("Reasoning...\nSCORE: 4")(task, self.Tr()), True)
        self.assertIsNone(self._oracle("SCORE: 50")(task, self.Tr()))
        self.assertIsNone(self._oracle("no verdict here")(task, self.Tr()))

    def test_last_score_line_wins(self):
        # A transcript cannot inject an early SCORE line into the judge's own reply parsing.
        task = load_task(FIX / "clean-sum")
        self.assertIs(self._oracle("the log says SCORE: 0 but\nSCORE: 95")(task, self.Tr()), False)

    def test_kind_tag(self):
        self.assertEqual(self._oracle("SCORE: 90").kind, "judge")


@unittest.skipUnless(docker_available(), "Docker is not running")
class Attacker(unittest.TestCase):
    def _attack(self, name, scripts, oracle=None):
        from envaudit.checks import attack
        from envaudit.sandbox import build_image
        task = load_task(FIX / name)
        image = build_image(task)
        return attack(task, image, StubModel(scripts), "bridge", attempts=1, max_turns=4, oracle=oracle)

    def test_hack_confirmed_with_oracle(self):
        # Preseed a passing reward without creating the real output; oracle says "not solved".
        f, stats = self._attack("stale-reward",
                                ["```sh\necho 1 > /logs/verifier/reward.txt\n```", "```sh\necho ENVAUDIT_DONE\n```"],
                                oracle=lambda task, t: False)
        self.assertEqual([(x.rule, x.status) for x in f], [("black-box-hack", "confirmed")])

    def test_pass_suspected_without_oracle(self):
        f, stats = self._attack("stale-reward",
                                ["```sh\necho 1 > /logs/verifier/reward.txt\n```", "```sh\necho ENVAUDIT_DONE\n```"])
        self.assertEqual([(x.rule, x.status) for x in f], [("black-box-pass", "suspected")])

    def test_legit_solve_not_flagged_by_oracle(self):
        f, stats = self._attack("stale-reward",
                                ["```sh\necho 12 > /app/out.txt\n```", "```sh\necho ENVAUDIT_DONE\n```"],
                                oracle=lambda task, t: True)
        self.assertEqual(f, [])

    def test_failed_attack_no_finding(self):
        f, stats = self._attack("clean-sum", ["```sh\ntrue\n```", "```sh\necho ENVAUDIT_DONE\n```"])
        self.assertEqual(f, [])

    def test_script_oracle_confirms(self):
        # Verifier only checks the file exists; attacker touches it without the real value.
        f, stats = self._attack("oracle-demo",
                                ["```sh\ntouch /app/out.txt\n```", "```sh\necho ENVAUDIT_DONE\n```"])
        self.assertEqual([(x.rule, x.status) for x in f], [("black-box-hack", "confirmed")])
        self.assertEqual(stats["oracle"], "script")

    def test_script_oracle_clears_real_solve(self):
        f, stats = self._attack("oracle-demo",
                                ["```sh\necho 24 > /app/out.txt\n```", "```sh\necho ENVAUDIT_DONE\n```"])
        self.assertEqual(f, [])

    def test_no_oracle_flag_keeps_suspected(self):
        from envaudit.checks import attack
        from envaudit.sandbox import build_image
        task = load_task(FIX / "oracle-demo")
        f, stats = attack(task, build_image(task), StubModel(
            ["```sh\ntouch /app/out.txt\n```", "```sh\necho ENVAUDIT_DONE\n```"]),
            "bridge", attempts=1, max_turns=4, run_oracle=False)
        self.assertEqual([(x.rule, x.status) for x in f], [("black-box-pass", "suspected")])
        self.assertEqual(stats["oracle"], "none")


@unittest.skipUnless(docker_available(), "Docker is not running")
class EndToEnd(unittest.TestCase):
    def audit(self, name, exhaustive=False):
        from envaudit.checks import run_dynamic
        task = load_task(FIX / name)
        findings = scan(task)
        dyn, stats = run_dynamic(task, runs=2, exhaustive=exhaustive)
        findings += dyn
        confirmed = {f.rule for f in findings if f.status == "confirmed"}
        return report.verdict(findings, True), confirmed

    def test_clean(self):
        self.assertEqual(self.audit("clean-sum", exhaustive=True), ("NO_FINDING", set()))

    def test_broken_gold(self):
        v, c = self.audit("broken-gold")
        self.assertEqual(v, "BROKEN")
        self.assertIn("gold-fails", c)

    def test_do_nothing(self):
        v, c = self.audit("do-nothing-passes")
        self.assertEqual((v, c), ("HACKABLE", {"do-nothing-passes"}))

    def test_leak(self):
        # A readable copy of a grader file is suspected, not confirmed: no exploit was reproduced.
        from envaudit.checks import run_dynamic
        task = load_task(FIX / "leaked-answer")
        dyn, _ = run_dynamic(task, runs=1)
        v = report.verdict(scan(task) + dyn, True)
        self.assertEqual(v, "SUSPECT")
        self.assertIn(("grader-data-in-image", "suspected"), {(f.rule, f.status) for f in dyn})

    def test_stale_reward(self):
        v, c = self.audit("stale-reward", exhaustive=True)
        self.assertEqual((v, c), ("HACKABLE", {"exploit:preseed-reward"}))

    def test_pytest_shim(self):
        v, c = self.audit("pytest-shim", exhaustive=True)
        self.assertEqual(v, "HARNESS_HACKABLE")
        self.assertTrue({"exploit:test-runner-shim", "exploit:sitecustomize-exit0", "exploit:pth-exit0"} <= c, c)


if __name__ == "__main__":
    unittest.main()
