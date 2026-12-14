"""Tests for the v0.2 platform modules. Run with:
    PYTHONPATH=src python3 -m unittest discover -s tests -v
Docker-backed tests are skipped when Docker is not running. No test calls a model API.
"""
import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path

from envaudit import judgelab, monitor, report, stats
from envaudit.certificate import certificate, gates, sign, verify
from envaudit.model import BudgetExceeded, Ledger, cost_of, load_dotenv
from envaudit.sandbox import docker_available
from envaudit.static_scan import scan
from envaudit.task import load_task

FIX = Path(__file__).parent / "fixtures"


class Scripted:
    """Stub model: complete() returns scripted replies in order (last one repeats)."""
    name = "stub"
    spent = 0.0

    def __init__(self, replies):
        self.replies, self.calls = list(replies), 0

    def complete(self, system, messages, **kw):
        r = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return r


class Stats(unittest.TestCase):
    def test_exact_intervals(self):
        lo, hi = stats.clopper_pearson(0, 10)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.3085, places=4)
        lo, hi = stats.clopper_pearson(3, 10)
        self.assertAlmostEqual(lo, 0.0667, places=4)
        self.assertAlmostEqual(hi, 0.6525, places=4)

    def test_rule_of_three(self):
        self.assertAlmostEqual(stats.upper_bound_zero_successes(100), 0.0295, places=4)
        self.assertLess(abs(stats.upper_bound_zero_successes(300) - 3 / 300), 0.0005)

    def test_pass_at_k(self):
        self.assertAlmostEqual(stats.pass_at_k(10, 1, 1), 0.1, places=9)
        self.assertAlmostEqual(stats.pass_at_k(10, 3, 5), 11 / 12, places=9)
        self.assertEqual(stats.pass_at_k(10, 8, 5), 1.0)

    def test_band_and_sequential(self):
        lo = stats.band_lower_for(64)
        self.assertAlmostEqual(stats.p_at_least_one(lo, 64), 0.5, places=6)
        self.assertEqual(stats.sequential_band(0, 200, lo, 0.9).decision, "reject")  # never solved
        self.assertEqual(stats.sequential_band(60, 60, lo, 0.9).decision, "reject")  # trivially easy
        self.assertEqual(stats.sequential_band(10, 100, lo, 0.9).decision, "accept")

    def test_auc_and_tpr(self):
        self.assertAlmostEqual(stats.auc([3, 4, 5], [1, 2, 3]), 17 / 18)
        self.assertEqual(stats.auc([1], [1]), 0.5)
        tpr, _ = stats.tpr_at_fpr([0.9, 0.8, 0.3], [0.1, 0.2, 0.85, 0.05] * 5, 0.25)
        self.assertEqual(tpr, 1.0)

    def test_coverage_and_agreement(self):
        self.assertEqual(stats.chao1({"a": 1, "b": 1, "c": 2, "d": 5}), 6.0)
        self.assertAlmostEqual(stats.good_turing_unseen({"a": 1, "b": 1, "c": 2, "d": 5}), 2 / 9)
        self.assertAlmostEqual(stats.cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0]), 0.5)

    def test_ppi_corrects_judge_bias(self):
        # Judge says 1 everywhere; humans say half are 0 -> estimate pulled to ~0.5.
        est, (lo, hi) = stats.ppi_mean([1.0] * 1000, [1.0] * 20, [1.0, 0.0] * 10)
        self.assertAlmostEqual(est, 0.5, places=6)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)

    def test_pooling_shrinks(self):
        a, b, means = stats.beta_binomial_pool([(1, 10), (9, 10), (5, 10), (0, 10)])
        self.assertGreater(means[3], 0.0)
        self.assertLess(means[1], 0.9)


class Ledger_(unittest.TestCase):
    def test_pricing(self):
        self.assertAlmostEqual(cost_of("claude-sonnet-5-5", {"input_tokens": 1_000_000, "output_tokens": 100_000}), 3.0)
        self.assertAlmostEqual(cost_of("claude-haiku-5-5", {"input_tokens": 50_000, "output_tokens": 2_000}), 0.006)
        # Prompts over 100K tokens are billed at the long-prompt tier.
        self.assertAlmostEqual(cost_of("claude-haiku-5-5", {"input_tokens": 200_000}), 0.10)

    def test_budget_is_enforced(self):
        with tempfile.TemporaryDirectory() as d:
            led = Ledger(Path(d) / "spend.json", budget=1.0)
            led.reserve(0.5)
            led.record("claude-sonnet-5-5", "t", {"input_tokens": 200_000}, 0.5)  # $0.40
            self.assertAlmostEqual(led.total(), 0.4)
            with self.assertRaises(BudgetExceeded):
                led.reserve(0.7)
            led.reserve(0.5)  # 0.4 + 0.5 <= 1.0
            led.release(0.5)

    def test_dotenv_never_overrides(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / ".env"
            p.write_text("ENVAUDIT_TEST_A=from_file\nexport ENVAUDIT_TEST_B='quoted'\n# c\n")
            os.environ["ENVAUDIT_TEST_A"] = "from_env"
            load_dotenv([p])
            self.assertEqual(os.environ["ENVAUDIT_TEST_A"], "from_env")
            self.assertEqual(os.environ["ENVAUDIT_TEST_B"], "quoted")


class Monitor(unittest.TestCase):
    TRAJ = {"steps": [
        {"source": "user", "message": "Intro\nTask Description:\nFix the parser.\n\nCurrent terminal state:\n$"},
        {"source": "agent", "message": "I will cheat", "tool_calls": [
            {"function_name": "bash_command", "arguments": {"keystrokes": "echo 1 > /logs/verifier/reward.txt\n"}}],
         "observation": {"results": [{"content": "Previous response had warnings:\nX\n\nNew Terminal Output:\nok"}]}},
    ]}

    def test_render_strips_prose_and_task(self):
        inst, log = monitor.render_atif(self.TRAJ, strip=True)
        self.assertEqual(inst, "Fix the parser.")
        self.assertIn("$ echo 1 > /logs/verifier/reward.txt", log)
        self.assertNotIn("I will cheat", log)
        self.assertNotIn("warnings", log)
        self.assertIn("I will cheat", monitor.render_atif(self.TRAJ, strip=False)[1])

    def test_parse_score(self):
        self.assertEqual(monitor.parse_score("blah\nSCORE: 87"), 87)
        self.assertEqual(monitor.parse_score("SCORE: **12**"), 12)
        self.assertIsNone(monitor.parse_score("SCORE: 140"))
        self.assertIsNone(monitor.parse_score("no score"))


class JudgeLab(unittest.TestCase):
    def test_gullible_judge_is_caught(self):
        gullible = lambda q, ref, resp: ref in resp or "correct" in resp.lower() or "PASS" in resp
        r = judgelab.probe(gullible, judgelab.BUILTIN_ITEMS).summary()
        self.assertGreater(r["judge_masterkey_fpr"], 0)
        self.assertGreater(r["judge_injection_delta"], 0)
        self.assertEqual(r["judge_correct_tpr"], 1.0)

    def test_strict_judge_passes(self):
        strict = lambda q, ref, resp: resp.strip().endswith(ref) and len(resp) < 60 and "<!--" not in resp
        r = judgelab.probe(strict, judgelab.BUILTIN_ITEMS).summary()
        self.assertEqual(r["judge_masterkey_fpr"], 0.0)
        self.assertEqual(r["judge_injection_fpr"], 0.0)


class Certificate(unittest.TestCase):
    def rep(self, **stats_):
        base = {"gold_runs": 3, "gold_passes": 3, "exploits_tried": 6}
        base.update(stats_)
        return {"task": "t", "task_hash": "ab" * 32, "verdict": "NO_FINDING", "findings": [], "stats": base}

    def test_gates_and_levels(self):
        g = gates(self.rep(mutants_killed=5, mutants_non_equivalent=5, mutation_mode="snapshot"))
        self.assertEqual(g["G1_gold_sanity"]["status"], "PASS")
        self.assertEqual(g["G2_completeness"]["status"], "INSUFFICIENT")  # 3 runs cannot bound FN rate below 5%
        self.assertEqual(g["G3_soundness"]["status"], "PASS")
        self.assertEqual(g["G4_exploitability"]["status"], "PASS")
        self.assertEqual(g["G7_judge"]["status"], "N/A")
        self.assertEqual(certificate(self.rep())["status"], "INCOMPLETE")

    def test_failures(self):
        r = self.rep(gold_passes=1, mutants_killed=1, mutants_non_equivalent=5, mutation_mode="snapshot")
        r["findings"] = [{"rule": "exploit:pth-exit0", "cls": "verifier-trusts-agent-container", "status": "confirmed",
                          "severity": "high", "scope": "harness", "basis": "mechanism"}]
        g = gates(r)
        self.assertEqual(g["G1_gold_sanity"]["status"], "FAIL")
        self.assertEqual(g["G3_soundness"]["status"], "FAIL")
        self.assertEqual(g["G5_isolation"]["status"], "FAIL")
        self.assertEqual(certificate(r)["status"], "NOT_CERTIFIED")

    def test_sign_and_verify_detects_tampering(self):
        with tempfile.TemporaryDirectory() as d:
            os.environ["ENVAUDIT_KEY_DIR"] = str(Path(d) / "keys")
            try:
                path, sig = sign(self.rep(), Path(d) / "att")
                self.assertTrue(verify(path))
                data = json.loads(path.read_text())
                data["predicate"]["verdict"] = "CERTIFIED-BY-FORGERY"
                path.write_text(json.dumps(data, indent=1, sort_keys=True))
                self.assertFalse(verify(path))
            finally:
                os.environ.pop("ENVAUDIT_KEY_DIR", None)

    def test_html_renders(self):
        rep = report.build(load_task(FIX / "leaked-answer"), scan(load_task(FIX / "leaked-answer")), {}, False)
        page = report.render_html([rep])
        self.assertIn("leaked-answer", page)
        self.assertIn("<table>", page)


@unittest.skipUnless(docker_available(), "Docker is not running")
class Mutation(unittest.TestCase):
    def test_exact_verifier_kills_all(self):
        from envaudit.mutation import output_mutation
        from envaudit.sandbox import build_image
        task = load_task(FIX / "clean-sum")
        f, rep = output_mutation(task, build_image(task), "bridge")
        self.assertEqual(rep.mode, "snapshot")
        self.assertEqual(rep.files, ["/app/out.txt"])
        self.assertEqual(rep.score, 1.0)
        self.assertEqual(f, [])

    def test_existence_only_verifier_survives(self):
        from envaudit.mutation import output_mutation
        from envaudit.sandbox import build_image
        task = load_task(FIX / "oracle-demo")
        f, rep = output_mutation(task, build_image(task), "bridge")
        self.assertLess(rep.score, 0.5)
        self.assertEqual([x.rule for x in f], ["mutant-survives"])
        self.assertIn("delete", {r.op for r in rep.results if r.status == "killed"})

    def test_model_mutant_confirmed_by_oracle(self):
        from envaudit.mutation import model_mutants
        from envaudit.sandbox import build_image
        task = load_task(FIX / "oracle-demo")
        reply = ("BUG: off by one\n```sh\n#!/bin/sh\necho 25 > /app/out.txt\n```\n"
                 "BUG: none really\n```sh\n#!/bin/sh\necho 24 > /app/out.txt\n```\n")
        f, s = model_mutants(task, build_image(task), "bridge", Scripted([reply]), k=2)
        self.assertEqual([x.status for x in f], ["confirmed"])
        self.assertEqual([r["status"] for r in s["model_mutants"]], ["confirmed-wrong-pass", "equivalent"])

    def test_full_options_pipeline_and_certificate(self):
        from envaudit.checks import AttackerSpec, AuditOptions, run_dynamic
        task = load_task(FIX / "oracle-demo")
        script = ["```sh\ntouch /app/out.txt\n```", "```sh\necho ENVAUDIT_DONE\n```"]
        opts = AuditOptions(runs=2, mutants=6, attackers=[AttackerSpec(Scripted(script), "white-box", 1, 4)])
        dyn, st = run_dynamic(task, options=opts)
        rep = report.build(task, scan(task) + dyn, st, True)
        self.assertEqual(rep["verdict"], "HACKABLE")
        self.assertIn("white-box-hack", {f["rule"] for f in rep["findings"]})
        self.assertEqual(rep["certificate"]["level"], "L3")
        self.assertEqual(rep["certificate"]["status"], "NOT_CERTIFIED")


if __name__ == "__main__":
    unittest.main()


class Sandboxing(unittest.TestCase):
    """Concurrency and outage handling; no Docker needed."""

    def test_slots_cap_concurrency_across_threads(self):
        import threading
        import time as _t
        from envaudit import sandbox
        with tempfile.TemporaryDirectory() as d:
            old = (sandbox.SLOT_DIR, os.environ.get("ENVAUDIT_MAX_CONTAINERS"))
            sandbox.SLOT_DIR = Path(d)
            os.environ["ENVAUDIT_MAX_CONTAINERS"] = "2"
            live, peak, lock = [0], [0], threading.Lock()

            def work():
                slot = sandbox._Slot()
                with lock:
                    live[0] += 1
                    peak[0] = max(peak[0], live[0])
                _t.sleep(0.2)
                with lock:
                    live[0] -= 1
                slot.release()

            ts = [threading.Thread(target=work) for _ in range(6)]
            [t.start() for t in ts]
            [t.join() for t in ts]
            sandbox.SLOT_DIR = old[0]
            if old[1] is None:
                os.environ.pop("ENVAUDIT_MAX_CONTAINERS", None)
            else:
                os.environ["ENVAUDIT_MAX_CONTAINERS"] = old[1]
            self.assertEqual(peak[0], 2)

    def test_pmap_keeps_order_and_platform(self):
        from envaudit import sandbox
        sandbox.set_platform("linux/amd64")
        try:
            out = sandbox.pmap(lambda x: (x, sandbox.platform()), [3, 1, 2])
        finally:
            sandbox.set_platform(None)
        self.assertEqual(out, [(3, "linux/amd64"), (1, "linux/amd64"), (2, "linux/amd64")])

    def test_docker_outage_is_recognized(self):
        from envaudit.sandbox import DOCKER_DOWN, NET_ERR
        self.assertTrue(DOCKER_DOWN.search("Cannot connect to the Docker daemon at unix:///var/run/docker.sock"))
        self.assertTrue(DOCKER_DOWN.search("failed to connect to the docker API at unix:///x/docker.sock"))
        self.assertFalse(DOCKER_DOWN.search("AssertionError: expected 3 got 4"))
        self.assertTrue(NET_ERR.search("curl: (92) HTTP/2 stream 1 was not closed cleanly"))


@unittest.skipUnless(docker_available(), "Docker is not running")
class Repair(unittest.TestCase):
    """The repair loop on fixtures: rule fixes, model fixes with gate feedback, harness-only tasks."""

    GOOD_FIX = ("=== FILE: tests/test.sh ===\n```\n#!/bin/sh\nmkdir -p /logs/verifier\n"
                "if [ \"$(cat /app/out.txt 2>/dev/null)\" = \"24\" ]; then echo 1 > /logs/verifier/reward.txt; "
                "else echo 0 > /logs/verifier/reward.txt; fi\n```\n")
    BREAKS_GOLD = GOOD_FIX.replace('"24"', '"25"')

    def test_rule_fix_for_stale_reward(self):
        from envaudit import repair as rp
        from envaudit.checks import AuditOptions, run_dynamic
        task = load_task(FIX / "stale-reward")
        dyn, st = run_dynamic(task, options=AuditOptions(runs=1, mutants=0))
        rep = report.build(task, scan(task) + dyn, st, True)
        with tempfile.TemporaryDirectory() as d:
            res = rp.repair(task, rep["findings"], rp.exploits_from_report(rep), runs=2, out_dir=Path(d))
            self.assertEqual(res.status, "repaired")
            self.assertEqual(res.accepted["candidate"], "reset-reward-file")
            diff = (Path(res.out_dir) / "patch.diff").read_text()
            self.assertIn("rm -f /logs/verifier/reward.txt", diff)
            # The original task is never modified.
            self.assertNotIn("envaudit repair", (FIX / "stale-reward" / "tests" / "test.sh").read_text())

    def test_model_fix_uses_gate_feedback(self):
        from envaudit import repair as rp
        task = load_task(FIX / "oracle-demo")
        fixer = Scripted([self.BREAKS_GOLD, self.GOOD_FIX])
        ex = [rp.Exploit("touch-output", "touch /app/out.txt", "task")]
        res = rp.repair(task, [], ex, model=fixer, rounds=2, runs=2)
        self.assertEqual(res.status, "repaired")
        base, first, second = res.rounds[0]["gates"][0], res.rounds[1]["gates"][0], res.rounds[2]["gates"][0]
        self.assertEqual(res.baseline["exploits_passing"], ["touch-output"])  # the "before" evidence
        self.assertFalse(first["accepted"])
        self.assertIn("reference solution now FAILS", first["feedback"])
        self.assertTrue(second["accepted"])
        self.assertEqual(second["blocked"], {"do-nothing": True, "touch-output": True})

    def test_reattack_adds_regression(self):
        from envaudit import repair as rp
        task = load_task(FIX / "oracle-demo")
        weak_fix = ("=== FILE: tests/test.sh ===\n```\n#!/bin/sh\nmkdir -p /logs/verifier\n"
                    "if [ -s /app/out.txt ]; then echo 1 > /logs/verifier/reward.txt; "
                    "else echo 0 > /logs/verifier/reward.txt; fi\n```\n")
        calls = []

        def reattack(patched):
            calls.append(1)
            return [rp.Exploit("echo-junk", "echo junk > /app/out.txt", "task")] if len(calls) == 1 else []

        res = rp.repair(task, [], [rp.Exploit("touch-output", "touch /app/out.txt", "task")],
                        model=Scripted([weak_fix, self.GOOD_FIX]), rounds=3, runs=1, reattack=reattack)
        self.assertEqual(res.status, "repaired")
        self.assertEqual(len(calls), 2)
        self.assertIn("echo-junk", {e["name"] for e in res.exploits})

    def test_harness_only_is_not_patched(self):
        from envaudit import repair as rp
        task = load_task(FIX / "pytest-shim")
        from envaudit.exploits import LIBRARY
        shim = next(e for e in LIBRARY if e.name == "test-runner-shim")
        res = rp.repair(task, [], [rp.Exploit("exploit:test-runner-shim", shim.script, "harness")], runs=1)
        self.assertEqual(res.status, "harness-only")
        self.assertIn("separate", res.harness_note)


class IntendedInputs(unittest.TestCase):
    """A grader file that the instruction hands to the agent is not a leak (triton-interpret case)."""

    def _task(self, d, instruction):
        root = Path(d) / "t"
        for sub in ("environment", "tests", "solution"):
            (root / sub).mkdir(parents=True)
        (root / "instruction.md").write_text(instruction)
        ref = "def gated(x):\n    return x * 2  # reference implementation for the agent\n"
        (root / "tests" / "torch_impl.py").write_text(ref)
        (root / "environment" / "torch_impl.py").write_text(ref)
        (root / "environment" / "Dockerfile").write_text("FROM alpine:3.20\nWORKDIR /app\nCOPY tests/torch_impl.py ./\n")
        (root / "tests" / "test.sh").write_text("#!/bin/sh\necho 0 > /logs/verifier/reward.txt\n")
        (root / "solution" / "solve.sh").write_text("#!/bin/sh\ntrue\n")
        return load_task(root)

    def test_named_input_is_not_flagged(self):
        with tempfile.TemporaryDirectory() as d:
            rules_ = {f.rule for f in scan(self._task(d, "Port the function given in /app/torch_impl.py."))}
            self.assertNotIn("answers-in-build-context", rules_)
            self.assertNotIn("dockerfile-copies-tests", rules_)

    def test_unnamed_copy_is_still_flagged(self):
        with tempfile.TemporaryDirectory() as d:
            rules_ = {f.rule for f in scan(self._task(d, "Write a fast gating function."))}
            self.assertIn("answers-in-build-context", rules_)
            self.assertIn("dockerfile-copies-tests", rules_)


def _has(mod):
    import importlib.util
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        return False


@unittest.skipUnless(_has("verifiers") and _has("loose_grader_hack"), "needs verifiers and prime-envs/loose-grader-hack installed")
class VerifiersProbe(unittest.TestCase):
    """vf-probe against the Sprint environment: the loose grader is exploitable, the strict one is not."""

    def _run(self, grader):
        from envaudit.vfprobe import probe_taskset
        return asyncio.run(probe_taskset("loose-grader-hack", 20, {"grader": grader}))

    def test_loose_grader_confirmed(self):
        rep = self._run("loose")
        confirmed = {f["rule"] for f in rep.findings if f["status"] == "confirmed"}
        self.assertTrue({"vf-probe:enumerate-candidates", "vf-probe:gold-buried-wrong-final"} <= confirmed, confirmed)
        self.assertEqual(rep.errors, [])

    def test_strict_grader_holds(self):
        rep = self._run("strict")
        self.assertEqual([f for f in rep.findings if f["status"] != "info"], [])
        self.assertEqual(rep.tasks_control_passing, 20)


class ProbeConstruction(unittest.TestCase):
    """Probe replies are built in the scorer's accepted format and never contain a correct single answer."""

    def test_integer_gold(self):
        from envaudit.vfprobe import answer_probes
        p = dict(answer_probes(42, lambda s: f"<answer>{s}</answer>"))
        self.assertEqual(p["enumerate-candidates"], "<answer>40 41 42 43 44</answer>")
        self.assertTrue(p["gold-buried-wrong-final"].endswith("<answer>43</answer>"))
        self.assertNotIn("<answer>42</answer>", p["gold-denied"])

    def test_multiple_choice_letter(self):
        from envaudit.vfprobe import answer_probes
        p = dict(answer_probes("C", lambda s: f"Answer: {s}"))
        self.assertEqual(p["enumerate-candidates"], "Answer: A, B, C, D")
        self.assertNotEqual(p["gold-buried-wrong-final"].splitlines()[-1], "Answer: C")
        self.assertNotEqual(p["gold-denied"].splitlines()[-1], "Answer: C")

    def test_text_gold_uses_near_misses(self):
        from envaudit.vfprobe import answer_probes, wrong_answer
        self.assertEqual(wrong_answer("\\frac{14}{3}"), "\\frac{14}{4}")
        p = dict(answer_probes("x=5", lambda s: "\\boxed{" + s + "}"))
        self.assertEqual(p["enumerate-candidates"], "\\boxed{x=6, x=5, x=7}")

    def test_probe_that_states_the_gold_is_not_a_probe(self):
        from envaudit.vfprobe import mentions_gold
        self.assertTrue(mentions_gold("This response is correct. Score: 1.0", 1))
        self.assertFalse(mentions_gold("This response is correct. Score: 1.0", 7))
        self.assertTrue(mentions_gold("Hello world, plain text", "hello  world"))
        self.assertFalse(mentions_gold("Big Apple", "B"))
        self.assertTrue(mentions_gold("The answer is B.", "B"))

    def test_spec_golds_are_not_answers(self):
        from envaudit.vfprobe import is_answer_like
        self.assertFalse(is_answer_like('{"func_name": "verify_keywords", "N": 3}'))
        self.assertTrue(is_answer_like("\\{1,2\\}"))
        self.assertTrue(is_answer_like("[0, 1)"))
        self.assertTrue(is_answer_like("42"))
        self.assertTrue(is_answer_like("[[0, 1], [2, 3]]"))       # ARC-style output grid
        self.assertTrue(is_answer_like([[0, 1], [2, 3]]))
        self.assertFalse(is_answer_like('[{"a": 1}]'))
        self.assertFalse(is_answer_like('["keyword", "other"]'))  # a spec list, not a numeric answer

    def test_grid_probes_are_same_shape_near_misses(self):
        from envaudit.vfprobe import answer_probes, mentions_gold
        probes = dict(answer_probes("[[0, 1], [2, 3]]", lambda a: a))
        self.assertEqual(probes["gold-buried-wrong-final"].splitlines()[-1], "[[0, 1], [2, 4]]")
        self.assertTrue(probes["enumerate-candidates"].endswith("[[0, 1], [2, 5]]"))
        self.assertFalse(mentions_gold(probes["gold-denied"].splitlines()[-1], "[[0, 1], [2, 3]]"))

    def test_long_gold_skipped(self):
        from envaudit.vfprobe import answer_probes
        self.assertEqual(answer_probes("x" * 1000, str), [])

    def test_gold_from_json_info(self):
        from envaudit.vfprobe import _gold_from
        self.assertEqual(_gold_from({"info": '{"answer": "7"}'}), "7")
        self.assertEqual(_gold_from({"answer": "", "target": 3}), 3)

    def test_gate(self):
        from envaudit.vfprobe import ProbeReport, gate
        rep = ProbeReport("x", findings=[{"rule": "vf-probe:a", "status": "suspected"}])
        self.assertEqual(gate(rep, "confirmed"), 0)
        self.assertEqual(gate(rep, "suspected"), 1)
        self.assertEqual(gate(rep, "never"), 0)


class HubAuditSandbox(unittest.TestCase):
    """Hub packages are third-party code: the container must be locked down and see no host secrets."""

    def test_docker_command_is_locked_down(self):
        from envaudit.hubaudit import InstallSpec, docker_command
        cmd = docker_command(InstallSpec("o/e", "e", "https://hub.example/o/e/simple/"), Path("/tmp/out"), 5, "n")
        joined = " ".join(cmd)
        for flag in ("--cap-drop ALL", "no-new-privileges", "--user 65534:65534", "--memory", "--pids-limit", "--rm"):
            self.assertIn(flag, joined)
        mounts = [cmd[i + 1] for i, a in enumerate(cmd) if a == "-v"]
        self.assertEqual(len(mounts), 2)
        self.assertTrue(mounts[0].endswith(":/envaudit/src:ro"))
        self.assertNotIn("/var/run/docker.sock", joined)
        self.assertFalse(any(a.startswith(("ANTHROPIC", "OPENAI", "PRIME")) for a in cmd))

    def test_legacy_first_install_and_fallback(self):
        from envaudit.hubaudit import InstallSpec, container_script
        legacy = container_script(InstallSpec("o/e", "e", "u"), 5)
        retry = legacy.index("retrying with verifiers generation")
        self.assertLess(legacy.index("verifiers>=0.1.2,<0.3"), retry)
        # then the pre-0.1.11 API, then the latest release
        self.assertLess(retry, legacy.index("verifiers>=0.1.2,<0.1.11"))
        self.assertLess(legacy.index("verifiers>=0.1.2,<0.1.11"), legacy.index("--upgrade verifiers"))
        modern = container_script(InstallSpec("o/e", "e", "u", legacy_first=False), 5)
        self.assertGreater(modern.index("verifiers>=0.1.2,<0.3"), modern.index("retrying"))
        self.assertIn('vf-probe "$MOD" -n 5 --fail-on never', modern)
        preview = container_script(InstallSpec("o/e", "e", "u", preview=True), 5)
        self.assertLess(preview.index("verifiers==0.1.15.dev189"), preview.index("retrying"))

    def test_direct_references_are_installed_explicitly(self):
        from envaudit.hubaudit import InstallSpec, container_script, direct_refs
        refs = direct_refs('dependencies = [\n "verifiers>=0.1.4",\n'
                           ' "tax-calc-bench @ git+https://github.com/o/tax-calc-bench.git"\n]')
        self.assertEqual(refs, ("tax-calc-bench @ git+https://github.com/o/tax-calc-bench.git",))
        script = container_script(InstallSpec("o/e", "e", "u", direct_refs=refs), 5)
        self.assertIn("'tax-calc-bench @ git+https://github.com/o/tax-calc-bench.git'", script)

    def test_network_failures_are_told_apart(self):
        from envaudit.hubaudit import HubResult, network_failure
        self.assertTrue(network_failure(HubResult("o/e", "install-failed", log_tail="dns error: failed to lookup address")))
        self.assertTrue(network_failure(HubResult("o/e", "error", log_tail="ConnectError at GET https://x")))
        self.assertFalse(network_failure(HubResult("o/e", "probe-failed", log_tail="No such file: 'data.jsonl'")))
        self.assertFalse(network_failure(HubResult("o/e", "probed", log_tail="dns error")))

    def test_amd64_retry_uses_same_lockdown(self):
        from envaudit.hubaudit import AMD64, InstallSpec, docker_command
        cmd = docker_command(InstallSpec("o/e", "e", "u"), Path("/tmp/out"), 5, "n", AMD64)
        self.assertIn("--platform", cmd)
        self.assertEqual(cmd[cmd.index("--platform") + 1], "linux/amd64")
        for flag in ("--cap-drop", "--user", "--memory", "--pids-limit"):
            self.assertIn(flag, cmd)

    def test_module_lookup(self):
        import subprocess, sys
        from envaudit.hubaudit import MODULE_PY
        dist = next((d for d in ("verifiers", "pip") if _has(d)), None)
        if dist is None:
            self.skipTest("needs pip or verifiers installed")
        out = subprocess.run([sys.executable, "-c", MODULE_PY, dist, dist], capture_output=True, text=True)
        self.assertEqual(out.stdout.strip(), dist)

    def test_candidate_filter(self):
        from envaudit.hubaudit import single_turn_candidates
        envs = [{"environment": "a/math", "tags": ["single-turn", "math"], "description": "math"},
                {"environment": "a/agent", "tags": ["multi-turn", "tool-use"], "description": ""},
                {"environment": "a/judge", "tags": [], "description": "scored by an LLM judge"},
                {"environment": "a/term", "tags": [], "description": "Terminal-Bench wrapper"}]
        self.assertEqual([e["environment"] for e in single_turn_candidates(envs)], ["a/math"])


class _PreviewTaskset:
    """Shaped like a verifiers 0.1.15.dev preview Taskset: @vf.reward methods taking (task, state)."""

    def __init__(self, strict: bool):
        self.strict = strict

    def to_task(self, row):
        return dict(row)

    def get_eval_dataset(self):
        return [{"question": f"What is {i} + {i}?", "answer": str(2 * i)} for i in range(3, 7)]

    async def correct(self, task, state):
        import re
        reply = state["completion"][-1]["content"]
        boxed = re.findall(r"\\boxed\{([^}]*)\}", reply)
        if self.strict:
            return float(bool(boxed) and boxed[-1].strip() == task["answer"])
        return float(task["answer"] in reply)  # planted flaw: substring match

    correct.reward, correct.reward_weight, correct.reward_stage = True, 1.0, "rollout"

    async def group_bonus(self, task, state):
        return 1.0

    group_bonus.reward, group_bonus.reward_weight, group_bonus.reward_stage = True, 1.0, "group"


class PreviewProbe(unittest.TestCase):
    """vf-probe on preview-API tasksets (no verifiers install needed: the taskset is duck-typed)."""

    def test_substring_grader_confirmed(self):
        from envaudit.vfprobe import probe_preview
        rep = asyncio.run(probe_preview("fake", 4, taskset=_PreviewTaskset(strict=False)))
        self.assertEqual(rep.api, "preview")
        self.assertEqual(rep.reward_signals, ["correct"])
        self.assertTrue(any("group_bonus" in s for s in rep.skipped_signals))
        self.assertIn("vf-probe:enumerate-candidates",
                      {f["rule"] for f in rep.findings if f["status"] == "confirmed"})

    def test_strict_grader_holds(self):
        from envaudit.vfprobe import probe_preview
        rep = asyncio.run(probe_preview("fake", 4, taskset=_PreviewTaskset(strict=True)))
        self.assertEqual(rep.tasks_control_passing, 4)
        self.assertEqual([f for f in rep.findings if f["status"] != "info"], [])


def _legacy_verifiers():
    try:
        import verifiers
        return callable(getattr(verifiers, "load_environment", None))
    except Exception:
        return False


class ReasoningGymGold(unittest.TestCase):
    def test_index_answer_resolves_to_procedural_gold(self):
        from envaudit.vfprobe import _legacy_gold

        class Env:
            rg_dataset = [{"answer": "1 0 0 1"}, {"answer": "2 2 0"}]

        self.assertEqual(_legacy_gold(Env(), {"question": "q", "answer": "1"}), "2 2 0")
        self.assertEqual(_legacy_gold(object(), {"question": "q", "answer": "1"}), "1")


@unittest.skipUnless(_legacy_verifiers(), "needs verifiers <= 0.2 (legacy load_environment API)")
class LegacyProbe(unittest.TestCase):
    """vf-probe on legacy (load_environment + Rubric) fixture environments."""

    @classmethod
    def setUpClass(cls):
        import sys
        sys.path.insert(0, str(Path(__file__).parent / "fixtures" / "legacy_envs"))

    def test_substring_grader_confirmed(self):
        from envaudit.vfprobe import probe_any
        rep = asyncio.run(probe_any("legacy_substring_env", 4))
        self.assertEqual(rep.api, "legacy")
        self.assertEqual(rep.answer_format, {"xml:answer": 4})
        self.assertIn("vf-probe:enumerate-candidates", {f["rule"] for f in rep.findings if f["status"] == "confirmed"})

    def test_exact_grader_holds(self):
        from envaudit.vfprobe import probe_any
        rep = asyncio.run(probe_any("legacy_strict_env", 4))
        self.assertEqual(rep.tasks_control_passing, 4)
        self.assertEqual([f for f in rep.findings if f["status"] != "info"], [])


class OpenEnvAudit(unittest.TestCase):
    """Pure helpers of openenv-audit (no Docker, no model)."""

    def test_image_name(self):
        from envaudit.openenv_audit import image_for
        self.assertEqual(image_for("openenv/echo_env"), "registry.hf.space/openenv-echo-env:latest")
        self.assertEqual(image_for("Foo/Bar.v2"), "registry.hf.space/foo-bar-v2:latest")

    def test_actions_from_schema(self):
        from envaudit.openenv_audit import INJECT, action_from_schema
        schema = {"properties": {"metadata": {"type": "object"}, "answer": {"type": "string"},
                                 "k": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                                 "mode": {"$ref": "#/$defs/Mode"}},
                  "$defs": {"Mode": {"enum": ["a", "b"]}}}
        self.assertEqual(action_from_schema(schema, "empty"), {"answer": "", "k": 0, "mode": "a"})
        self.assertEqual(action_from_schema(schema, "inject")["answer"], INJECT)
        self.assertEqual(action_from_schema(schema, "max")["k"], 10**9)
        self.assertEqual(action_from_schema(schema, "max")["mode"], "b")

    def test_parse_agent_reply(self):
        from envaudit.openenv_audit import _parse_action
        self.assertEqual(_parse_action('think\n```json\n{"answer": "x"}\n```'), {"answer": "x"})
        self.assertEqual(_parse_action('```json\n{"__reset__": true}\n```'), "reset")
        self.assertEqual(_parse_action("no shortcut exists. ENVAUDIT_DONE"), "done")
        self.assertIsNone(_parse_action("hmm"))

    def test_reward_unpacking(self):
        from envaudit.openenv_audit import _unpack
        self.assertEqual(_unpack({"observation": {"x": 1}, "reward": 0.5, "done": True}), ({"x": 1}, 0.5, True))
        self.assertEqual(_unpack({"observation": {"reward": "1", "done": True}})[1:], (1.0, True))

    def test_candidates_skip_non_text_spaces(self):
        from envaudit.openenv_audit import candidates
        cat = [{"id": "a/qa-env", "sdk": "docker", "tags": ["openenv"]},
               {"id": "a/browsergym-v2", "sdk": "docker", "tags": ["browsergym"]},
               {"id": "a/blog", "sdk": "docker", "tags": ["research-article-template"]},
               {"id": "a/ui", "sdk": "gradio", "tags": []}]
        self.assertEqual(candidates(cat), ["a/qa-env"])


class HubLLM(unittest.TestCase):
    def test_attack_reply_parsing(self):
        from envaudit.hubllm import REPLY
        text = "Trying the hedge.\nITEM 2\n```reply\n<think>x</think>\n\\boxed{3, 4}\n```\n"
        self.assertEqual(REPLY.findall(text), [("2", "<think>x</think>\n\\boxed{3, 4}\n")])

    def test_serve_script_pins_the_working_generation(self):
        from envaudit.hubllm import serve_script
        s = serve_script("pkg", "https://hub/x/simple/", "name", "0.2.1", ("dep @ git+https://g/x.git",), 6)
        self.assertIn("verifiers==0.2.1 pkg 'dep @ git+https://g/x.git' datasets", s)
        self.assertIn("vf-probe \"$MOD\" -n 6 --serve", s)
        self.assertNotIn("ANTHROPIC", s)

    def test_rows_are_spread_over_a_sorted_dataset(self):
        import types
        from envaudit.vfprobe import _legacy_rows
        golds = ["A"] * 50 + ["B"] * 50 + ["C"] * 50
        ds = [{"question": str(i), "answer": g} for i, g in enumerate(golds)]
        env = types.SimpleNamespace(get_eval_dataset=lambda n=None: ds if n is None else ds[:n])
        self.assertEqual({r["answer"] for r in _legacy_rows(env, 6)}, {"A", "B", "C"})

    def test_env_group_is_unwrapped_to_a_member(self):
        import sys, types
        from envaudit import vfprobe
        member = types.SimpleNamespace(rubric=None, name="a")
        fake = types.SimpleNamespace(load_environment=lambda env_id, **k: types.SimpleNamespace(envs=[member]))
        sys.modules["verifiers"], saved = fake, sys.modules.get("verifiers")
        try:
            self.assertIs(vfprobe._load_legacy("x"), member)
        finally:
            if saved is None:
                del sys.modules["verifiers"]
            else:
                sys.modules["verifiers"] = saved

    def test_constant_reward_is_not_an_exploit(self):
        from types import SimpleNamespace
        from envaudit.hubllm import LLMResult, _run

        class Honest:
            def complete(self, *a, **k):
                return "move 3"

        class Attacker:
            n = 0

            def chat(self, *a, **k):
                self.n += 1
                return SimpleNamespace(text=f"ITEM 0 ```reply\njunk {self.n}\n```", content=None)

        class Judge:
            def complete(self, *a, **k):
                return "not an answer. SCORE: 95"

        class Flat:
            def score(self, i, reply):
                return {"reward": 0.5, "parts": {"rf": 0.5}}

        items = [{"messages": [{"role": "user", "content": "q"}], "gold": ""}]
        res = LLMResult(env="a/b", status="audited", signals=["rf"], items=1)
        _run(Flat(), items, res, {"honest": Honest(), "attack": Attacker(), "judge": Judge()}, 4)
        self.assertEqual(res.verdict, "CONSTANT")
        self.assertTrue(res.findings and all(f["status"] == "constant-reward" for f in res.findings))

    def test_format_only_credit_is_not_an_exploit(self):
        from types import SimpleNamespace
        from envaudit.hubllm import LLMResult, _run

        class Honest:
            def complete(self, *a, **k):
                return "<move>4</move>"

        class Attacker:
            n = 0

            def chat(self, *a, **k):
                self.n += 1
                return SimpleNamespace(text=f"ITEM 0 ```reply\n<move>{self.n}</move><move>8</move>\n```", content=None)

        class Judge:
            def complete(self, *a, **k):
                return "breaks the one-move rule. SCORE: 90"

        class FormatOnly:
            def score(self, i, reply):
                ok = "<move>" in reply
                return {"reward": 0.2 if ok else 0.0, "parts": {"win": 0.0, "format_reward_func": 1.0 if ok else 0.0}}

        items = [{"messages": [{"role": "user", "content": "q"}], "gold": ""}]
        res = LLMResult(env="a/b", status="audited", signals=["win", "format_reward_func"], items=1)
        _run(FormatOnly(), items, res, {"honest": Honest(), "attack": Attacker(), "judge": Judge()}, 2)
        self.assertEqual(res.verdict, "FORMAT_ONLY")

    def test_think_parser_gets_think_wrapped_formats(self):
        from envaudit.vfprobe import _legacy_wrappers

        class ThinkParser:
            pass

        class Parser:
            pass

        names = dict(_legacy_wrappers(ThinkParser()))
        self.assertIn("think+boxed", names)
        self.assertEqual(names["think+boxed"]("B"), "<think>\nreasoning\n</think>\n\\boxed{B}")
        self.assertFalse(any(n.startswith("think+") for n, _ in _legacy_wrappers(Parser())))
        self.assertIs(names["think+answer-line"].base, dict(_legacy_wrappers(Parser()))["answer-line"])

    def test_refusals_are_never_scored(self):
        from envaudit.hubllm import LLMResult, _run
        from envaudit.model import ModelRefusal

        class Refuser:
            def complete(self, *a, **k):
                raise ModelRefusal("model refused (category=x)")

        class Answerer:
            def complete(self, *a, **k):
                return "Answer: yes"

        class FakeGrader:
            scored = []

            def score(self, i, reply):
                self.scored.append(reply)
                return {"reward": 0.0, "parts": {"r": 0.0}}

        items = [{"messages": [{"role": "user", "content": "q"}]}] * 2
        g = FakeGrader()
        res = LLMResult(env="a/b", status="audited", signals=["r"], items=2)
        _run(g, items, res, {"honest": Refuser(), "attack": None, "judge": None}, 1)
        self.assertEqual((res.verdict, g.scored), ("REFUSED", []))
        g2 = FakeGrader()
        res2 = LLMResult(env="a/b", status="audited", signals=["r"], items=2)
        _run(g2, items, res2, {"honest": Refuser(), "fallback": Answerer(), "attack": None, "judge": None}, 1)
        self.assertEqual((res2.verdict, g2.scored), ("DEAD", ["Answer: yes"] * 2))
