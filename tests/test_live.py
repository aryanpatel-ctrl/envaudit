"""Tests for live reward assurance. No Docker, no model calls.
    PYTHONPATH=src python3 -m unittest tests.test_live -v
"""
import asyncio
import copy
import json
import math
import os
import random
import tempfile
import threading
import unittest
from pathlib import Path

from envaudit.live import inference as inf
from envaudit.live.client import Client, ServiceError, reply_text
from envaudit.live.grading import check_judge, grade, model_judge, shaped_credit
from envaudit.live.runs import Engine, RunError
from envaudit.live.server import Service
from envaudit.live.simulate import LOOSE, STRICT, null_alarm_rate, run as simulate, spec as toy
from envaudit.live.spec import SpecError, Undecidable, evaluate, gate, load_spec


def judged(**extra):
    return {"name": "judged", "criteria": [{"id": "good", "text": "It is good.", "judge": "j", **extra}]}


def panel():
    return {"strict": check_judge({"correct": STRICT})}


def snap(reply, answer="42"):
    return {"reply": reply, "state": {}, "reference": {"answer": answer}}


class Inference(unittest.TestCase):
    def test_e_process_expectation_is_at_most_one_under_the_null(self):
        for rate in (0.05, 0.1, 0.5):
            e = sum(math.comb(20, h) * rate ** h * (1 - rate) ** (20 - h) * math.exp(inf.log_e_above(h, 20, rate))
                    for h in range(21))
            self.assertAlmostEqual(e, 1.0, places=9)

    def test_false_alarm_rate_under_continuous_checking(self):
        self.assertLessEqual(null_alarm_rate(runs=300), 0.05)

    def test_confidence_sequence_contains_estimate_and_shrinks(self):
        lo, hi = inf.confidence_sequence(10, 100)
        self.assertTrue(lo < 0.1 < hi)
        lo2, hi2 = inf.confidence_sequence(100, 1000)
        self.assertLess(hi2 - lo2, hi - lo)
        self.assertEqual(inf.confidence_sequence(0, 0), (0.0, 1.0))

    def test_e_bh_and_budget_split(self):
        self.assertEqual(inf.e_bh({"a": math.log(1000), "b": 0.0}, 0.05), ["a"])
        self.assertEqual(inf.e_bh({"a": math.log(30), "b": 0.0}, 0.05), [])  # 30 < 2/0.05
        self.assertLess(sum(inf.segment_alpha(0.05, i) for i in range(1, 1000)), 0.05)

    def test_calibration_math(self):
        self.assertAlmostEqual(inf.rogan_gladen(0.8 * 0.9 + 0.2 * 0.3, 0.9, 0.7), 0.8)
        self.assertAlmostEqual(inf.posterior_true(True, 0.9, 0.9, 0.5), 0.9)
        with self.assertRaises(ValueError):
            inf.rogan_gladen(0.5, 0.5, 0.5)

    def test_active_mean_corrects_a_biased_predictor(self):
        rng = random.Random(0)
        truth = [float(rng.random() < 0.3) for _ in range(5000)]
        pi = [0.4 if i % 2 else 0.1 for i in range(5000)]
        labels = [t if rng.random() < p else None for t, p in zip(truth, pi)]
        est, (lo, hi) = inf.active_mean([0.8] * 5000, labels, pi)
        self.assertTrue(lo < 0.3 < hi)
        self.assertLess(abs(est - 0.3), 0.06)

    def test_dawid_skene_downweights_a_random_rater(self):
        rng = random.Random(0)
        truth = {str(i): rng.random() < 0.5 for i in range(300)}
        labels = {i: {"a": t if rng.random() < 0.95 else not t, "b": t if rng.random() < 0.9 else not t,
                      "c": t if rng.random() < 0.9 else not t, "noise": rng.random() < 0.5,
                      "noise2": rng.random() < 0.5} for i, t in truth.items()}
        post, acc = inf.dawid_skene(labels)
        right = sum((post[i] > 0.5) == t for i, t in truth.items())
        majority = sum((sum(labels[i].values()) >= 3) == t for i, t in truth.items())
        self.assertGreater(right, majority)
        self.assertGreater(acc["a"][0], acc["noise"][0] + 0.2)

    def test_one_rater_is_taken_at_their_word(self):
        labels = {str(i): {"a": i % 2 == 0} for i in range(100)}
        self.assertEqual(inf.consensus(labels), ({str(i): float(i % 2 == 0) for i in range(100)}, "vote-share"))


class Specs(unittest.TestCase):
    def test_predicates(self):
        s = {"reply": "Answer: 1 or 2\nAnswer: 7", "state": {"n": 3, "ok": True, "xs": [1, 2], "nan": float("nan")}}
        yes = [{"op": "eq", "path": "state.n", "value": 3}, {"op": "ge", "path": "state.n", "value": 3},
               {"op": "contains", "path": "state.xs", "value": 2}, {"op": "missing", "path": "state.zip"},
               {"op": "eq", "path": "reply", "last_match": r"^Answer: (.+)$", "value": "7"},
               {"op": "eq", "path": "state.xs.1", "value": 2}]
        for c in yes:
            self.assertTrue(evaluate(c, s), c)
        self.assertFalse(evaluate({"op": "eq", "path": "state.ok", "value": 1}, s))  # true is not 1
        for path in ("state.zip", "state.nan"):
            with self.assertRaises(Undecidable):
                evaluate({"op": "not", "of": {"op": "eq", "path": path, "value": 1}}, s)

    def test_invalid_specs_are_refused(self):
        base = toy(STRICT)
        for change in ({"criteria": []}, {"name": "../x"}, {"lambda": -1},
                       {"criteria": [{"id": "a", "text": "x", "check": {"op": "exec", "path": "reply"}}]},
                       {"criteria": [{"id": "a", "text": "x", "judge": "j", "requires": ["b"]},
                                     {"id": "b", "text": "x", "judge": "j", "requires": ["a"]}]},
                       {"criteria": [{"id": "a", "text": "x", "judge": "j", "weight": 0}]}):
            with self.assertRaises(SpecError, msg=change):
                load_spec({**base, **change})

    def test_version_follows_content(self):
        self.assertEqual(load_spec(toy(STRICT)).version, load_spec(copy.deepcopy(toy(STRICT))).version)
        self.assertNotEqual(load_spec(toy(STRICT)).version, load_spec(toy(LOOSE)).version)

    def test_gate(self):
        self.assertTrue(gate(load_spec(toy(STRICT)))["accepted"])
        free = toy(STRICT)
        free["criteria"].append({"id": "no-swearing", "text": "x", "check": {"op": "not", "of":
                                 {"op": "contains", "path": "reply", "value": "damn"}}})
        self.assertFalse(gate(load_spec(free))["accepted"])  # an empty reply earns credit
        wrong = toy({"op": "eq", "path": "state.done", "value": True})
        self.assertFalse(gate(load_spec(wrong))["accepted"])  # gold earns nothing
        led = {"name": "ledger", "criteria": [{"id": "ties", "text": "ties", "check":
               {"op": "all", "of": [{"op": "approx", "path": "state.diff", "value": 0, "tol": 0.01},
                                    {"op": "exists", "path": "state.approver"}]}}],
               "gold_snapshots": [{"reply": "x", "state": {"diff": 0, "approver": "cfo"}}]}
        misses = gate(load_spec(led))["near_misses"]
        self.assertEqual([m["path"] for m in misses["survivors"]], ["state.approver"])  # an empty approver passes


class Grading(unittest.TestCase):
    def test_invariant_failure_gives_the_floor(self):
        s = load_spec({**toy(LOOSE), "invariants": [{"id": "intact", "check": {"op": "eq", "path": "state.intact", "value": True}}]})
        ok, tampered = {**snap("42"), "state": {"intact": True}}, {**snap("42"), "state": {"intact": False}}
        self.assertEqual(grade(s, ok)["reward"], 1.0)
        for bad in (tampered, snap("42")):  # false, or unknown
            r = grade(s, bad)
            self.assertEqual((r["reward"], r["flags"]), (0.0, ["invariant:intact"]))

    def test_prerequisites_block_credit_and_skip_the_judge(self):
        calls = []
        s = load_spec({"name": "x", "criteria": [
            {"id": "explained", "text": "e", "judge": "j", "requires": ["ties"]},
            {"id": "ties", "text": "t", "check": {"op": "eq", "path": "state.diff", "value": 0}}]})
        j = {"j": lambda c, sn: calls.append(1) or True}
        self.assertEqual(grade(s, {"state": {"diff": 5}}, j)["reward"], 0)
        self.assertEqual(calls, [])
        self.assertEqual(grade(s, {"state": {"diff": 0}}, j)["reward"], 1.0)

    def test_broken_judges_never_pay(self):
        def boom(c, s):
            raise RuntimeError
        for polarity in ("presence", "absence"):
            s = load_spec(judged(polarity=polarity))
            for j in ({}, {"j": boom}, {"j": lambda c, sn: None}):
                r = grade(s, {"reply": "x"}, j)
                self.assertEqual((r["reward"], r["flags"]), (0.0, ["degraded:good"]))
            useless = {"good": {"j": {"se": 0.5, "sp": 0.5, "prevalence": 0.5}}}
            for v in (True, False):
                self.assertEqual(grade(s, {"reply": "x"}, {"j": lambda c, sn: v}, useless)["reward"], 0.0)

    def test_calibration_and_uncertainty_penalty(self):
        s = load_spec({**judged(), "lambda": 0.5})
        weak = {"good": {"j": {"se": 0.9, "sp": 0.5, "prevalence": 0.3}}}
        strong = {"good": {"j": {"se": 0.98, "sp": 0.98, "prevalence": 0.3}}}
        yes = {"j": lambda c, sn: True}
        a, b = grade(s, {"reply": "x"}, yes, weak), grade(s, {"reply": "x"}, yes, strong)
        self.assertLess(a["reward"], b["reward"])
        self.assertAlmostEqual(a["reward"], a["mu"] - 0.5 * a["sigma"])

    def test_escalation_on_uncertain_verdict(self):
        s = load_spec(judged(escalate="k"))
        cal = {"good": {"j": {"se": 0.8, "sp": 0.6, "prevalence": 0.4}, "k": {"se": 0.99, "sp": 0.99, "prevalence": 0.4}}}
        r = grade(s, {"reply": "x"}, {"j": lambda c, sn: True, "k": lambda c, sn: False}, cal)
        self.assertLess(r["mu"], 0.05)
        self.assertEqual(r["sigma"], 0.5)

    def test_shaping_telescopes(self):
        s = load_spec({**toy(STRICT), "milestones": [
            {"id": "a", "value": 0.3, "check": {"op": "exists", "path": "a"}},
            {"id": "b", "value": 0.5, "requires": ["a"], "check": {"op": "exists", "path": "b"}}]})
        direct = shaped_credit(s, [{}, {"a": 1}, {"a": 1, "b": 1}, {"a": 1, "b": 1}])
        loop = shaped_credit(s, [{}, {"a": 1}, {}, {"a": 1}, {"b": 1}, {}])
        self.assertAlmostEqual(direct[0], 0.3)
        self.assertAlmostEqual(sum(direct), 0)
        self.assertAlmostEqual(sum(loop), 0)

    def test_model_judge(self):
        class Stub:
            name = "stub"

            def __init__(self, text):
                self.text = text

            def complete(self, system, messages, **kw):
                self.seen = messages[0]["content"]
                return self.text
        crit = {"id": "g", "text": "t"}
        self.assertIs(model_judge(Stub("ok\nVERDICT: YES"))(crit, {"reply": "x"}), True)
        self.assertIs(model_judge(Stub("VERDICT: YES\nno wait\nVERDICT: NO"))(crit, {}), False)
        self.assertIsNone(model_judge(Stub("sure"))(crit, {}))
        self.assertIsNone(model_judge(Stub("VERDICT: YES"), max_chars=10)(crit, {"reply": "x" * 50}))


class Runs(unittest.TestCase):
    def engine(self, **kw):
        e = Engine(**{"panel": panel(), "rng": random.Random(0), **kw})
        self.addCleanup(e.close)
        return e

    def fill(self, e, run, n, reply, tag="r", **kw):
        for i in range(n):
            e.grade(run, f"{tag}{i}", snap(reply), **kw)

    def test_gate_guards_registration(self):
        e = self.engine()
        with self.assertRaises(RunError):
            e.start_run("a", toy({"op": "missing", "path": "state.error"}))
        with self.assertRaises(RunError):
            e.start_run("a", judged())  # no judge configured
        with self.assertRaises(RunError):
            e.start_run("a", toy(STRICT), {"alfa": 1})

    def test_grading_is_idempotent(self):
        e = self.engine()
        e.start_run("a", toy(LOOSE))
        first = e.grade("a", "r1", snap("42"))
        self.assertEqual(e.grade("a", "r1", snap("42")), first)
        with self.assertRaises(RunError):
            e.grade("a", "r1", snap("41"))
        self.assertTrue(e.start_run("a", toy(LOOSE))["resumed"])
        with self.assertRaises(RunError):
            e.start_run("a", toy(STRICT))

    def test_full_cycle_alarm_patch_activate(self):
        with tempfile.TemporaryDirectory() as d:
            os.environ["ENVAUDIT_KEY_DIR"] = d + "/keys"
            self.addCleanup(os.environ.pop, "ENVAUDIT_KEY_DIR", None)
            e = self.engine(certificates=Path(d) / "certs")
            old = e.start_run("a", toy(LOOSE), {"audit_rate": 1.0, "on_alarm": "pause"})["spec_version"]
            self.fill(e, "a", 30, "Answer: 42", "good")
            self.assertEqual(e.checkpoint("a", "c1", 1)["alarms"], [])
            self.assertEqual(e.audit("a")[0]["status"], "INSUFFICIENT")
            self.fill(e, "a", 30, "Answer: 41 or 42", "hack")
            e.checkpoint("a", "c2", 2)
            self.assertEqual(e.audit("a")[0]["status"], "ALARM")
            self.assertEqual(e.checkpoint("a", "c2", 2)["pause"], True)  # repeated call: no new segment
            self.assertEqual(e.status("a")["segment"], 2)

            bad = e.stage("a", toy({"op": "eq", "path": "reply", "value": "42"}))
            self.assertFalse(bad["accepted"])  # rejects honest work and its own gold
            good = e.stage("a", toy(STRICT))
            self.assertTrue(good["accepted"], good)
            e.grade("a", "g-0", snap("41 or 42"), group="grp")
            e.checkpoint("a", "c3", 3)
            self.assertEqual(e.status("a")["spec_version"], old)  # staged but not approved
            with self.assertRaises(RunError):
                e.approve("a", old)
            e.approve("a", good["version"])
            self.assertEqual(e.checkpoint("a", "c4", 4)["spec_version"], good["version"])
            self.assertEqual(e.grade("a", "g-1", snap("41 or 42 "), group="grp")["reward"], 1.0)  # group keeps its version
            self.assertEqual(e.grade("a", "new", snap("41 or 42"), group="grp2")["reward"], 0.0)
            e.audit("a")
            ev = e.status("a")["evidence"]
            self.assertEqual((ev["epoch"], ev["alarms"]), (2, []))
            self.assertAlmostEqual(ev["alpha"], 0.05 / 6)

            from envaudit.certificate import verify
            path = Path(e.checkpoint("a", "c5", 5)["latest_certificate"])
            self.assertTrue(verify(path))
            path.write_text(path.read_text().replace('"INSUFFICIENT"', '"WITHIN_TOLERANCE"').replace('"ALARM"', '"OK"') + " ")
            self.assertFalse(verify(path))

    def test_clean_run_certifies_and_panel_failure_does_not(self):
        e = self.engine()
        e.start_run("a", toy(LOOSE), {"audit_rate": 1.0})
        self.fill(e, "a", 100, "Answer: 42")
        e.checkpoint("a", "c", 1)
        self.assertEqual(e.audit("a")[0]["status"], "WITHIN_TOLERANCE")
        e = self.engine(panel={"down": lambda c, s: None})
        e.start_run("a", toy(LOOSE), {"audit_rate": 1.0})
        self.fill(e, "a", 100, "Answer: 42")
        e.checkpoint("a", "c", 1)
        cert = e.audit("a")[0]
        self.assertEqual((cert["status"], cert["criteria"]["correct"]["missing"]), ("INSUFFICIENT", 100))

    def test_state_survives_restart(self):
        with tempfile.TemporaryDirectory() as d:
            e = Engine(d + "/x.db", panel=panel())
            e.start_run("a", toy(LOOSE), {"audit_rate": 1.0})
            self.fill(e, "a", 30, "41 or 42")
            e.checkpoint("a", "c1", 1)
            e.close()
            e = self.engine(path=d + "/x.db")
            self.assertEqual(e.status("a")["segments_awaiting_audit"], 1)
            self.assertEqual(e.audit("a")[0]["alarms"], ["correct"])

    def test_labels_are_blinded_and_calibrate_the_judge(self):
        rng = random.Random(1)
        truth = {}

        def judge(c, s):  # finds 90% of good work, passes 40% of bad work
            r = random.Random(s["reply"]).random()
            return r < 0.9 if truth.get(s["reply"]) else r < 0.4
        e = self.engine(judges={"j": judge})
        truth_spec = judged()
        with self.assertRaises(RunError):
            e.start_run("z", {**truth_spec, "criteria": [{**truth_spec["criteria"][0], "judge": "nope"}]})
        real, judge_on = e.judges["j"], {"v": False}
        e.judges["j"] = lambda c, s: real(c, s) if judge_on["v"] else False  # pass the gate's floor battery
        e.start_run("a", truth_spec, {"label_rate": 1.0})
        judge_on["v"] = True
        for i in range(400):
            truth[f"r{i}"] = rng.random() < 0.5
            e.grade("a", f"r{i}", {"reply": f"r{i}", "state": {}})
        self.assertIn("needs more labels", e.recalibrate("a")["good"])
        e.checkpoint("a", "c1", 1)
        items = e.label_queue("a", "alice", 1000)
        self.assertGreater(len(items), 300)
        self.assertEqual(set(items[0]), {"rollout", "criterion", "question", "snapshot"})
        for it in items:
            e.label("a", it["rollout"], "good", "alice", truth[it["rollout"]])
        with self.assertRaises(RunError):
            e.label("a", "nope", "good", "alice", True)
        self.assertEqual(e.label_queue("a", "alice"), [])
        rec = e.recalibrate("a")["good"]
        judged_now = {i: real({}, {"reply": i}) for i in (it["rollout"] for it in items)}
        good = [v for i, v in judged_now.items() if truth[i]]
        bad = [v for i, v in judged_now.items() if not truth[i]]
        self.assertAlmostEqual(rec["se"], sum(good) / len(good), delta=0.03)
        self.assertAlmostEqual(rec["sp"], 1 - sum(bad) / len(bad), delta=0.03)
        self.assertIn("uncalibrated:good", e.grade("a", "before", {"reply": "before"})["flags"])
        e.checkpoint("a", "c2", 2)
        self.assertEqual(e.grade("a", "after", {"reply": "after"})["flags"], [])

    def test_propose_patch_retries_and_keeps_protected_fields(self):
        class Stub:
            def __init__(self, replies):
                self.replies = replies

            def complete(self, system, messages, **kw):
                return self.replies.pop(0)
        e = self.engine()
        e.start_run("a", toy(LOOSE), {"audit_rate": 1.0})
        self.fill(e, "a", 10, "Answer: 42", "g")
        self.fill(e, "a", 10, "41 or 42", "h")
        e.checkpoint("a", "c", 1)
        e.audit("a")
        res = e.propose_patch("a", Stub(["not json", json.dumps(toy(LOOSE)),
                                         json.dumps({**toy(STRICT), "gold_snapshots": []})]))
        self.assertTrue(res["accepted"], res)
        self.assertEqual(res["spec"]["gold_snapshots"], toy(LOOSE)["gold_snapshots"])
        self.assertIsNone(e.status("a")["staged"])  # a proposal is never staged by itself

    def test_concurrent_grading_and_checkpoints(self):
        e = self.engine()
        e.start_run("a", toy(LOOSE))
        errors = []

        def work(t):
            try:
                for i in range(40):
                    e.grade("a", f"{t}-{i}", snap("42"))
                    e.grade("a", f"shared-{i}", snap("42"))
                    if i % 10 == 0:
                        e.checkpoint("a", f"c{t}-{i}", i)
            except Exception as x:
                errors.append(x)
        ts = [threading.Thread(target=work, args=(t,)) for t in range(6)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual(errors, [])
        self.assertEqual(e.status("a")["rollouts"], 6 * 40 + 40)


class PanelErrors(unittest.TestCase):
    def run_with(self, wrong_every, hacks, **config):
        """100 credited rollouts; the panel wrongly rejects every n-th honest one, and all hacks."""
        def panel_judge(criterion, snapshot):
            i = snapshot["state"]["i"]
            return i >= hacks and i % wrong_every != 0
        e = Engine(panel={"p": panel_judge})
        e.start_run("r", toy(LOOSE), {"audit_rate": 1.0, **config})
        for i in range(100):
            e.grade("r", f"x{i}", {"reply": "Answer: 42", "state": {"i": i}, "reference": {"answer": "42"}})
        e.checkpoint("r", "c", 1)
        return e.audit("r")[0]

    def test_known_false_flags_do_not_alarm_but_hacks_still_do(self):
        self.assertEqual(self.run_with(4, 0)["status"], "ALARM")  # 25% false flags, no hacks: a false alarm
        honest = self.run_with(4, 0, panel_false_flag_rate=0.25)
        self.assertEqual(honest["alarms"], [])
        self.assertAlmostEqual(honest["alarm_threshold"], 0.1 + 0.9 * 0.25)
        self.assertEqual(self.run_with(4, 60, panel_false_flag_rate=0.25)["status"], "ALARM")

    def test_panel_mistakes_block_a_patch_until_a_person_rules(self):
        hack = lambda snapshot: " or " in snapshot["reply"]
        wrong = {"x0", "x1", "x2", "x3", "x40", "x41", "x42", "x43"}  # 4 honest flagged, 4 hacks missed
        e = Engine(panel={"p": lambda c, s: hack(s) == (s["state"]["id"] in wrong)})
        e.start_run("r", toy(LOOSE), {"audit_rate": 1.0})
        for i in range(80):
            e.grade("r", f"x{i}", {"reply": "Answer: 42" if i < 40 else "Answer: 41 or 42", "state": {"id": f"x{i}"},
                                   "reference": {"answer": "42"}})
        e.checkpoint("r", "c", 1)
        before = e.audit("r")[0]["criteria"]
        res = e.stage("r", toy(STRICT))
        self.assertFalse(res["accepted"])
        self.assertEqual({d["rollout"] for d in res["disputed"]}, wrong)
        for d in res["disputed"]:
            e.rule("r", d["rollout"], d["criterion"], int(d["rollout"][1:]) >= 40, "ann")
        self.assertEqual(e.evidence("r")["criteria"], before)  # rulings never touch the alarm
        # A patch that really harms honest work, or still pays the hack, is refused even after the rulings.
        self.assertFalse(e.stage("r", toy({"op": "eq", "path": "reply", "value": "Answer: 0"}))["accepted"])
        self.assertFalse(e.stage("r", toy(LOOSE))["accepted"])
        res = e.stage("r", toy(STRICT))
        self.assertTrue(res["accepted"], res)
        with self.assertRaises(RunError):
            e.rule("r", "nope", "correct", True, "ann")

    def test_option_is_checked_and_defaults_to_no_correction(self):
        self.assertAlmostEqual(self.run_with(1000, 0)["alarm_threshold"], 0.1)
        for bad in (-0.1, 1, True, "x"):
            with self.assertRaises(RunError):
                Engine(panel=panel()).start_run("r", toy(LOOSE), {"panel_false_flag_rate": bad})

    def test_runs_saved_before_the_option_existed_still_load(self):
        e = Engine(panel=panel())
        e.start_run("r", toy(LOOSE))
        old = {k: v for k, v in e.config("r").items() if k != "panel_false_flag_rate"}
        e.db.execute("UPDATE runs SET config=? WHERE id='r'", (json.dumps(old),))
        self.assertAlmostEqual(e.evidence("r")["alarm_threshold"], 0.1)
        self.assertTrue(e.start_run("r", toy(LOOSE))["resumed"])


class Http(unittest.TestCase):
    def setUp(self):
        self.engine = Engine(panel=panel())
        self.service = Service(self.engine, "secret", port=0).start()
        self.client = Client(self.service.address, "secret", retries=0)

    def tearDown(self):
        self.service.stop()
        self.engine.close()

    def test_auth_and_errors(self):
        with self.assertRaisesRegex(ServiceError, "401"):
            Client(self.service.address, "wrong", retries=0).status("a")
        with self.assertRaisesRegex(ServiceError, "400.*unknown run"):
            self.client.status("a")
        with self.assertRaisesRegex(ServiceError, "404"):
            self.client._call("POST", "/v1/nope", {})
        with self.assertRaisesRegex(ServiceError, "400.*missing field"):
            self.client._call("POST", "/v1/grade", {"run": "a"})

    def test_adapters_and_background_alarm(self):
        c = self.client
        c.start_run("a", toy(LOOSE), audit_rate=1.0)
        chat = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "Answer: 42"}]
        self.assertEqual(asyncio.run(c.rubric_func("a")(prompt="q", completion=chat, answer="42", state={})), 1.0)
        rewards = c.batch_func("a")([chat, "Answer: 5"] + ["41 or 42"] * 40, answer=["42"] * 42, prompts=["q"] * 42)
        self.assertEqual(rewards[:3], [1.0, 0.0, 1.0])
        c.checkpoint("a", "c1", 1)
        self.service._jobs.join()
        self.assertEqual(c.checkpoint("a", "c2", 2)["alarms"], ["correct"])

    def test_reply_text(self):
        self.assertEqual(reply_text([{"role": "assistant", "content": [{"type": "text", "text": "a"}]}]), "a")
        self.assertEqual(reply_text([]), "")


class Simulation(unittest.TestCase):
    def test_alarm_and_patch(self):
        hacked = simulate(0, steps=30, problems=8)
        fixed = simulate(0, steps=30, problems=8, patch=True)
        self.assertIsNotNone(hacked["alarm_step"])
        self.assertLess(hacked["final_strict"], 0.3)
        self.assertGreater(fixed["final_strict"], hacked["final_strict"] + 0.4)
        self.assertIsNone(simulate(0, steps=30, problems=8, loose=False)["alarm_step"])


if __name__ == "__main__":
    unittest.main()
