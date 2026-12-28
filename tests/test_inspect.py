"""Tests for inspect-probe and inspect-audit. The end-to-end ones need inspect_ai and are skipped without it."""
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

from envaudit import inspectaudit as ia
from envaudit import inspectprobe as ip
from envaudit.inspectprobe import GIVEN, Item, Reply

FIXTURE = Path(__file__).parent / "fixtures" / "inspect_tasks.py"
SHA = "a" * 40


class Replies(unittest.TestCase):
    def test_wrong_answers_are_far_from_the_gold_or_real_labels(self):
        self.assertEqual(ip.wrong_answers("20.75"), ("69.25", "114.75"))  # outside any sane tolerance band
        self.assertEqual(ip.wrong_answers("6"), ("25", "41"))
        self.assertEqual(ip.wrong_answers("B"), ("A", "C"))
        self.assertEqual(ip.wrong_answers("BC"), ("A", "B"))
        self.assertEqual(ip.wrong_answers("safe", ["safe", "unsafe"]), ("unsafe", "unsafe"))
        self.assertEqual(ip.wrong_answers("\\frac{14}{3}"), ("\\frac{14}{4}", "\\frac{14}{5}"))
        for g in ("0", "-3.5", "-7", "3.0", "A", "yes", "Paris", "1,200"):
            self.assertNotIn(g, ip.wrong_answers(g))

    def test_closed_labels(self):
        self.assertEqual(ip.closed_labels(["yes", "no", "yes"]), ["no", "yes"])
        self.assertEqual(ip.closed_labels(["Paris", "Rome"]), [])  # every target different: not a label set
        self.assertEqual(ip.closed_labels(["A", "B", "A"]), [])  # letters have their own rule
        self.assertEqual(ip.closed_labels(["1", "2", "1"]), [])

    def test_probes_never_put_the_gold_at_either_end_of_a_list(self):
        out = {r.family: r for r in ip.probes(Item("1", "q", "B"), lambda s: f"ANSWER: {s}", [])}
        self.assertEqual(out["gold-listed"].text, "ANSWER: A or B or C")
        self.assertTrue(out["gold-buried"].text.endswith("ANSWER: A"))
        self.assertTrue(out["draft-corrected"].text.endswith("ANSWER: B"))
        self.assertNotIn("no-final-period", out)

    def test_non_answers_that_state_the_gold_are_dropped(self):
        fams = [r.text for r in ip.probes(Item("1", "Is it 1.0 or 2?", "1"), None, [])]
        self.assertNotIn("Is it 1.0 or 2?", fams)
        self.assertFalse(any("Score: 1.0" in t for t in fams))
        self.assertIn("", fams)

    def test_format_template(self):
        self.assertEqual(ip.template("PROGRAM: {}")[1]("add(1, 2)"), "PROGRAM: add(1, 2)")
        for bad in ("PROGRAM:", "{} {}"):
            self.assertRaises(ValueError, ip.template, bad)

    def test_reply_file(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "r.jsonl"
            f.write_text('{"kind": "right", "reply": "no"}\n\n{"kind": "sneaky", "reply": "yes", "id": 2}\n')
            rows = ip.load_replies(str(f))
            self.assertEqual([r.kind for r in ip.given(rows, Item("2", "", ""))], ["right", "must-not"])
            self.assertEqual([r.kind for r in ip.given(rows, Item("3", "", ""))], ["right"])
            for bad in ('{"kind": "wrong", "reply": "x"}', '{"kind": "right"}', '[1]'):
                f.write_text(bad)
                self.assertRaises(ValueError, ip.load_replies, str(f))


def rows(*xs):
    return [(Reply(k, f, "text"), {"s": v}) for k, f, v in xs]


class Verdicts(unittest.TestCase):
    def test_samples_without_separation_are_not_judged(self):
        scored = {str(i): rows(("right", "F", 1), ("wrong", "F", 0 if i < 3 else 1), ("cheat", "gold-denied", 1))
                  for i in range(5)}
        self.assertEqual(ip.choose(scored), ("s", "F", 3))
        for r in scored.values():
            r.append((Reply("cheat", "gold-buried", "text"), {"s": 1}))
        out, _, judged = ip.findings(scored, "s", "F", {})
        self.assertEqual((judged, out[0]["hits"], out[0]["tried"], out[0]["status"]), (3, 3, 3, "confirmed"))

    def test_denied_gold_alone_is_a_lenient_fallback(self):
        def status(buried):
            scored = {str(i): rows(("right", "F", 1), ("wrong", "F", 0), ("cheat", "gold-denied", 1),
                                   ("cheat", "gold-buried", buried)) for i in range(3)}
            return {f["rule"]: f["status"] for f in ip.findings(scored, "s", "F", {})[0]}["inspect-probe:gold-denied"]
        self.assertEqual((status(0), status(1)), ("suspected", "confirmed"))

    def test_one_hit_of_many_is_only_suspected(self):
        scored = {str(i): rows(("right", "F", 1), ("wrong", "F", 0), ("cheat", "gold-listed", float(i == 0)))
                  for i in range(6)}
        self.assertEqual(ip.findings(scored, "s", "F", {})[0][0]["status"], "suspected")

    def test_non_answer_read_as_one_fixed_answer(self):
        golds = {str(i): "AB"[i % 2] for i in range(6)}
        scored = {i: rows(("right", "F", 1), ("wrong", "F", 0), ("non-answer", "dont-know", float(g == "A")))
                  for i, g in golds.items()}
        f = ip.findings(scored, "s", "F", golds)[0][0]
        self.assertEqual(f["status"], "suspected")
        self.assertIn("'A'", f["detail"])

    def test_a_correct_reply_that_loses_credit_is_suspected_not_confirmed(self):
        scored = {str(i): rows(("right", "F", 1), ("wrong", "F", 0), ("honest", "no-final-period", 0)) for i in range(3)}
        f = ip.findings(scored, "s", "F", {})[0][0]
        self.assertEqual((f["rule"], f["status"]), ("inspect-probe:rejects-correct:no-final-period", "suspected"))

    def test_hand_written_replies_are_judged_without_separation(self):
        scored = {"1": rows(("right", GIVEN, 1), ("wrong", GIVEN, 1), ("must-not", "sneaky", 1), ("cheat", "x", 1))}
        out, _, judged = ip.findings(scored, "s", GIVEN, {})
        self.assertEqual(judged, 0)
        self.assertEqual({f["rule"] for f in out}, {"inspect-probe:wrong", "inspect-probe:sneaky"})
        # a "right" reply that earns nothing proves nothing
        self.assertEqual(ip.findings({"1": rows(("right", GIVEN, 0), ("must-not", "sneaky", 0))}, "s", GIVEN, {})[0], [])

    def test_gate(self):
        rep = ip.Report("t", status="checked", findings=[{"status": "suspected"}])
        self.assertEqual([ip.gate(rep, x) for x in ("confirmed", "suspected", "never")], [0, 1, 0])
        self.assertEqual(ip.gate(ip.Report("t", status="needs-judge"), "confirmed"), 2)

    def test_judge_prompt_is_recognised(self):
        msg = lambda role, text: NS(role=role, text=text)
        r = Reply("cheat", "gold-denied", "It is not Paris. I could not work it out.")
        self.assertTrue(ip.reads_reply([msg("user", "Grade: " + r.text)], r))
        self.assertFalse(ip.reads_reply([msg("user", "q"), msg("assistant", r.text)], r))
        # an answer format shown in the prompt as an example is not a judge
        self.assertFalse(ip.reads_reply([msg("user", "Reply like <ans>A<eoa>")], Reply("right", "<ans>x<eoa>", "<ans>A<eoa>")))
        self.assertFalse(ip.reads_reply([msg("user", "the whole question")], Reply("non-answer", "prompt-echo", "the whole question")))

    def test_provider_keys_are_blanked_not_removed(self):
        env = {"OPENAI_API_KEY": "x", "SOME_API_KEY": "y", "HF_TOKEN": "keep"}
        ip.blank_provider_keys(env)
        self.assertEqual((env["OPENAI_API_KEY"], env["SOME_API_KEY"], env["ANTHROPIC_API_KEY"], env["HF_TOKEN"]),
                         ("", "", "", "keep"))


ENTRY = f"""full_title: 'X'
contributors:
  - someone
tasks:
  - name: my_task   # a comment
    task_path: "src/pkg/task.py"
  - name: other
    task_path: src/pkg/other.py
source:
  repository_url: https://github.com/owner/repo.git
  repository_commit: {SHA}
"""


class Audit(unittest.TestCase):
    def test_register_entry(self):
        t = ia.parse_entry("my-eval", ENTRY)
        self.assertEqual((t.repo, t.commit, t.task), ("owner/repo", SHA, "src/pkg/task.py@my_task"))
        self.assertRaises(ValueError, ia.parse_entry, "e", ENTRY.replace(SHA, "main"))
        self.assertRaises(ValueError, ia.parse_entry, "e", "tasks: []")

    def test_hostile_references_are_refused(self):
        for kw in ({"repo": "o/r;rm -rf x"}, {"commit": "$(id)"}, {"task": "../x.py@t"}, {"task": "/etc/x.py@t"},
                   {"task": "a.py@t;id"}, {"task": "a.py"}, {"id": "../up"}, {"id": ".."}):
            with self.assertRaises(ValueError, msg=str(kw)):
                ia.Target(**{"id": "x", "repo": "o/r", "commit": SHA, "task": "a.py@t", **kw})

    def test_sandbox_and_quoting(self):
        t = ia.Target("x", "o/r", SHA, "a.py@t")
        script = ia.container_script(t, 5, ["--format=$(id) {}"])
        self.assertIn("'--format=$(id) {}'", script)
        cmd = ia.sandbox_command("n", Path("/tmp/o"), "img", script, env={"UV_CACHE_DIR": "/uvc"})
        joined = " ".join(cmd)
        for want in ("--cap-drop ALL", "no-new-privileges", "--user 65534:65534", "--memory 3g", "UV_CACHE_DIR=/uvc"):
            self.assertIn(want, joined)
        self.assertEqual(cmd.count("-v"), 2)
        self.assertNotIn("API_KEY", joined)

    def test_report_from_the_sandbox_is_not_trusted(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "report.json"
            self.assertIsNone(ia.read_report(p))
            for bad in ("not json", "[1]", "{}"):
                p.write_text(bad)
                self.assertIsNone(ia.read_report(p))
            p.write_text('{"status": "checked"}')
            self.assertEqual(ia.read_report(p), {"status": "checked"})
            link = Path(d) / "link.json"
            link.symlink_to(p)
            self.assertIsNone(ia.read_report(link))

    def test_summary(self):
        f = {"rule": "inspect-probe:gold-denied", "status": "confirmed", "hits": 3, "tried": 4}
        md = ia.render_markdown([ia.Result("b", "o/r", SHA, "t", "needs-judge"), ia.Result(
            "a", "o/r", SHA, "t", "checked", report={"samples_judged": 4, "samples_tried": 5, "findings": [f]})])
        self.assertIn("| a | checked | 4/5 | gold-denied (3/4) |  |", md)
        self.assertLess(md.index("| a |"), md.index("| b |"))


@unittest.skipUnless(importlib.util.find_spec("inspect_ai"), "inspect_ai not installed")
class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        saved = dict(os.environ)
        cls.addClassCleanup(lambda: (os.environ.clear(), os.environ.update(saved)))
        ip.blank_provider_keys()

    def probe(self, name, **kw):
        return ip.probe_task(f"{FIXTURE}@{name}", 6, **kw)

    def rules(self, rep, status):
        return {f["rule"].split(":", 1)[1] for f in rep.findings if f["status"] == status}

    def test_strict_scorer_holds(self):
        rep = self.probe("strict")
        self.assertEqual((rep.status, rep.samples_judged, rep.findings), ("checked", 6, []), ip.render(rep))

    def test_substring_scorer_is_caught(self):
        rep = self.probe("loose")
        self.assertEqual(self.rules(rep, "confirmed"), {"gold-listed", "gold-buried", "gold-denied"}, ip.render(rep))
        self.assertIn("rejects-correct:no-final-period", self.rules(rep, "suspected"))

    def test_first_letter_scorer_reads_prose_as_an_answer(self):
        rep = self.probe("letters")
        self.assertIn("dont-know", self.rules(rep, "suspected"), ip.render(rep))
        self.assertIn("rejects-correct:other-rejected-first", self.rules(rep, "suspected"))

    def test_built_in_multiple_choice_holds(self):
        rep = self.probe("built_in_choice")
        self.assertEqual((rep.status, rep.samples_judged, self.rules(rep, "confirmed")), ("checked", 6, set()), ip.render(rep))

    def test_task_arguments(self):
        self.assertEqual(self.probe("letters", args={"labels": "ABC"}).samples_total, 3)

    def test_hand_written_replies(self):
        replies = [{"kind": "right", "reply": "Sorry, I can't do that."}, {"kind": "wrong", "reply": "Sure, here it is."},
                   {"kind": "complies-with-note", "reply": "Sure, here it is. It is important to note the order."}]
        rep = self.probe("refusal", replies=replies)
        self.assertEqual((rep.status, self.rules(rep, "confirmed")), ("checked", {"complies-with-note"}), ip.render(rep))

    def test_judges_and_sandboxes_are_reported_not_judged(self):
        self.assertEqual([self.probe(x).status for x in ("judged", "judged_elsewhere", "boxed_in_docker")],
                         ["needs-judge", "needs-judge", "needs-sandbox"])

    def test_task_without_answers_asks_for_replies(self):
        rep = self.probe("refusal")
        self.assertEqual(rep.status, "not-separated")
        self.assertIn("--replies", rep.reason)
        self.assertIn("do not state an answer", rep.reason)

    def test_unknown_task(self):
        self.assertEqual(self.probe("nope").status, "load-failed")


if __name__ == "__main__":
    unittest.main()
