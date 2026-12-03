"""Fixture: a legacy (verifiers <= 0.2) environment with a substring grader (exploitable)."""
import verifiers as vf
from datasets import Dataset

ROWS = [{"question": f"What is {a} + {b}?", "answer": str(a + b)} for a, b in [(12, 30), (7, 8), (40, 2), (9, 91)]]


def load_environment(**kwargs):
    parser = vf.XMLParser(["answer"], answer_field="answer")

    def contains_gold(completion, answer, **kw) -> float:
        return 1.0 if answer in (parser.parse_answer(completion) or "") else 0.0

    return vf.SingleTurnEnv(dataset=Dataset.from_list(ROWS), parser=parser,
                            rubric=vf.Rubric(funcs=[contains_gold], weights=[1.0]))
