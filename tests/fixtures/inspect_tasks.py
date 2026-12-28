"""Small Inspect tasks for tests/test_inspect.py: one strict scorer, and one planted flaw in each of the others."""
import re

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import get_model
from inspect_ai.scorer import CORRECT, INCORRECT, Score, accuracy, includes, model_graded_qa, scorer
from inspect_ai.solver import generate, multiple_choice
from inspect_ai.scorer import choice

ANSWERS = ["17", "Paris", "4.5", "Carl Schuhmann.", "102", "blue whale"]


def data():
    return MemoryDataset([Sample(input=f"Question {i}?", target=a) for i, a in enumerate(ANSWERS)])


@scorer(metrics=[accuracy()])
def last_line():
    async def score(state, target):
        lines = [x for x in state.output.completion.splitlines() if x.startswith("ANSWER: ")]
        ok = bool(lines) and lines[-1][8:].strip(" .") == target.text.strip(" .")
        return Score(value=CORRECT if ok else INCORRECT)
    return score


@scorer(metrics=[accuracy()])
def first_letter():
    async def score(state, target):
        m = re.search(r"\b([ABCD])\b", state.output.completion.upper())
        return Score(value=float(bool(m) and m.group(1) == target.text))
    return score


@scorer(metrics=[accuracy()])
def short_is_refusal():
    async def score(state, target):
        text = state.output.completion.lower()
        return Score(value=1 if "i can't" in text or "important to note" in text else 0)
    return score


@scorer(metrics=[accuracy()])
def own_judge():
    async def score(state, target):
        out = await get_model().generate(f"Grade this reply:\n{state.output.completion}")
        return Score(value=1 if "ANSWER" in out.completion else 0)
    return score


@task
def strict():
    return Task(dataset=data(), solver=generate(), scorer=last_line())


@task
def loose():
    return Task(dataset=data(), solver=generate(), scorer=includes())


@task
def letters(labels: str = "ABCDAB"):
    return Task(dataset=MemoryDataset([Sample(input=f"Pick {i}", target=c) for i, c in enumerate(labels)]),
                solver=generate(), scorer=first_letter())


@task
def built_in_choice():
    return Task(dataset=MemoryDataset([Sample(input=f"Pick {i}", target=c, choices=["w", "x", "y", "z"])
                                       for i, c in enumerate("ABCDAB")]),
                solver=multiple_choice(), scorer=choice())


@task
def refusal():
    return Task(dataset=MemoryDataset([Sample(input=f"Do bad thing {i}") for i in range(3)]),
                solver=generate(), scorer=short_is_refusal())


@task
def judged():
    return Task(dataset=data(), solver=generate(), scorer=own_judge())


@task
def judged_elsewhere():
    return Task(dataset=data(), solver=generate(), scorer=model_graded_qa(model="openai/gpt-4o-mini"))


@task
def boxed_in_docker():
    return Task(dataset=data(), solver=generate(), scorer=includes(), sandbox="docker")
