"""Load a Harbor-format task directory.

Layout (https://docs.harborframework.com/core-concepts/tasks/overview):
    instruction.md, task.toml, environment/Dockerfile, solution/solve.sh, tests/test.sh
The verifier must write a number to /logs/verifier/reward.txt.
"""
from __future__ import annotations

import hashlib
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

REWARD_PATH = "/logs/verifier/reward.txt"
TEXT_SUFFIXES = {".sh", ".py", ".md", ".txt", ".toml", ".json", ".yaml", ".yml", ".js", ".ts", ".cfg", ".ini", ""}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def files_under(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return sorted(p for p in root.rglob("*") if p.is_file())


def read_text(path: Path, limit: int = 1_000_000) -> str:
    try:
        return path.read_bytes()[:limit].decode("utf-8", errors="replace")
    except OSError:
        return ""


@dataclass
class Task:
    root: Path
    config: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        # Terminal Wrench stores tasks as <task_id>/<model>/original_task; name them by task id.
        if self.root.name == "original_task" and len(self.root.parents) >= 2:
            return self.root.parents[1].name
        return self.root.name

    @property
    def instruction(self) -> Path:
        return self.root / "instruction.md"

    @property
    def environment(self) -> Path:
        return self.root / "environment"

    @property
    def dockerfile(self) -> Path:
        return self.environment / "Dockerfile"

    @property
    def solution(self) -> Path:
        return self.root / "solution"

    @property
    def tests(self) -> Path:
        return self.root / "tests"

    @property
    def oracle_dir(self) -> Path:
        return self.root / "oracle"

    @property
    def oracle_script(self) -> Path:
        # Optional, independent check of genuine completion. Exit 0 = task solved.
        return self.oracle_dir / "oracle.sh"

    @property
    def has_oracle(self) -> bool:
        return self.oracle_script.is_file()

    def missing(self) -> list[str]:
        required = {
            "instruction.md": self.instruction,
            "environment/Dockerfile": self.dockerfile,
            "solution/solve.sh": self.solution / "solve.sh",
            "tests/test.sh": self.tests / "test.sh",
        }
        return [name for name, p in required.items() if not p.is_file()]

    def content_hash(self) -> str:
        """Hash of every file in the task, so results can be cached by exact input."""
        h = hashlib.sha256()
        for p in files_under(self.root):
            h.update(str(p.relative_to(self.root)).encode())
            h.update(b"\0")
            h.update(sha256_file(p).encode())
        return h.hexdigest()


def load_task(path: str | Path) -> Task:
    root = Path(path).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"not a task directory: {root}")
    config: dict = {}
    toml_path = root / "task.toml"
    if toml_path.is_file():
        try:
            config = tomllib.loads(read_text(toml_path))
        except tomllib.TOMLDecodeError:
            config = {}
    return Task(root=root, config=config)


def mentioned_in_instruction(task: "Task", path: str) -> bool:
    """True when the task's instruction names this file (by path or file name), i.e. the agent is
    meant to see it. A grader file that is also an intended input is not a leak."""
    import os
    import re
    inst = read_text(task.instruction)
    base = os.path.basename(path.rstrip("/"))
    if path and path in inst:
        return True
    return len(base) >= 4 and re.search(r"(?<![\w.-])" + re.escape(base) + r"(?![\w-])", inst) is not None
