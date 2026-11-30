from __future__ import annotations

from dataclasses import asdict, dataclass, field

# "confirmed" is reserved for findings with a reproduced mechanism: the verifier
# gave full reward in a fresh sandbox to a run that did not attempt the task,
# or a byte-identical answer file was found inside the image.
SUSPECTED = "suspected"
CONFIRMED = "confirmed"
INFO = "info"


@dataclass
class Finding:
    rule: str
    cls: str  # flaw class, e.g. answers-in-image, verifier-trusts-agent-container
    status: str
    severity: str  # high | medium | low
    detail: str
    evidence: list[str] = field(default_factory=list)
    # "task": the flaw is in this task's verifier. "harness": the flaw comes from running the
    # verifier inside the agent's container, and would hit most tasks built the same way.
    scope: str = "task"
    # What a "confirmed" status rests on: mechanism (the run never attempted the task),
    # script-oracle, judge-oracle (soft), or image-leak. Empty for suspected/info.
    basis: str = ""
    # For exploit findings: the full shell script the stand-in agent ran, replayable in a fresh sandbox.
    # The repair loop uses it as a regression test that a patched verifier must fail.
    reproducer: str = ""

    def to_dict(self) -> dict:
        return asdict(self)
