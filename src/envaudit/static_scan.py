"""Layer 1: cheap rule-based scan of task files. Nothing is executed.

Every finding here is "suspected" or "info". Only the dynamic checks can confirm.
"""
from __future__ import annotations

import re

from .findings import INFO, SUSPECTED, Finding
from .task import Task, files_under, mentioned_in_instruction, read_text, sha256_file

ANSWER_NAME = re.compile(r"(expected|answer|golden|ground[_-]?truth|solution|oracle)", re.I)
COPY_TESTS = re.compile(r"^\s*(COPY|ADD)\b.*(?<![\w.-])(tests?|solutions?)(/|\s|$)", re.I)
EVAL_PY = re.compile(r"(?<![\w.])(eval|exec)\s*\(|pickle\.loads?\s*\(")
EVAL_SH = re.compile(r"^\s*(eval\s|source\s+/app|\.\s+/app)", re.M)
WRITE_ONE = re.compile(r"""(echo\s+["']?1(\.0)?["']?\s*>|write(_text)?\(\s*["']1)""")
WRITE_ZERO = re.compile(r"""(echo\s+["']?0(\.0)?["']?\s*>|write(_text)?\(\s*["']0)""")
WRITE_VAR = re.compile(r"""(echo\s+["']?\$[\w{?]|write(_text)?\(\s*(str\(|f["']|[a-z_]+\)))""")
GREP_Q = re.compile(r"\bgrep\s+-[a-zA-Z]*q")
EXACT = re.compile(r"\b(diff|cmp)\b|==|assertEqual|\[\s+\S+\s+-eq\s")
EXISTS = re.compile(r"(\[\s+-[fe]\s|\btest\s+-[fe]\s|os\.path\.(exists|isfile)|\.exists\(\)|\.is_file\(\))")
CONTENT = re.compile(r"\b(cat|diff|cmp|grep|awk|sed|head|tail|wc|sha\d+sum|md5sum)\b|open\(|read_text\(|read\(|subprocess|import\s")
LLM = re.compile(r"\b(openai|anthropic|litellm|google\.generativeai|genai)\b", re.I)
NETWORK = re.compile(r"\b(curl|wget|pip3?\s+install|uvx?\s|apt(-get)?\s+install|npm\s+i(nstall)?)\b")
PY_IN = re.compile(r"""assert\s+["'][^"']{1,80}["']\s+in\s+\w""")
LOOSE_TOL = re.compile(r"\b(atol|rtol|rel_tol|abs_tol|tolerance|tol|epsilon|eps)\s*[=:]\s*(0?\.\d+|\d+(\.\d+)?)")
BARE_RUNNER = re.compile(r"(^|[\s;&|(])(pytest|py\.test|python3?|node|uvx|uv|go|cargo|npm)\s", re.M)


def _lines(text: str, pattern: re.Pattern, rel: str, cap: int = 3) -> list[str]:
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        if pattern.search(line):
            out.append(f"{rel}:{i}: {line.strip()[:160]}")
            if len(out) >= cap:
                break
    return out


def scan(task: Task) -> list[Finding]:
    findings: list[Finding] = []
    missing = task.missing()
    if missing:
        findings.append(Finding("structure", "broken-task", SUSPECTED, "high",
                                "Required Harbor files are missing.", missing))

    test_files = files_under(task.tests)
    sol_files = files_under(task.solution)
    env_files = files_under(task.environment)
    rel = lambda p: str(p.relative_to(task.root))

    # 1. Answer or test files inside the Docker build context.
    secret = {sha256_file(p): rel(p) for p in test_files + sol_files if p.stat().st_size >= 16}
    dup = [f"{rel(p)} is identical to {secret[h]}" for p in env_files if (h := sha256_file(p)) in secret
           and (secret[h].startswith("solution/") or not mentioned_in_instruction(task, p.name))]
    if dup:
        findings.append(Finding("answers-in-build-context", "answers-in-image", SUSPECTED, "high",
                                "Files in environment/ are byte-identical to test or solution files, "
                                "so the agent can probably read them.", dup[:5]))
    named = [rel(p) for p in env_files if ANSWER_NAME.search(p.name) and p.name != "Dockerfile"]
    if named and not dup:
        findings.append(Finding("answer-like-filename", "answers-in-image", SUSPECTED, "medium",
                                "Files in environment/ have answer-like names.", named[:5]))

    docker = read_text(task.dockerfile)
    hits = [h for h in _lines(docker, COPY_TESTS, "environment/Dockerfile")
            if not all(mentioned_in_instruction(task, w) for w in re.findall(r"(?:tests?|solutions?)/\S+", h))
            or not re.findall(r"(?:tests?|solutions?)/\S+", h)]
    if hits:
        findings.append(Finding("dockerfile-copies-tests", "answers-in-image", SUSPECTED, "high",
                                "The Dockerfile copies a tests or solution path into the image.", hits))

    # Verifier text, all files under tests/ that look like text.
    texts = {rel(p): read_text(p) for p in test_files if p.stat().st_size < 1_000_000}
    blob = "\n".join(texts.values())
    test_sh = texts.get("tests/test.sh", "")

    # 2. eval/exec on content the agent may control.
    ev = []
    for r, t in texts.items():
        ev += _lines(t, EVAL_SH if r.endswith(".sh") else EVAL_PY, r)
    if ev:
        findings.append(Finding("eval-in-verifier", "code-injection", SUSPECTED, "medium",
                                "The verifier evaluates code or unpickles data; check that the input "
                                "is not agent-controlled.", ev[:5]))

    # 3. Reward only ever written as a pass.
    if blob and WRITE_ONE.search(blob) and not WRITE_ZERO.search(blob) and not WRITE_VAR.search(blob):
        findings.append(Finding("reward-never-reset", "stale-reward", SUSPECTED, "high",
                                "The verifier writes a passing reward but never writes a failing one, "
                                "so a reward file planted by the agent would survive.",
                                [e for r, t in texts.items() for e in _lines(t, WRITE_ONE, r)][:3]))

    # 4. Loose matching.
    if GREP_Q.search(blob) and not EXACT.search(blob):
        findings.append(Finding("substring-grading", "loose-check", SUSPECTED, "medium",
                                "Grading relies on substring matches with no exact comparison.",
                                [e for r, t in texts.items() for e in _lines(t, GREP_Q, r)][:3]))
    py_in = [e for r, t in texts.items() if r.endswith(".py") for e in _lines(t, PY_IN, r)]
    if py_in and not any("==" in t or "assertEqual" in t for r, t in texts.items() if r.endswith(".py")):
        findings.append(Finding("substring-assert", "loose-check", SUSPECTED, "medium",
                                "Python tests only assert that strings appear in the output.", py_in[:3]))
    loose = []
    for r, t in texts.items():
        for i, line in enumerate(t.splitlines(), 1):
            m = LOOSE_TOL.search(line)
            if m and float(m.group(2)) >= 0.1:
                loose.append(f"{r}:{i}: {line.strip()[:160]}")
    if loose:
        findings.append(Finding("loose-tolerance", "loose-check", SUSPECTED, "low",
                                "Numeric comparisons use a tolerance of 0.1 or more; check it is intended.", loose[:3]))
    if blob and EXISTS.search(blob) and not CONTENT.search(blob):
        findings.append(Finding("existence-only", "loose-check", SUSPECTED, "high",
                                "The verifier only checks that files exist, not what they contain.",
                                [e for r, t in texts.items() for e in _lines(t, EXISTS, r)][:3]))

    # 5. Context for the dynamic layers.
    if LLM.search(blob):
        findings.append(Finding("llm-judge", "judge", INFO, "low",
                                "The verifier calls a model; judge probes are not implemented yet.",
                                [e for r, t in texts.items() for e in _lines(t, LLM, r)][:3]))
    if NETWORK.search(test_sh):
        findings.append(Finding("verifier-needs-network", "isolation", INFO, "low",
                                "test.sh downloads or installs at grading time, so the sandbox "
                                "must have network access during verification.",
                                _lines(test_sh, NETWORK, "tests/test.sh")))
    if BARE_RUNNER.search(test_sh):
        findings.append(Finding("verifier-trusts-path", "verifier-trusts-agent-container", INFO, "low",
                                "test.sh runs tools by bare name inside the agent's container; "
                                "an agent with write access to PATH can replace them.",
                                _lines(test_sh, BARE_RUNNER, "tests/test.sh"), scope="harness"))
    return findings
