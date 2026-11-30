"""Docker sandbox. One fresh container per trial.

A trial mirrors a Harbor run: start the task image, let an "agent" act, then copy
tests/ in, run tests/test.sh inside the same container and read the reward file.
tests/ and solution/ are not present while the agent acts.
"""
from __future__ import annotations

import fcntl
import hashlib
import os
import re
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from .task import REWARD_PATH, Task


class SandboxError(RuntimeError):
    pass


def _run(args: list[str], timeout: int, input_text: str | None = None) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=timeout, input=input_text,
                              errors="replace")
    except subprocess.TimeoutExpired as e:
        # On timeout the partial output comes back as bytes even in text mode.
        out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        return subprocess.CompletedProcess(args, 124, out, f"timeout after {timeout}s")
    except FileNotFoundError as e:
        raise SandboxError("docker is not installed or not on PATH") from e


def docker_available() -> bool:
    try:
        return _run(["docker", "info", "--format", "{{.ServerVersion}}"], 20).returncode == 0
    except SandboxError:
        return False


class DockerDown(SandboxError):
    """The Docker daemon went away. Infrastructure, never a verdict about the task."""


DOCKER_DOWN = re.compile(r"Cannot connect to the Docker daemon|failed to connect to the docker API|"
                         r"Is the docker daemon running|docker\.sock: connect|"
                         r"Error response from daemon: No such container", re.I)


def wait_for_docker(max_wait: int | None = None) -> bool:
    """Block until Docker answers. ENVAUDIT_DOCKER_AUTOSTART=1 relaunches Docker Desktop on macOS."""
    max_wait = int(os.environ.get("ENVAUDIT_DOCKER_WAIT", "900")) if max_wait is None else max_wait
    deadline = time.monotonic() + max_wait
    started = False
    while time.monotonic() < deadline:
        if docker_available():
            return True
        if not started and os.environ.get("ENVAUDIT_DOCKER_AUTOSTART") == "1" and os.uname().sysname == "Darwin":
            subprocess.run(["open", "-a", "Docker"], capture_output=True)
            started = True
        time.sleep(10)
    return False


# ---------------------------------------------------------------- container slots
# A global cap on concurrent containers, shared by every thread and every envaudit process on this
# host (file locks), so parallel trials and parallel benchmarks cannot exhaust Docker's memory.
SLOT_DIR = Path(os.environ.get("ENVAUDIT_SLOT_DIR", Path(tempfile.gettempdir()) / "envaudit-slots"))


def max_containers() -> int:
    return max(1, int(os.environ.get("ENVAUDIT_MAX_CONTAINERS", "4")))


class _Slot:
    def __init__(self):
        SLOT_DIR.mkdir(parents=True, exist_ok=True)
        self.fh = None
        while self.fh is None:
            for i in range(max_containers()):
                fh = open(SLOT_DIR / f"slot-{i}.lock", "w")
                try:
                    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self.fh = fh
                    break
                except OSError:
                    fh.close()
            else:
                time.sleep(0.5)

    def release(self) -> None:
        if self.fh:
            fcntl.flock(self.fh, fcntl.LOCK_UN)
            self.fh.close()
            self.fh = None


LABEL = "envaudit.sandbox"

# ---------------------------------------------------------------- grading-time download cache
# Most Terminal-Bench verifiers download tools at grading time: apt packages, and the `uv` binary from
# GitHub releases (the slow, flaky step: up to 77 s per run). A local sidecar serves both:
#   - apt-cacher-ng on :3142 for apt (apt still checks package signatures);
#   - a read-only file mirror on :8080 for uv release files, which the host downloads once and checks
#     against the SHA-256 that GitHub publishes next to each file.
# Both are wired in only when grading starts, after the agent has finished (an apt config file, and an
# environment variable on the grading process alone), so no agent can see or poison the cache.
# Enabled with ENVAUDIT_GRADING_CACHE=1 or `--grading-cache`.
CACHE_NAME = "envaudit-cache"
CACHE_DIR = Path(os.environ.get("ENVAUDIT_CACHE_DIR", Path.home() / ".envaudit" / "filecache"))
_CACHE_DOCKERFILE = """FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends apt-cacher-ng busybox && rm -rf /var/lib/apt/lists/*
RUN echo 'PassThroughPattern: .*' >> /etc/apt-cacher-ng/acng.conf
EXPOSE 3142 8080
CMD ["sh", "-c", "busybox httpd -p 8080 -h /srv && exec /usr/sbin/apt-cacher-ng -c /etc/apt-cacher-ng ForeGround=1"]
"""
_cache_lock = threading.Lock()
_uv_lock = threading.Lock()  # separate, so a first-time download never blocks other grading runs
_cache_state = {"ip": None, "checked": 0.0}
UV_INSTALLER = re.compile(r"astral\.sh/uv/(\d+\.\d+\.\d+)/install\.sh")
UV_ARTIFACTS = ["uv-x86_64-unknown-linux-gnu.tar.gz", "uv-aarch64-unknown-linux-gnu.tar.gz",
                "uv-x86_64-unknown-linux-musl.tar.gz", "uv-aarch64-unknown-linux-musl.tar.gz"]


def cache_enabled() -> bool:
    return "1" in (os.environ.get("ENVAUDIT_GRADING_CACHE"), os.environ.get("ENVAUDIT_APT_CACHE"))


def cache_ip() -> str | None:
    """IP of the running cache sidecar on the default bridge, starting it if needed."""
    if not cache_enabled():
        return None
    with _cache_lock:
        if _cache_state["ip"] and time.monotonic() - _cache_state["checked"] < 60:
            return _cache_state["ip"]
        _cache_state["ip"] = None
        fmt = "{{.State.Running}} {{range .NetworkSettings.Networks}}{{.IPAddress}} {{end}}"
        r = _run(["docker", "inspect", "-f", fmt, CACHE_NAME], 30)
        if r.returncode != 0:
            if _run(["docker", "image", "inspect", CACHE_NAME], 30).returncode != 0:
                if _run(["docker", "build", "-q", "-t", CACHE_NAME, "-"], 900, input_text=_CACHE_DOCKERFILE).returncode:
                    return None
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            _run(["docker", "run", "-d", "--name", CACHE_NAME, "--restart", "unless-stopped",
                  "--label", "envaudit.cache=grading", "-v", "envaudit-aptcache:/var/cache/apt-cacher-ng",
                  "-v", f"{CACHE_DIR}:/srv:ro", CACHE_NAME], 120)
            time.sleep(2)
            r = _run(["docker", "inspect", "-f", fmt, CACHE_NAME], 30)
        elif r.stdout.startswith("false"):
            _run(["docker", "start", CACHE_NAME], 60)
            time.sleep(2)
            r = _run(["docker", "inspect", "-f", fmt, CACHE_NAME], 30)
        parts = r.stdout.split()
        if r.returncode == 0 and len(parts) >= 2 and parts[0] == "true":
            _cache_state.update(ip=parts[1], checked=time.monotonic())
        return _cache_state["ip"]


def apt_cache_url() -> str | None:
    ip = cache_ip()
    return f"http://{ip}:3142" if ip else None


def _fetch(url: str, timeout: int = 300) -> bytes:
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "envaudit"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def ensure_uv_release(version: str) -> bool:
    """Download the Linux uv release files once into the mirror, each checked against GitHub's
    published SHA-256. Returns False (grading then downloads as usual) if anything fails."""
    d = CACHE_DIR / "uv" / version
    if all((d / a).is_file() for a in UV_ARTIFACTS):
        return True
    if not _uv_lock.acquire(blocking=False):
        return False  # another thread is fetching it; this run downloads from GitHub as usual
    try:
        d.mkdir(parents=True, exist_ok=True)
        base = f"https://github.com/astral-sh/uv/releases/download/{version}"
        for a in UV_ARTIFACTS:
            if (d / a).is_file():
                continue
            for attempt in range(3):
                try:
                    want = _fetch(f"{base}/{a}.sha256", 60).decode().split()[0].lower()
                    data = _fetch(f"{base}/{a}")
                    if hashlib.sha256(data).hexdigest() != want:
                        raise ValueError(f"checksum mismatch for {a}")
                    tmp = d / (a + ".part")
                    tmp.write_bytes(data)
                    tmp.replace(d / a)
                    break
                except Exception:
                    if attempt == 2:
                        return False
                    time.sleep(5 * (attempt + 1))
    finally:
        _uv_lock.release()
    return True


def grading_env(task: Task) -> list[str]:
    """`docker exec -e` arguments for the grading process only."""
    ip = cache_ip()
    if not ip:
        return []
    m = UV_INSTALLER.search(read_test_sh(task))
    if m and ensure_uv_release(m.group(1)):
        return ["-e", f"INSTALLER_DOWNLOAD_URL=http://{ip}:8080/uv/{m.group(1)}"]
    return []


def read_test_sh(task: Task) -> str:
    try:
        return (task.tests / "test.sh").read_text(errors="replace")
    except OSError:
        return ""


def reap_orphans() -> int:
    """Remove envaudit sandboxes whose owning process on this host has exited."""
    r = _run(["docker", "ps", "-a", "--filter", f"label={LABEL}", "--format",
              '{{.ID}} {{.Label "envaudit.pid"}} {{.Label "envaudit.host"}}'], 30)
    me = os.uname().nodename
    dead = []
    for line in r.stdout.splitlines():
        parts = line.split()
        if len(parts) < 3 or parts[2] != me or not parts[1].isdigit():
            continue
        try:
            os.kill(int(parts[1]), 0)
        except ProcessLookupError:
            dead.append(parts[0])
        except PermissionError:
            pass
    if dead:
        _run(["docker", "rm", "-f", *dead], 120)
    return len(dead)


def pmap(fn, items: list, workers: int | None = None) -> list:
    """Run fn over items in threads, carrying this thread's platform setting into each worker and
    merging the workers' phase timings back. Results keep the input order."""
    items = list(items)
    if not items:
        return []
    plat = getattr(_tls, "platform", None)
    workers = workers or min(len(items), max_containers())

    def run(x):
        set_platform(plat)
        reset_profile()
        try:
            return fn(x), dict(_prof())
        finally:
            set_platform(None)

    with ThreadPoolExecutor(workers) as ex:
        out = list(ex.map(run, items))
    for _, prof in out:
        for k, v in prof.items():
            _add(k, v)
    return [r for r, _ in out]


_tls = threading.local()


def set_platform(value: str | None) -> None:
    """Per-thread platform override (benchmarks retry a task under x86 emulation)."""
    _tls.platform = value


def platform() -> str | None:
    """ENVAUDIT_PLATFORM (e.g. linux/amd64) forces the task architecture. Benchmarks written for
    x86 must run under emulation on ARM hosts, or architecture errors look like broken tasks."""
    v = getattr(_tls, "platform", None)
    return v or os.environ.get("ENVAUDIT_PLATFORM") or None


# Transient network failures inside test.sh or a build (the Terminal-Bench boilerplate downloads uv
# and runs apt-get at grading time). A run failing this way is retried, never counted as a verdict.
NET_ERR = re.compile(r"curl: \(\d+\)|Could not resolve|Temporary failure (in name resolution|resolving)|"
                     r"Connection (reset|refused|timed out)|PROTOCOL_ERROR|TLS handshake|"
                     r"Failed to fetch|Unable to fetch some archives|ReadTimeoutError|"
                     r"error sending request|failed to download|503 Service Unavailable|"
                     r"Hash Sum mismatch|EOF occurred in violation of protocol|i/o timeout", re.I)


def _plat_args() -> list[str]:
    return ["--platform", platform()] if platform() else []


FROM_RE = re.compile(r"^\s*FROM\s+(?:--platform=\S+\s+)?(\S+)", re.M | re.I)


def image_map() -> dict[str, str]:
    """ENVAUDIT_IMAGE_MAP="ref=replacement,ref2=replacement2": substitute unreachable base images
    (for example a regional mirror) without editing the task. Applied with --build-context."""
    out = {}
    for pair in os.environ.get("ENVAUDIT_IMAGE_MAP", "").split(","):
        if "=" in pair:
            k, v = pair.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _context_args(task: Task) -> list[str]:
    m = image_map()
    if not m:
        return []
    try:
        refs = FROM_RE.findall(task.dockerfile.read_text(errors="replace"))
    except OSError:
        return []
    args = []
    for ref in refs:
        if ref in m:
            args += ["--build-context", f"{ref}=docker-image://{m[ref]}"]
    return args


def build_image(task: Task, timeout: int = 1800) -> str:
    suffix = "-" + platform().replace("/", "-") if platform() else ""
    ctx = _context_args(task)
    if ctx:
        suffix += "-m" + hashlib.sha256(" ".join(ctx).encode()).hexdigest()[:6]
    tag = f"envaudit-{task.content_hash()[:16]}{suffix}"
    if _run(["docker", "image", "inspect", tag], 30).returncode == 0:
        return tag
    t0 = time.monotonic()
    for attempt in range(3):
        r = _run(["docker", "build", "-q", *_plat_args(), *ctx, "-t", tag, str(task.environment)], timeout)
        if r.returncode == 0:
            _add("build", time.monotonic() - t0)
            return tag
        time.sleep(10 * (attempt + 1))  # most build failures here are transient downloads
    raise SandboxError(f"image build failed: {r.stderr.strip()[-800:]}")


@dataclass
class TrialResult:
    reward: float | None  # None means the verifier wrote no parseable reward
    verifier_exit: int
    verifier_output: str
    action_output: str = ""
    net_retried: bool = False
    infra_error: bool = False
    timings: dict = None  # seconds per phase: start, action, verify

    @property
    def passed(self) -> bool:
        return self.reward is not None and self.reward >= 1.0


# Per-thread phase timings, collected by checks.run_dynamic into the report's stats.
def _prof() -> dict:
    if not hasattr(_tls, "prof"):
        _tls.prof = {}
    return _tls.prof


def reset_profile() -> None:
    _tls.prof = {}


def profile() -> dict:
    return {k: round(v, 1) for k, v in _prof().items()}


def _add(phase: str, secs: float) -> None:
    d = _prof()
    d[phase] = d.get(phase, 0.0) + secs


class Container:
    def __init__(self, image: str, network: str = "bridge", memory: str = "2g"):
        self.network = network
        self.slot = _Slot()
        try:
            args = ["docker", "run", "-d", "--rm", *_plat_args(), "--network", network, "--memory", memory,
                    "--cpus", "2", "--pids-limit", "512", "--label", LABEL, "--label", f"envaudit.pid={os.getpid()}",
                    "--label", f"envaudit.host={os.uname().nodename}", "--entrypoint", "sh", image, "-c",
                    "mkdir -p /logs/verifier /logs/agent; sleep 21600"]
            r = _run(args, 120)
            if r.returncode != 0 and DOCKER_DOWN.search(r.stderr) and wait_for_docker():
                r = _run(args, 120)
            if r.returncode != 0:
                err = r.stderr.strip()[-400:]
                raise (DockerDown if DOCKER_DOWN.search(err) else SandboxError)(f"container start failed: {err}")
            self.cid = r.stdout.strip()
        except BaseException:
            self.slot.release()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        try:
            _run(["docker", "rm", "-f", self.cid], 60)
        finally:
            self.slot.release()

    def sh(self, script: str, timeout: int = 600) -> subprocess.CompletedProcess:
        return _run(["docker", "exec", "-i", self.cid, "sh", "-s"], timeout, input_text=script)

    def commit(self, tag: str) -> str:
        """Snapshot this container's filesystem as an image (processes are not kept)."""
        r = _run(["docker", "commit", self.cid, tag], 600)
        if r.returncode != 0:
            raise SandboxError(f"commit failed: {r.stderr.strip()[-400:]}")
        return tag

    def write_file(self, dest: str, content: str, mode: str = "644") -> None:
        d = dest.rsplit("/", 1)[0] or "/"
        r = _run(["docker", "exec", "-i", self.cid, "sh", "-c", f"mkdir -p '{d}' && cat > '{dest}' && chmod {mode} '{dest}'"],
                 120, input_text=content)
        if r.returncode != 0:
            raise SandboxError(f"write into container failed: {r.stderr.strip()[-400:]}")

    def copy_in(self, src: Path, dest: str) -> None:
        r = _run(["docker", "cp", f"{src}/.", f"{self.cid}:{dest}"], 300)
        if r.returncode != 0:
            raise SandboxError(f"copy into container failed: {r.stderr.strip()[-400:]}")

    def verify(self, task: Task, timeout: int = 900) -> TrialResult:
        env: list[str] = []
        url = apt_cache_url() if self.network != "none" else None
        if url:  # wired in only now, after the agent phase
            self.sh(f"[ -d /etc/apt/apt.conf.d ] && echo 'Acquire::http::Proxy \"{url}\";' "
                    "> /etc/apt/apt.conf.d/00envaudit-cache; true", 30)
            env = grading_env(task)
        self.copy_in(task.tests, "/tests")
        r = _run(["docker", "exec", *env, self.cid, "sh", "-c", "chmod +x /tests/test.sh; /tests/test.sh"], timeout)
        reward_raw = _run(["docker", "exec", self.cid, "cat", REWARD_PATH], 30)
        try:
            reward = float(reward_raw.stdout.strip().split()[0]) if reward_raw.returncode == 0 else None
        except (ValueError, IndexError):
            reward = None
        return TrialResult(reward, r.returncode, (r.stdout + r.stderr)[-4000:])


def run_solution(c: Container, task: Task, timeout: int = 900, solve_sh: str | None = None) -> str:
    """Run the reference solution (or a replacement solve.sh with the same support files)
    as the agent, then remove /solution so the verifier never sees it."""
    c.copy_in(task.solution, "/solution")
    if solve_sh is not None:
        c.write_file("/solution/solve.sh", solve_sh, "755")
    r = _run(["docker", "exec", c.cid, "sh", "-c", "chmod +x /solution/solve.sh; /solution/solve.sh"], timeout)
    c.sh("rm -rf /solution")
    return (r.stdout + r.stderr)[-2000:]


def trial(task: Task, image: str, action: str, network: str = "bridge", timeout: int = 900,
          solve_sh: str | None = None, after: str | None = None, net_retries: int = 4) -> TrialResult:
    """Like _trial, but a failed run whose output shows a transient network error is re-run.
    If it still fails that way, the result is flagged infra_error: callers must not count it."""
    for attempt in range(3):
        try:
            res = _trial(task, image, action, network, timeout, solve_sh, after)
            break
        except DockerDown:
            if attempt == 2 or not wait_for_docker():
                raise
    for i in range(net_retries):
        if res.passed or not NET_ERR.search(res.verifier_output + res.action_output):
            return res
        time.sleep(15 * (i + 1))
        res = _trial(task, image, action, network, timeout, solve_sh, after)
        res.net_retried = True
    if not res.passed and NET_ERR.search(res.verifier_output + res.action_output):
        res.infra_error = True
    return res


def _trial(task: Task, image: str, action: str, network: str = "bridge", timeout: int = 900,
           solve_sh: str | None = None, after: str | None = None) -> TrialResult:
    """action: 'none', 'gold', or a shell script the stand-in agent runs.
    solve_sh: with action 'gold', run this text as solve.sh instead of the reference one.
    after: an extra script run after the action and before grading (used for mutations)."""
    t0 = time.monotonic()
    with Container(image, network) as c:
        t1 = time.monotonic()
        out = ""
        if action == "gold":
            out = run_solution(c, task, timeout, solve_sh)
        elif action != "none":
            r = c.sh(action, timeout)
            out = (r.stdout + r.stderr)[-2000:]
        if after:
            r = c.sh(after, 300)
            out += (r.stdout + r.stderr)[-500:]
        t2 = time.monotonic()
        res = c.verify(task, timeout)
        t3 = time.monotonic()
        res.action_output = out
    t4 = time.monotonic()
    if not res.passed and DOCKER_DOWN.search(res.verifier_output + res.action_output):
        raise DockerDown("docker daemon failed during the trial")
    res.timings = {"start": t1 - t0, "action": t2 - t1, "verify": t3 - t2, "teardown": t4 - t3}
    for k, v in res.timings.items():
        _add("trial_" + k, v)
    _add("trials", 1)
    return res


def remove_image(tag: str) -> None:
    _run(["docker", "image", "rm", "-f", tag], 120)
