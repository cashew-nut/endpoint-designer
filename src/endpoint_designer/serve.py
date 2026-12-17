"""Start a local model server for the length of one command, when it isn't
already running.

When a role's model is on this machine (a localhost URL) and nothing answers
there, the commands that call models (`build`, `models --check`, `eval
extract`) start its server in the background at their first model call, wait
until it answers, and stop it when they finish. A server that is already
running is used as it is and left running, and a command whose answers are
all cached starts nothing.

Which server to start is known for Apple's on-device model:

  model / port           | command
  -----------------------|---------------------------------------------
  port 1976              | `fm serve`           (macOS 27)
  `foundation`, or 9999  | `afm`                (macOS 26; brew install afm)

Settings (environment or .env), each also per role
(DESIGNER_LLM_TRIAGE_SERVE, ...):

  DESIGNER_LLM_SERVE           auto (default): the table above
                               off: never start anything
                               a command, e.g. `ollama serve` or
                               `afm --port {port}`: start that instead
  DESIGNER_LLM_SERVE_TIMEOUT   seconds to wait for it to answer (default 90)
"""
from __future__ import annotations

import contextlib
import os
import shlex
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import requests

from . import llm

AFM_PORT = 9999
FM_PORT = 1976
OFF = ("off", "no", "none", "false", "0")
DEFAULT_TIMEOUT = 90.0
INSTALL = {"afm": "install it with `brew install afm`",
           "fm": "it comes with macOS 27; run `sudo fm license` once first"}


@dataclass(frozen=True)
class Plan:
    """How to serve one local model: where it should answer, and what to run."""
    host: str
    port: int
    base_url: str
    command: tuple[str, ...]  # empty: nothing known to start
    timeout: float = DEFAULT_TIMEOUT

    @property
    def name(self) -> str:
        return Path(self.command[0]).name if self.command else ""


def _env() -> dict[str, str]:
    return {**llm._dotenv(), **os.environ}


def _setting(env: dict[str, str], role: str, name: str) -> str:
    return (env.get(f"DESIGNER_LLM_{role.upper()}_{name}") or env.get(f"DESIGNER_LLM_{name}") or "").strip()


def plan_for(cfg: llm.ModelConfig, env: dict[str, str] | None = None) -> Plan | None:
    """How `cfg`'s model would be served here, or None: not a local server,
    or serving is turned off. A Plan with no command means a local server
    this module doesn't know how to start (set DESIGNER_LLM_SERVE)."""
    if cfg.is_rules or not cfg.base_url:
        return None
    url = urlparse(cfg.base_url if "//" in cfg.base_url else f"http://{cfg.base_url}")
    host = (url.hostname or "").lower()
    if host not in llm.LOCAL_HOSTS:
        return None
    env = _env() if env is None else env
    choice = _setting(env, cfg.role, "SERVE") or "auto"
    if choice.lower() in OFF:
        return None
    try:
        timeout = float(_setting(env, cfg.role, "SERVE_TIMEOUT") or DEFAULT_TIMEOUT)
    except ValueError as exc:
        raise llm.LLMError("DESIGNER_LLM_SERVE_TIMEOUT must be a number of seconds, "
                           f"not {_setting(env, cfg.role, 'SERVE_TIMEOUT')!r}") from exc
    port = url.port or (443 if url.scheme == "https" else 80)
    if choice.lower() != "auto":
        command = tuple(shlex.split(choice.replace("{port}", str(port))))
    elif port == FM_PORT:  # macOS 27's own server, whatever the model is called
        command = ("fm", "serve")
    elif cfg.model == "foundation" or port == AFM_PORT:
        command = ("afm",) if port == AFM_PORT else ("afm", "--port", str(port))
    else:
        command = ()
    return Plan(host, port, cfg.base_url.rstrip("/"), command, timeout)


def is_up(host: str, port: int, timeout: float = 0.5) -> bool:
    """Something accepts connections at host:port."""
    hosts = ("127.0.0.1", "::1") if host == "localhost" else (host,)
    for h in hosts:
        try:
            with socket.create_connection((h, port), timeout=timeout):
                return True
        except OSError:
            continue
    return False


def _answers(base_url: str) -> bool:
    """The server answers HTTP, and isn't still loading (503)."""
    try:
        return requests.get(f"{base_url}/models", timeout=2).status_code != 503
    except requests.RequestException:
        return False


class _Scope:
    """The servers looked at, and those started, within one `serving` block."""

    def __init__(self, log: Callable[[str], None], env: dict[str, str] | None):
        self.log, self.env = log, env
        self.seen: set[tuple[str, int]] = set()
        self.failed: set[tuple[str, int]] = set()  # couldn't be started: calls there fail at once
        self.started: list[tuple[Plan, subprocess.Popen, Path]] = []
        self.lock = threading.Lock()


_scope: _Scope | None = None


@contextlib.contextmanager
def serving(log: Callable[[str], None] = print, env: dict[str, str] | None = None) -> Iterator[None]:
    """Within this block, the first model call to a local server that isn't
    running starts it (see `ensure`); on the way out, every server started
    here is stopped. A command whose answers are all cached starts nothing."""
    global _scope
    outer, _scope = _scope, _Scope(log, env)
    try:
        yield
    finally:
        scope, _scope = _scope, outer
        for p, proc, out in scope.started:
            _stop(proc)
            log(f"stopped {p.name}")
            with contextlib.suppress(OSError):
                out.unlink()


def ensure(cfg: llm.ModelConfig) -> None:
    """Before a call to `cfg`'s model: inside a `serving` block, start its
    local server if nothing answers there yet. Once per server; calls from
    other threads wait for it. When it can't be started, that is reported
    once, and every call to it fails at once (LLMError) rather than waiting
    out its retries."""
    scope = _scope
    if scope is None:
        return
    p = plan_for(cfg, scope.env)
    if p is None:
        return
    key = (p.host, p.port)
    with scope.lock:
        if key not in scope.seen:
            scope.seen.add(key)
            if not is_up(p.host, p.port):
                proc = _start(p, scope.log)
                if proc is None:
                    scope.failed.add(key)
                else:
                    scope.started.append(proc)
        if key in scope.failed:
            # Said once above, at length; not waited out and retried on every call.
            raise llm.LLMError(f"no model server at {p.host}:{p.port}")


def _start(p: Plan, log) -> tuple[Plan, subprocess.Popen, Path] | None:
    where = f"{p.host}:{p.port}"
    if not p.command:
        log(f"nothing answers at {where}, and designer doesn't know which server that is: start it yourself, "
            "or set DESIGNER_LLM_SERVE to the command that starts it")
        return None
    exe = shutil.which(p.command[0])
    if exe is None:
        how = INSTALL.get(p.command[0], "install it, or set DESIGNER_LLM_SERVE to another command")
        log(f"nothing answers at {where}, and `{p.name}` isn't installed to start it: {how}. "
            "Model calls to it are skipped")
        return None
    fd, name = tempfile.mkstemp(prefix=f"designer-{p.name}-", suffix=".log")
    out = Path(name)
    log(f"starting `{shlex.join(p.command)}` for {where} (DESIGNER_LLM_SERVE=off to start it yourself)")
    with os.fdopen(fd, "wb") as fh:
        proc = subprocess.Popen([exe, *p.command[1:]], stdin=subprocess.DEVNULL, stdout=fh,
                                stderr=subprocess.STDOUT)
    t0 = time.monotonic()
    while time.monotonic() - t0 < p.timeout:
        if proc.poll() is not None:
            log(f"`{p.name}` exited ({proc.returncode}) before answering at {where}: "
                f"{_tail(out) or 'no output'}")
            out.unlink(missing_ok=True)
            return None
        if is_up(p.host, p.port) and _answers(p.base_url):
            log(f"{p.name} answers at {where} ({time.monotonic() - t0:.1f} s)")
            return p, proc, out
        time.sleep(0.25)
    _stop(proc)
    log(f"`{p.name}` didn't answer at {where} within {p.timeout:.0f} s: {_tail(out) or 'no output'} "
        "(DESIGNER_LLM_SERVE_TIMEOUT to wait longer)")
    out.unlink(missing_ok=True)
    return None


def _stop(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def _tail(path: Path, lines: int = 5) -> str:
    try:
        text = path.read_text(errors="replace").strip().splitlines()
    except OSError:
        return ""
    return " / ".join(text[-lines:])
