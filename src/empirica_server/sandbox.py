"""Run one task in a separate process with hard limits.

The child gets a scrubbed environment (no database URL, no cloud credentials), a private working
directory, and kernel-enforced limits on memory, CPU time, file size and open files. It talks to
its parent only through JSON lines on a dedicated pipe. No user code is ever executed; the limits
guard against hostile *data*: parser bugs, memory bombs and pathological inputs.
"""

from __future__ import annotations

import json
import os
import resource
import selectors
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

EVENT_LIMIT = 64 << 20


@dataclass(frozen=True)
class Outcome:
    """What happened to a task."""

    ok: bool
    result: dict[str, Any] | None
    error: str | None
    error_kind: str | None  # data, measurement, timeout, memory, cancelled or internal
    detail: dict[str, Any]
    cpu_seconds: float
    peak_memory_mb: float


def _limits(memory_mb: int, cpu_seconds: int) -> Callable[[], None]:
    def apply() -> None:
        os.setsid()
        resource.setrlimit(resource.RLIMIT_AS, (memory_mb << 20, memory_mb << 20))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 5))
        resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 30, 1 << 30))
        resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    return apply


def _environment(directory: Path) -> dict[str, str]:
    keep = {k: os.environ[k] for k in ("PATH", "LANG", "LC_ALL", "VIRTUAL_ENV")
            if k in os.environ}
    # The child runs in another directory, so it is told where this very copy of the code lives.
    code = [str(Path(__file__).resolve().parents[1])]
    code += [str(Path(p).resolve()) for p in os.environ.get("PYTHONPATH", "").split(os.pathsep)
             if p]
    return {**keep, "PYTHONPATH": os.pathsep.join(code), "HOME": str(directory),
            "TMPDIR": str(directory), "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}


def run_task(task: str, directory: Path, params: dict[str, Any], *, timeout: float,
             memory_mb: int, on_progress: Callable[[dict[str, Any]], None],
             should_stop: Callable[[], bool], processes: int = 1) -> Outcome:
    """Execute ``task`` on the files in ``directory`` and wait for it.

    ``memory_mb`` is for the whole job. The kernel limit is per process, so a task that starts
    ``processes`` helpers gives each of them, and itself, an equal part.
    """
    (directory / "params.json").write_text(json.dumps(params))
    read_end, write_end = os.pipe()
    started = time.monotonic()
    process = subprocess.Popen(
        [sys.executable, "-m", "empirica_server.sandbox", task, str(directory), str(write_end)],
        env=_environment(directory), cwd=directory, pass_fds=(write_end,),
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        preexec_fn=_limits(memory_mb // (processes + 1 if processes > 1 else 1),
                           int(timeout) + 30))
    os.close(write_end)
    os.set_blocking(read_end, False)
    assert process.stderr is not None
    os.set_blocking(process.stderr.fileno(), False)
    final: dict[str, Any] | None = None
    buffer, errors, stopped = b"", b"", None
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(read_end, selectors.EVENT_READ, "events")
            selector.register(process.stderr, selectors.EVENT_READ, "stderr")
            while selector.get_map():
                for key, _ in selector.select(timeout=0.5):
                    chunk = os.read(key.fd, 1 << 16)
                    if not chunk:
                        selector.unregister(key.fileobj)
                    elif key.data == "stderr":
                        errors = (errors + chunk)[-20_000:]
                    else:
                        buffer += chunk
                        *lines, buffer = buffer.split(b"\n")
                        for line in lines:
                            message = json.loads(line)
                            if message["kind"] == "progress":
                                on_progress(message["payload"])
                            else:
                                final = message
                if _exited(process.pid):
                    _kill(process)  # helpers that outlive it would hold the pipes open
                if stopped is None:
                    if time.monotonic() - started > timeout:
                        stopped = "timeout"
                    elif should_stop():
                        stopped = "cancelled"
                    elif len(buffer) > EVENT_LIMIT:
                        stopped = "internal"
                    if stopped:
                        _kill(process)
    finally:
        _kill(process)
        os.close(read_end)
        process.stderr.close()
        _, status, usage = os.wait4(process.pid, 0) if process.returncode is None else (
            0, 0, resource.getrusage(resource.RUSAGE_CHILDREN))
        process.returncode = os.waitstatus_to_exitcode(status)
    used = usage.ru_utime + usage.ru_stime, usage.ru_maxrss / 1024
    if final is not None and final["kind"] == "result" and stopped is None:
        return Outcome(True, final["payload"], None, None, {}, *used)
    if final is not None and stopped is None:
        return Outcome(False, None, final["payload"]["message"], final["payload"]["kind"],
                       final["payload"].get("detail", {}), *used)
    kind = stopped or ("memory" if b"MemoryError" in errors else "internal")
    text = {"timeout": f"stopped after {timeout:.0f} seconds",
            "cancelled": "cancelled by the user",
            "memory": f"needed more than {memory_mb} MB of memory",
            "internal": "the task ended unexpectedly"}[kind]
    return Outcome(False, None, text, kind, {"stderr": errors.decode(errors="replace")}, *used)


def _exited(pid: int) -> bool:
    """Has the process ended? Leaves it to be reaped later."""
    return os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None


def _kill(process: subprocess.Popen[bytes]) -> None:
    """Kill the whole process group, including any simulation workers."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        return


def _main(task: str, directory: Path, descriptor: int) -> None:
    channel = os.fdopen(descriptor, "w", buffering=1)

    def send(kind: str, payload: dict[str, Any]) -> None:
        channel.write(json.dumps({"kind": kind, "payload": payload}, allow_nan=False) + "\n")

    # Imported here so that a broken install is reported as a task error.
    try:
        from empirica.experiments import EmptySliceError, MeasurementRejected
        from empirica.tabular import DataError
        from empirica_server.tasks import TASKS

        params = json.loads((directory / "params.json").read_text())
        out = directory / "out"
        out.mkdir(exist_ok=True)
        try:
            send("result", TASKS[task](directory, params, send, out))
        except MeasurementRejected as exc:
            send("error", {"kind": "measurement", "message": str(exc),
                           "detail": {"experiment": exc.experiment}})
        except (DataError, EmptySliceError) as exc:
            send("error", {"kind": "data", "message": str(exc)})
        except MemoryError:
            send("error", {"kind": "memory", "message": "the task ran out of memory"})
        except ValueError as exc:
            # Library-level validation messages are written for users; tracebacks are not.
            send("error", {"kind": "data", "message": str(exc)[:500]})
    finally:
        channel.close()


if __name__ == "__main__":
    _main(sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]))
