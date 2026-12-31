"""Run commands and manage long-running background jobs (simulations, builds, scripts).

Jobs survive agent restarts: each one lives in its own folder with its output log,
its exit code and its metadata. Nothing here asks the user anything; approval is applied by
the agent's approval gate before these functions are called.
"""
import json
import os
import re
import signal
import subprocess
import time
import uuid
from pathlib import Path

import psutil

JOBS_DIR = Path(os.getenv("PRAXIS_JOBS_DIR", str(Path.home() / ".praxis" / "jobs")))
MAX_OUTPUT_CHARS = 8000
MAX_LINE_CHARS = 300
_ID_RE = re.compile(r"^[\w-]{1,64}$")
_SECRET_ENV = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL)", re.I)

# Best-effort safety net. The real control is that the user sees the exact command first.
_BLOCKED = [
    (r"\bsudo\b|\bpkexec\b|\bdoas\b|(?:^|[;&|(]|\$\()\s*su(?:\s|$)", "privilege escalation is not allowed"),
    (r"\brm\s+(?:-\S+\s+)*-\S*[rR]\S*\s+(?:-\S+\s+)*(?:/|~|\$HOME|/\*|\*)(?:\s|$)",
     "recursive delete of a root, home or wildcard path is not allowed"),
    (r"\bmkfs(?:\.\w+)?\b|\bdd\b[^|;&]*\bof=/dev/", "writing to disks or filesystems is not allowed"),
    (r"\b(?:shutdown|reboot|poweroff|halt)\b|\binit\s+[06]\b|\bsystemctl\s+(?:poweroff|reboot|halt)\b",
     "shutting down or rebooting is not allowed"),
    (r":\(\)\s*\{", "fork bombs are not allowed"),
    (r"\b(?:curl|wget)\b[^|;&]*\|\s*(?:sudo\s+)?(?:ba|z|da)?sh\b", "piping downloads into a shell is not allowed"),
    (r"\bchmod\s+(?:-\S+\s+)*-\S*R\S*\s+\S+\s+/(?:\s|$)", "recursive permission change on / is not allowed"),
]
_BLOCKED = [(re.compile(p), why) for p, why in _BLOCKED]

ERROR_RE = re.compile(
    r"\b(?:error|errors|fatal|failed|failure|exception|traceback|segmentation fault|core dumped|"
    r"panic|assertion|aborted|abort)\b", re.I)
WARN_RE = re.compile(r"\bwarn(?:ing|ings)?\b", re.I)


def check_command(command: str) -> str | None:
    """Return the reason a command is refused, or None if it may be shown for approval."""
    if not command.strip():
        return "the command is empty"
    for rx, why in _BLOCKED:
        if rx.search(command):
            return why
    return None


def clean_env() -> dict:
    """The agent's environment without anything that looks like a credential."""
    return {k: v for k, v in os.environ.items() if not _SECRET_ENV.search(k)}


def truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    head, tail = limit * 3 // 8, limit * 5 // 8
    return f"{text[:head]}\n...[{len(text) - head - tail} characters omitted]...\n{text[-tail:]}"


def _cwd(cwd: str | None) -> str:
    p = Path(cwd).expanduser() if cwd else Path.home()
    if not p.is_dir():
        raise ValueError(f"working directory does not exist: {p}")
    return str(p)


def run_command(command: str, cwd: str | None = None, timeout: int = 60) -> dict:
    """Run a command to completion (or timeout) and return its exit code and output."""
    why = check_command(command)
    if why:
        raise ValueError(f"Refused: {why}.")
    timeout = max(1, min(int(timeout), 300))
    p = subprocess.Popen(["bash", "-c", command], cwd=_cwd(cwd), stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True,
                         errors="replace", env=clean_env(), start_new_session=True)
    timed_out = False
    try:
        out, _ = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        os.killpg(p.pid, signal.SIGKILL)
        out, _ = p.communicate()
    return {"exit_code": None if timed_out else p.returncode, "timed_out": timed_out,
            "timeout": timeout, "output": truncate(out or "")}


# ------------------------------------------------------------------ background jobs

_procs: dict[str, subprocess.Popen] = {}


def _dir(job_id: str) -> Path:
    if not _ID_RE.match(job_id or ""):
        raise ValueError("invalid job id")
    d = JOBS_DIR / job_id
    if not (d / "meta.json").exists():
        raise KeyError(f"no job with id {job_id!r}")
    return d


def start(command: str, cwd: str | None = None, name: str = "") -> dict:
    why = check_command(command)
    if why:
        raise ValueError(f"Refused: {why}.")
    workdir = _cwd(cwd)
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    job_id = time.strftime("%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
    d = JOBS_DIR / job_id
    d.mkdir()
    with open(d / "out.log", "wb") as out:
        p = subprocess.Popen(
            ["bash", "-c", 'bash -c "$1"; echo $? > "$2"', "praxis", command, str(d / "exit")],
            cwd=workdir, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            env=clean_env(), start_new_session=True)
    _procs[job_id] = p
    meta = {"id": job_id, "name": name.strip() or command[:60], "command": command, "cwd": workdir,
            "pid": p.pid, "started": time.time(), "stop_requested": False,
            "create_time": psutil.Process(p.pid).create_time()}
    (d / "meta.json").write_text(json.dumps(meta))
    return status(job_id)


def _alive(meta: dict) -> bool:
    try:
        proc = psutil.Process(meta["pid"])
        return (proc.status() != psutil.STATUS_ZOMBIE
                and abs(proc.create_time() - meta["create_time"]) < 1.5)  # guards against pid reuse
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


def status(job_id: str) -> dict:
    d = _dir(job_id)
    meta = json.loads((d / "meta.json").read_text())
    if job_id in _procs:
        _procs[job_id].poll()  # reap, so a finished job is not left as a zombie
    exit_file = d / "exit"
    exit_code = None
    if exit_file.exists():
        try:
            exit_code = int(exit_file.read_text().strip())
        except ValueError:
            exit_code = None
    running = exit_code is None and _alive(meta)
    if running:
        state = "running"
    elif exit_code == 0:
        state = "finished"
    elif exit_code is not None:
        state = "failed"
    else:
        state = "stopped" if meta.get("stop_requested") else "lost"
    log = d / "out.log"
    end = time.time() if running else (exit_file.stat().st_mtime if exit_file.exists() else log.stat().st_mtime)
    return {"id": job_id, "name": meta["name"], "command": meta["command"], "cwd": meta["cwd"],
            "state": state, "exit_code": exit_code, "runtime_s": round(end - meta["started"], 1),
            "log_bytes": log.stat().st_size if log.exists() else 0, "log": str(log)}


def list_jobs(limit: int = 15) -> list[dict]:
    if not JOBS_DIR.exists():
        return []
    ids = sorted((p.name for p in JOBS_DIR.iterdir() if (p / "meta.json").exists()), reverse=True)
    return [status(i) for i in ids[:limit]]


def _read_lines(path: Path, max_bytes: int = 20_000_000) -> list[str]:
    size = path.stat().st_size
    with open(path, "rb") as f:
        if size > max_bytes:
            f.seek(size - max_bytes)
        data = f.read()
    return data.decode("utf-8", errors="replace").splitlines()


def output(job_id: str, tail: int = 50, grep: str = "") -> dict:
    d = _dir(job_id)
    lines = _read_lines(d / "out.log") if (d / "out.log").exists() else []
    total = len(lines)
    if grep:
        rx = re.compile(grep, re.I)
        lines = [f"{i}: {ln}" for i, ln in enumerate(lines, 1) if rx.search(ln)]
    lines = lines[-max(1, min(int(tail), 400)):]
    text = "\n".join(ln[:MAX_LINE_CHARS] for ln in lines)
    return {"total_lines": total, "shown": len(lines), "text": truncate(text)}


def wait(job_id: str, timeout: int = 60, until: str = "") -> dict:
    """Block until the job ends, new output matches `until`, or `timeout` seconds pass."""
    d = _dir(job_id)
    rx = re.compile(until, re.I | re.M) if until else None
    timeout = max(1, min(int(timeout), 120))
    log = d / "out.log"
    offset = log.stat().st_size if log.exists() else 0
    t0, matched, new = time.time(), False, ""
    while True:
        st = status(job_id)
        if log.exists() and log.stat().st_size > offset:
            with open(log, "rb") as f:
                f.seek(offset)
                new = f.read().decode("utf-8", errors="replace")
        if rx and rx.search(new):
            matched = True
            break
        if st["state"] != "running" or time.time() - t0 >= timeout:
            break
        time.sleep(0.5)
    st = status(job_id)
    tail = "\n".join(ln[:MAX_LINE_CHARS] for ln in new.splitlines()[-40:])
    return {"status": st, "matched": matched, "waited_s": round(time.time() - t0, 1),
            "new_output": truncate(tail, 4000)}


def stop(job_id: str) -> dict:
    d = _dir(job_id)
    meta = json.loads((d / "meta.json").read_text())
    if status(job_id)["state"] != "running":
        return status(job_id)
    meta["stop_requested"] = True
    (d / "meta.json").write_text(json.dumps(meta))
    for sig, grace in ((signal.SIGTERM, 5.0), (signal.SIGKILL, 2.0)):
        try:
            os.killpg(meta["pid"], sig)
        except ProcessLookupError:
            break
        end = time.time() + grace
        while time.time() < end:
            if job_id in _procs:
                _procs[job_id].poll()
            if not _alive(meta):
                return status(job_id)
            time.sleep(0.2)
    return status(job_id)


# ------------------------------------------------------------------ log scanning

def scan_lines(lines: list[str], pattern: str = "", max_matches: int = 20) -> dict:
    custom = re.compile(pattern, re.I) if pattern else None
    errors = warnings = 0
    matches = []
    for i, ln in enumerate(lines, 1):
        is_err, is_warn = bool(ERROR_RE.search(ln)), bool(WARN_RE.search(ln))
        is_custom = bool(custom and custom.search(ln))
        errors += is_err and not is_custom
        warnings += is_warn and not is_err
        if (is_custom or is_err or is_warn) and len(matches) < max(1, min(int(max_matches), 60)):
            kind = "match" if is_custom else "error" if is_err else "warning"
            matches.append(f"{i} [{kind}]: {ln[:MAX_LINE_CHARS]}")
    custom_count = sum(1 for ln in lines if custom.search(ln)) if custom else None
    return {"lines": len(lines), "errors": errors, "warnings": warnings, "custom_matches": custom_count,
            "matches": matches, "last_lines": [ln[:MAX_LINE_CHARS] for ln in lines[-8:]]}


def format_scan(res: dict) -> str:
    out = [f"{res['lines']} lines: {res['errors']} error-like, {res['warnings']} warning-like"
           + (f", {res['custom_matches']} matching your pattern" if res["custom_matches"] is not None else "")]
    if res["matches"]:
        out.append("First matches (line number, kind):")
        out += res["matches"]
    out.append("Last lines:")
    out += res["last_lines"]
    return truncate("\n".join(out))
