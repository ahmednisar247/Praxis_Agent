"""Run commands and manage long-running background jobs (simulations, builds, scripts).

Jobs survive agent restarts: each one lives in its own folder with its output log,
its exit code and its metadata. Nothing here asks the user anything; approval is applied by
the agent's approval gate before these functions are called.
"""
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

import psutil

JOBS_DIR = Path(os.getenv("PRAXIS_JOBS_DIR", str(Path.home() / ".praxis" / "jobs")))
MAX_OUTPUT_CHARS = 8000
MAX_LINE_CHARS = 300
MAX_READ_BYTES = 20_000_000
_ID_RE = re.compile(r"^[\w-]{1,64}$")
_SECRET_ENV = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL)", re.I)

# Best-effort safety net. The real control is that the user sees the exact command first.
_BLOCKED = [
    (r"\bsudo\b|\bpkexec\b|\bdoas\b|(?:^|[;&|(]|\$\()\s*su(?:\s|$)", "privilege escalation is not allowed"),
    (r"\brm\s+(?:-\S+\s+)*-\S*[rR]\S*\s+(?:-\S+\s+)*[\"']?(?:(?:~|\$HOME|\$\{HOME\})(?:/\*?)?|/\*?|\*)[\"']?"
     r"(?=\s|$|[;&|)])",
     "recursive delete of a root, home or wildcard path is not allowed"),
    (r"\bmkfs(?:\.\w+)?\b|\bdd\b[^|;&]*\bof=/dev/(?!null\b)", "writing to disks or filesystems is not allowed"),
    (r"(?:^|[;&|(]|\$\()\s*(?:shutdown|reboot|poweroff|halt)\b|\binit\s+[06]\b|\bsystemctl\s+(?:poweroff|reboot|halt)\b",
     "shutting down or rebooting is not allowed"),
    (r":\(\)\s*\{", "fork bombs are not allowed"),
    (r"\b(?:curl|wget)\b[^|;&]*\|\s*(?:sudo\s+)?(?:ba|z|da)?sh\b", "piping downloads into a shell is not allowed"),
    (r"\bchmod\s+(?:-\S+\s+)*-\S*R\S*\s+\S+\s+/(?:\s|$)", "recursive permission change on / is not allowed"),
]
_BLOCKED = [(re.compile(p, re.M), why) for p, why in _BLOCKED]

ERROR_RE = re.compile(
    r"\b(?:error|errors|fatal|failed|failure|exception|traceback|segmentation fault|core dumped|"
    r"panic|assertion|aborted|abort)\b|(?-i:\b\w+(?:Error|Exception)\b)", re.I)
WARN_RE = re.compile(r"\bwarn(?:ing|ings)?\b|(?-i:\b\w+Warning\b)", re.I)
# "0 errors" and "no failures" report success.
_NEGATED_RE = re.compile(r"(?<![\w.])(?:0|no)\s+(?:errors?|failed|failures?|warnings?)\b", re.I)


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


def _regex(pattern: str) -> re.Pattern:
    """Compile a pattern from the model; an invalid one is searched for as plain text."""
    try:
        return re.compile(pattern, re.I | re.M)
    except re.error:
        return re.compile(re.escape(pattern), re.I)


def _cwd(cwd: str | None) -> str:
    p = Path(cwd).expanduser() if cwd else Path.home()
    if not p.is_dir():
        raise ValueError(f"working directory does not exist: {p}")
    return str(p.resolve())


def _kill_group(pgid: int, sig: int) -> None:
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def check_outputs(paths: list[str], since: float) -> list[str]:
    """Problems with the files a command was expected to create or update."""
    problems = []
    for raw in paths or []:
        p = Path(raw).expanduser()
        if not p.is_absolute():
            problems.append(f"{raw}: expected output must be an absolute path")
        elif not p.exists():
            problems.append(f"{p}: was not created")
        elif p.stat().st_mtime < since - 1:
            problems.append(f"{p}: exists but was not updated by this run")
        elif p.is_file() and p.stat().st_size == 0:
            problems.append(f"{p}: is empty")
    return problems


def _processes_named(name: str) -> int:
    count = 0
    for proc in psutil.process_iter(["name", "cmdline", "status"]):
        info = proc.info
        if info["status"] == psutil.STATUS_ZOMBIE or proc.pid == os.getpid():
            continue
        first = (info["cmdline"] or [""])[0]
        count += name in (info["name"], os.path.basename(first))
    return count


def launch(program: str, args: list[str], new_window: bool = False, settle: float = 2.0) -> dict:
    """Start a desktop application without waiting for it, and report what can be observed."""
    why = check_command(shlex.join([program, *args]))
    if why:
        raise ValueError(f"Refused: {why}.")
    path = shutil.which(program)
    if not path:
        raise ValueError(f"program not found: {program}")
    name = os.path.basename(program)
    before = _processes_named(name)
    if before and not args and not new_window:
        return {"launched": False, "already_running": before}
    argv = [path, *(["--new-window"] if new_window and "--new-window" not in args else []), *args]
    with tempfile.TemporaryFile() as out:
        p = subprocess.Popen(argv, cwd=str(Path.home()), stdout=out, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, env=clean_env(), start_new_session=True)
        try:
            p.wait(timeout=settle)
        except subprocess.TimeoutExpired:
            pass
        out.seek(0)
        text = out.read(4000).decode("utf-8", errors="replace")
    return {"launched": True, "already_running": before, "exit_code": p.poll(),
            "processes_now": _processes_named(name), "output": text}


def run_command(command: str, cwd: str | None = None, timeout: int = 60) -> dict:
    """Run a command to completion (or timeout) and return its exit code and output."""
    why = check_command(command)
    if why:
        raise ValueError(f"Refused: {why}.")
    timeout = max(1, min(int(timeout), 300))
    timed_out = False
    # A file, not a pipe: a launched application that keeps the output open must not
    # make us wait until the timeout and then kill it.
    with tempfile.TemporaryFile() as out:
        p = subprocess.Popen(["bash", "-c", command], cwd=_cwd(cwd), stdout=out,
                             stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             env=clean_env(), start_new_session=True)
        try:
            p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            if p.poll() is None:  # timed out or interrupted
                # Also kill descendants that moved to a process group of their own.
                try:
                    children = psutil.Process(p.pid).children(recursive=True)
                except psutil.Error:
                    children = []
                _kill_group(p.pid, signal.SIGKILL)
                for child in children:
                    try:
                        child.kill()
                    except psutil.Error:
                        pass
                p.wait()
        size = out.seek(0, os.SEEK_END)
        if size > MAX_READ_BYTES:
            out.seek(0)
            head = out.read(MAX_OUTPUT_CHARS)
            out.seek(size - MAX_OUTPUT_CHARS * 2)
            data = head + b"\n...[output omitted]...\n" + out.read()
        else:
            out.seek(0)
            data = out.read()
    return {"exit_code": None if timed_out else p.returncode, "timed_out": timed_out,
            "timeout": timeout, "output": truncate(data.decode("utf-8", errors="replace"))}


# ------------------------------------------------------------------ background jobs

_procs: dict[str, subprocess.Popen] = {}
_read_to: dict[str, int] = {}  # how far into each log wait() has reported


def _dir(job_id: str) -> Path:
    if not _ID_RE.match(job_id or ""):
        raise ValueError("invalid job id")
    d = JOBS_DIR / job_id
    if not (d / "meta.json").exists():
        raise KeyError(f"no job with id {job_id!r}")
    return d


def _write_meta(d: Path, meta: dict) -> None:
    tmp = d / "meta.json.tmp"
    tmp.write_text(json.dumps(meta))
    os.replace(tmp, d / "meta.json")  # never leaves a half-written file


def _read_meta(d: Path) -> dict:
    return json.loads((d / "meta.json").read_text())


def _all_metas() -> list[dict]:
    """Metadata of every readable job, newest first."""
    if not JOBS_DIR.exists():
        return []
    metas = []
    for p in JOBS_DIR.iterdir():
        try:
            meta = _read_meta(p)
            meta["started"], meta["id"]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        metas.append(meta)
    # By start time: ids carry no year, so their order breaks at New Year.
    return sorted(metas, key=lambda m: m["started"], reverse=True)


def start(command: str, cwd: str | None = None, name: str = "", expect_files: list[str] | None = None) -> dict:
    """Start a background job, or return the identical one that is already running."""
    why = check_command(command)
    if why:
        raise ValueError(f"Refused: {why}.")
    workdir = _cwd(cwd)
    for meta in _all_metas():
        if meta.get("command") == command and meta.get("cwd") == workdir and _alive(meta):
            st = status(meta["id"])
            if st["state"] == "running":
                return {**st, "already_running": True}
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    job_id = time.strftime("%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
    d = JOBS_DIR / job_id
    d.mkdir()
    p = None
    try:
        with open(d / "out.log", "wb") as out:
            p = subprocess.Popen(
                ["bash", "-c", 'bash -c "$1"; echo $? > "$2"', "praxis", command, str(d / "exit")],
                cwd=workdir, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                env=clean_env(), start_new_session=True)
        _procs[job_id] = p
        _write_meta(d, {"id": job_id, "name": name.strip() or command[:60], "command": command,
                        "cwd": workdir, "pid": p.pid, "started": time.time(), "stop_requested": False,
                        "create_time": psutil.Process(p.pid).create_time(),
                        "expect_files": expect_files or []})
    except BaseException:
        if p:
            _kill_group(p.pid, signal.SIGKILL)
        for f in d.iterdir():
            f.unlink()
        d.rmdir()
        raise
    return status(job_id)


def _alive(meta: dict) -> bool:
    try:
        proc = psutil.Process(meta["pid"])
        return (proc.status() != psutil.STATUS_ZOMBIE
                and abs(proc.create_time() - meta["create_time"]) < 1.5)  # guards against pid reuse
    except (psutil.NoSuchProcess, psutil.AccessDenied, KeyError):
        return False


def _group_alive(pgid: int) -> bool:
    for proc in psutil.process_iter():
        try:
            if os.getpgid(proc.pid) == pgid and proc.status() != psutil.STATUS_ZOMBIE:
                return True
        except (ProcessLookupError, PermissionError, psutil.Error):
            continue
    return False


def status(job_id: str) -> dict:
    d = _dir(job_id)
    meta = _read_meta(d)
    if job_id in _procs:
        _procs[job_id].poll()  # reap, so a finished job is not left as a zombie
    # Check the process first: reading the exit file first could report a job
    # that finished in between as "lost".
    alive = _alive(meta)
    exit_file = d / "exit"
    exit_code = None
    if exit_file.exists():
        try:
            exit_code = int(exit_file.read_text().strip())
        except ValueError:
            exit_code = None
    running = exit_code is None and alive
    if running:
        state = "running"
    elif meta.get("stop_requested") and exit_code != 0:
        state = "stopped"
    elif exit_code == 0:
        state = "finished"
    elif exit_code is not None:
        state = "failed"
    else:
        state = "lost"
    log = d / "out.log"
    log_stat = log.stat() if log.exists() else None
    if running:
        end = time.time()
    elif exit_file.exists():
        end = exit_file.stat().st_mtime
    else:
        end = log_stat.st_mtime if log_stat else meta["started"]
    missing = check_outputs(meta.get("expect_files"), meta["started"]) if state == "finished" else []
    return {"output_problems": missing, "expected": len(meta.get("expect_files") or []),
            "id": job_id, "name": meta["name"], "command": meta["command"], "cwd": meta["cwd"],
            "state": state, "exit_code": exit_code, "runtime_s": round(end - meta["started"], 1),
            "log_bytes": log_stat.st_size if log_stat else 0, "log": str(log)}


def list_jobs(limit: int = 15) -> list[dict]:
    jobs = []
    for meta in _all_metas()[:limit]:
        try:
            jobs.append(status(meta["id"]))
        except (OSError, ValueError, KeyError):
            continue
    return jobs


def _read_lines(path: Path, max_bytes: int = MAX_READ_BYTES) -> list[str]:
    size = path.stat().st_size
    with open(path, "rb") as f:
        if size > max_bytes:
            f.seek(size - max_bytes)
        data = f.read()
    return data.decode("utf-8", errors="replace").splitlines()


def output(job_id: str, tail: int = 50, grep: str = "", start_line: int = 0) -> dict:
    d = _dir(job_id)
    log = d / "out.log"
    lines = _read_lines(log) if log.exists() else []
    total = len(lines)
    if grep:
        rx = _regex(grep)
        lines = [f"{i}: {ln}" for i, ln in enumerate(lines, 1) if rx.search(ln)]
    count = max(1, min(int(tail), 400))
    first = max(0, int(start_line) - 1)
    chosen = lines[first:first + count] if start_line else lines[-count:]
    # Return whole lines only, so nothing disappears from the middle.
    kept, size = [], 0
    for ln in (chosen if start_line else reversed(chosen)):
        ln = ln[:MAX_LINE_CHARS]
        if size + len(ln) > 6500:
            break
        kept.append(ln)
        size += len(ln) + 1
    if not start_line:
        kept.reverse()
    result = {"total_lines": total, "shown": len(kept), "text": "\n".join(kept)}
    if start_line and not grep and first + len(kept) < total:
        result["next_line"] = first + len(kept) + 1
    if log.exists() and log.stat().st_size > MAX_READ_BYTES:
        result["note"] = "large log: only its end was read, so line numbers are relative to that part"
    return result


def wait(job_id: str, timeout: int = 60, until: str = "") -> dict:
    """Block until the job ends, unreported output matches `until`, or `timeout` seconds pass."""
    d = _dir(job_id)
    rx = _regex(until) if until else None
    timeout = max(1, min(int(timeout), 120))
    log = d / "out.log"
    # Start where the last wait stopped, so output printed between calls is not missed.
    offset = _read_to.get(job_id, 0)
    t0, matched_line, new, partial = time.time(), "", b"", b""
    while True:
        st = status(job_id)  # before reading, so a finished job's last output is included
        size = log.stat().st_size if log.exists() else 0
        if size > offset:
            with open(log, "rb") as f:
                offset = max(offset, size - MAX_READ_BYTES)
                f.seek(offset)
                chunk = f.read(size - offset)
            offset += len(chunk)
            new = (new + chunk)[-100_000:]
            if rx:
                text = partial + chunk
                partial = text[text.rfind(b"\n") + 1:][-10_000:]
                m = rx.search(text.decode("utf-8", errors="replace"))
                if m:
                    s = m.string
                    end = s.find("\n", m.end())
                    matched_line = s[s.rfind("\n", 0, m.start()) + 1:end if end >= 0 else None]
                    break
        if st["state"] != "running" or time.time() - t0 >= timeout:
            break
        time.sleep(0.5)
    _read_to[job_id] = offset
    st = status(job_id)
    lines = new.decode("utf-8", errors="replace").splitlines()[-40:]
    result = {"status": st, "matched": bool(matched_line), "waited_s": round(time.time() - t0, 1),
              "new_output": truncate("\n".join(ln[:MAX_LINE_CHARS] for ln in lines), 4000)}
    if matched_line:
        result["matched_line"] = matched_line[:MAX_LINE_CHARS]
    elif st["state"] != "running":
        result["note"] = "the job has ended; do not wait for it again"
    return result


def stop(job_id: str) -> dict:
    d = _dir(job_id)
    meta = _read_meta(d)
    if status(job_id)["state"] != "running":
        return status(job_id)
    meta["stop_requested"] = True
    _write_meta(d, meta)
    for sig, grace in ((signal.SIGTERM, 5.0), (signal.SIGKILL, 2.0)):
        _kill_group(meta["pid"], sig)
        end = time.time() + grace
        while time.time() < end:
            if job_id in _procs:
                _procs[job_id].poll()
            # Wait for the whole group: children can outlive the leading shell.
            if not _group_alive(meta["pid"]):
                return status(job_id)
            time.sleep(0.2)
    return status(job_id)


# ------------------------------------------------------------------ log scanning

def scan_lines(lines: list[str], pattern: str = "", max_matches: int = 20) -> dict:
    custom = _regex(pattern) if pattern else None
    max_matches = max(1, min(int(max_matches), 60))
    errors = warnings = custom_count = 0
    matches = []
    for i, ln in enumerate(lines, 1):
        cleaned = _NEGATED_RE.sub("", ln)
        is_err, is_warn = bool(ERROR_RE.search(cleaned)), bool(WARN_RE.search(cleaned))
        is_custom = bool(custom and custom.search(ln))
        errors += is_err
        warnings += is_warn and not is_err
        custom_count += is_custom
        if (is_custom or is_err or is_warn) and len(matches) < max_matches:
            kind = "match" if is_custom else "error" if is_err else "warning"
            matches.append(f"{i} [{kind}]: {ln[:MAX_LINE_CHARS]}")
    return {"lines": len(lines), "errors": errors, "warnings": warnings,
            "custom_matches": custom_count if custom else None,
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