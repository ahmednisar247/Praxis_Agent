"""Project memory: requirements, task graph, decisions and verification state, kept on disk.

It survives context trimming and restarts, and it is the program (not the model) that decides
whether a task may be marked done.
"""
import hashlib
import json
import os
import re
import time
from pathlib import Path

HOME = Path(os.getenv("PRAXIS_HOME", str(Path.home() / ".praxis"))) / "projects"
CHANGERS = {"file_write", "file_append", "file_edit"}
_TRIVIAL = re.compile(r"^\s*(?:cd\s+\S+\s*(?:&&|;)\s*)?(?:ls|cat|echo|true|pwd|cd|which|head|tail|mkdir|touch)\b[^&;|]*$")
_PATH = re.compile(r"(?:~|(?<![\w.]))/[\w.\-/]+")
STATUSES = ("pending", "in_progress", "done", "blocked")


def root_of(path: str) -> str:
    p = Path(path).expanduser()
    if not p.is_absolute():
        raise ValueError("project_path must be absolute")
    return str(p.resolve())


def _file(root: str) -> Path:
    return HOME / f"{Path(root).name}-{hashlib.sha1(root.encode()).hexdigest()[:8]}.json"


def load(root: str) -> dict | None:
    try:
        return json.loads(_file(root).read_text())
    except (OSError, ValueError):
        return None


def save(data: dict) -> None:
    HOME.mkdir(parents=True, exist_ok=True)
    data["updated"] = time.time()
    target = _file(data["root"])
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, target)


def mentioned(text: str) -> str | None:
    """A directory named in the text that already has project memory."""
    for raw in _PATH.findall(text):
        try:
            root = root_of(raw.rstrip("./"))
        except (ValueError, OSError):
            continue
        if _file(root).exists():
            return root
    return None


def unfinished() -> list[dict]:
    items = []
    for f in HOME.glob("*.json") if HOME.exists() else []:
        try:
            data = json.loads(f.read_text())
            if any(t["status"] != "done" for t in data["tasks"]):
                items.append(data)
        except (OSError, ValueError, KeyError):
            continue
    return sorted(items, key=lambda d: d["updated"], reverse=True)


def _cycle(tasks: dict) -> bool:
    done, path = set(), set()

    def visit(i):
        if i in path:
            return True
        if i in done:
            return False
        path.add(i)
        bad = any(visit(d) for d in tasks[i]["depends_on"])
        path.discard(i)
        done.add(i)
        return bad

    return any(visit(i) for i in tasks)


def set_plan(root: str, request: str, requirements: list[str], tasks: list[dict]) -> str:
    data = load(root)
    if not data or (data["tasks"] and all(t["status"] == "done" for t in data["tasks"])):
        # A new goal. Keep what is still unverified and what was decided.
        data = {"root": root, "goal": request[:6000], "requirements": [], "tasks": [],
                "notes": (data or {}).get("notes", []), "unverified": (data or {}).get("unverified", []),
                "passed": []}
    old = {t["id"]: t for t in data["tasks"]}
    new = {}
    for t in tasks:
        kept = old.get(t["id"], {})
        same = kept.get("title") == t["title"] and kept.get("check_command", "") == t.get("check_command", "")
        new[t["id"]] = {**t, "depends_on": t.get("depends_on") or [],
                        "status": kept["status"] if same else "pending",
                        "evidence": kept.get("evidence", "") if same else ""}
    if not new:
        return "ERROR: the plan has no tasks."
    unknown = {d for t in new.values() for d in t["depends_on"]} - set(new)
    if unknown:
        return f"ERROR: unknown task ids in depends_on: {', '.join(sorted(unknown))}."
    if _cycle(new):
        return "ERROR: the task dependencies form a cycle."
    # Requirements can be added but not dropped, so they cannot be silently weakened.
    data["requirements"] = list(dict.fromkeys(data["requirements"] + requirements))
    data["tasks"] = list(new.values())
    save(data)
    return f"Plan saved for {root}: {len(new)} tasks, {len(data['requirements'])} requirements."


def update_task(root: str, task_id: str, status: str, evidence: str = "") -> str:
    data = load(root)
    tasks = {t["id"]: t for t in (data or {}).get("tasks", [])}
    if task_id not in tasks or status not in STATUSES:
        return f"ERROR: unknown task or status. Tasks: {', '.join(tasks) or 'none; call plan_set first'}."
    task = tasks[task_id]
    if status == "done":
        waiting = [d for d in task["depends_on"] if tasks[d]["status"] != "done"]
        if waiting:
            return f"ERROR: {task_id} depends on unfinished tasks: {', '.join(waiting)}."
        command = task.get("check_command", "").strip()
        if command and command not in data["passed"]:
            return f"ERROR: not done. Run its check first, and it must succeed after your last change: {command}"
        if data["unverified"]:
            return ("ERROR: not done. Changed but not verified since: " + ", ".join(data["unverified"][:8])
                    + ". Run tests or a real check (or file_verify for documents).")
        if not evidence.strip():
            return "ERROR: give the evidence: which check ran and what it showed."
    task["status"], task["evidence"] = status, evidence[:300]
    save(data)
    return f"{task_id} is now {status}."


def add_note(root: str, kind: str, text: str) -> str:
    data = load(root)
    if not data:
        return "ERROR: call plan_set first."
    note = f"{kind}: {text.strip()[:400]}"
    if note not in data["notes"]:
        data["notes"] = (data["notes"] + [note])[-30:]
        save(data)
    return "Noted."


def observe(root: str, name: str, args: dict, ok: bool) -> None:
    """Track what is still unverified, from what the tools actually did."""
    data = load(root)
    if not data:
        return
    path = os.path.realpath(os.path.expanduser(str(args.get("path", "")))) if args.get("path") else ""
    unverified = data["unverified"]
    if name in CHANGERS and path.startswith(root + os.sep):
        if path not in unverified:
            unverified.append(path)
        data["passed"] = []  # earlier results no longer describe the code
    elif name == "file_verify" and ok and path in unverified:
        unverified.remove(path)
    elif name == "run_command" and ok and not _TRIVIAL.match(str(args.get("command", ""))):
        command = str(args.get("command", "")).strip()
        data["passed"] = list(dict.fromkeys(data["passed"] + [command]))
        unverified.clear()
    else:
        return
    save(data)


def open_tasks(root: str) -> list[str]:
    """Tasks that could be worked on now."""
    data = load(root) or {}
    tasks = {t["id"]: t for t in data.get("tasks", [])}
    return [i for i, t in tasks.items() if t["status"] in ("pending", "in_progress")
            and all(tasks[d]["status"] == "done" for d in t["depends_on"])]


def brief(root: str) -> str:
    """A compact summary that is shown to the model on every turn."""
    data = load(root)
    if not data:
        return ""
    lines = [f"PROJECT MEMORY for {root}", f"Goal (user's words): {data['goal'][:1200]}"]
    if data["requirements"]:
        lines.append("Requirements: " + " | ".join(data["requirements"])[:2500])
    done = [t["id"] for t in data["tasks"] if t["status"] == "done"]
    if done:
        lines.append(f"Done: {', '.join(done)}")
    ready = set(open_tasks(root))
    for t in data["tasks"]:
        if t["status"] != "done":
            mark = "ready" if t["id"] in ready and t["status"] == "pending" else t["status"]
            check = f" check: `{t['check_command']}`" if t.get("check_command") else ""
            lines.append(f"- {t['id']} [{mark}] {t['title']}; done when: {t.get('done_when', '')}{check}")
    lines += [f"- {n}" for n in data["notes"][-8:]]
    if data["unverified"]:
        lines.append("Changed, not yet verified: " + ", ".join(data["unverified"][:8]))
    return "\n".join(lines)