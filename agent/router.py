import json
import re

from langchain_openai import ChatOpenAI
from rich.markup import escape

from agent.approval import console
from config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL

ROUTER_PROMPT = """You are a toolkit router for a computer-use agent.

Select ALL toolkits needed to complete the user's entire task, including
file discovery, execution, displaying results and verification.

Available toolkits and their capabilities:
{catalog}

Routing principles:
- Select toolkits according to the operations required.
- Consider the complete task, including locating existing resources.
- ALWAYS use shell to launch applications and open files or folders.
- NEVER select desktop for application launching or file/path opening.
- Use application CLI commands and flags, such as `code <path>`,
  `code --new-window <path>`, `xdg-open <path>` and `gtk-launch <app>`.
- If no suitable CLI method exists, explain the limitation. Do not fall
  back to desktop for application launching or file opening.
- When the user supplies an exact path and wants it opened, select shell.
- When locating a file and then opening it, select files and shell.
- When locating an existing file and changing it, select files and shell.
- When locating, changing and displaying a file, select files and shell.
- When writing code and testing or verifying it, select files and shell.
- Use files to find, locate, list and search files or folders.
- Use files for read-only file inspection, reading contents and searching
  file contents.
- Keep files responsible for protected read-only file inspection.
- Use shell for creating, editing, renaming, moving, copying and deleting
  files, running commands and verifying command results.
- Use desktop only for other desktop-specific operations that genuinely
  require desktop integration.
- Use browser for browser-based tasks and combine toolkits when necessary.
- Select only the toolkits required.

Return ONLY a valid JSON array containing toolkit names from the available list.
Do not include explanations, markdown or additional text.
Use [] only when no toolkit is required."""


def _arrays(text: str) -> list[list]:
    """Every JSON array of strings in the text, in order."""
    decoder, found, pos = json.JSONDecoder(), [], 0
    while (start := text.find("[", pos)) != -1:
        try:
            value, pos = decoder.raw_decode(text, start)
        except ValueError:
            pos = start + 1
            continue
        if isinstance(value, list) and all(isinstance(v, str) for v in value):
            found.append(value)
    return found


def _parse(text: str, valid: set[str]) -> list[str] | None:
    """The chosen toolkits, or None if the answer is unusable."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.I)
    arrays = _arrays(text)
    if not arrays:
        return None
    answer = arrays[-1]  # the final answer comes after any reasoning
    lookup = {v.lower().rstrip("s"): v for v in valid}  # accepts "Files" or "file"
    names = [lookup.get(n.strip().lower().rstrip("s")) for n in answer]
    known = [n for n in names if n]
    if answer and not known:
        return None  # only unknown names: ask again
    return list(dict.fromkeys(known))


_HINTS = {
    "browser": r"\b(website|web page|browser|browse|youtube|google|url|https?://|online)\b",
    "gmail": r"\b(e-?mails?|gmail|inbox)\b",
    "desktop": r"\b(volume|clipboard|notification|pause|music|media|battery|cpu|memory usage)\b",
    "files": r"\b(files?|folders?|director(?:y|ies)|read|find|search|logs?)\b",
    "shell": r"\b(run|execute|create|write|edit|test|build|install|open|launch|script|delete|move|copy)\b",
}


def _guess(task: str, valid: set[str]) -> list[str]:
    """Used only when the model's answer is unusable. Anything missed can be requested later."""
    return sorted(n for n, rx in _HINTS.items() if n in valid and re.search(rx, task, re.I))


def _shorten(task: str) -> str:
    """The router needs the intent, not pasted code. A shorter prompt is answered sooner."""
    task = re.sub(r"^(`{3,}|~{3,}).*?^\1[ \t]*$", "[code block]", task, flags=re.M | re.S)
    return task if len(task) <= 3000 else f"{task[:2000]}\n[...]\n{task[-800:]}"


async def route_toolkits(task: str, registry, previous: list[str] | None = None) -> list[str]:
    valid = set(registry.enabled())
    messages = [
        ("system", ROUTER_PROMPT.format(catalog=registry.catalog())),
        ("user", _shorten(task) + (f"\n\n(Toolkits used for the previous request, relevant only "
                                   f"if this one continues it: {', '.join(previous)})" if previous else "")),
    ]
    try:
        llm = ChatOpenAI(
            base_url=LLM_BASE_URL, api_key=LLM_API_KEY, model=LLM_MODEL,
            temperature=0,
            max_tokens=2000,  # the model "thinks" first, and that counts toward the limit
            timeout=90, max_retries=1,
        )
        for _ in range(2):
            reply = await llm.ainvoke(messages)
            text = reply.content if isinstance(reply.content, str) else "\n".join(
                p.get("text", "") for p in reply.content if isinstance(p, dict))
            names = _parse(text, valid)
            if names is not None:
                return names
            messages += [("assistant", text or "(empty)"),
                         ("user", "Reply with only a JSON array using these names: "
                                  + json.dumps(sorted(valid)))]
    except Exception as e:
        console.print(f"[yellow]Router request failed: {escape(f'{type(e).__name__}: {e}')}[/yellow]")
    guess = _guess(task, valid)
    console.print(f"Router gave no usable answer; guessed from the wording: {guess or 'none'}",
                  style="yellow", markup=False)
    return guess