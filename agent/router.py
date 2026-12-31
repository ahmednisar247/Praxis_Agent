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
    if None in names:
        return None
    return list(dict.fromkeys(names))


async def route_toolkits(task: str, registry) -> list[str]:
    valid = set(registry.enabled())
    # If routing fails, leave desktop out: the agent can still request it.
    fallback = sorted(valid - {"desktop"})
    messages = [
        ("system", ROUTER_PROMPT.format(catalog=registry.catalog())),
        ("user", task),
    ]
    try:
        llm = ChatOpenAI(
            base_url=LLM_BASE_URL, api_key=LLM_API_KEY, model=LLM_MODEL,
            temperature=0,
            max_tokens=2000,  # the model "thinks" first, and that counts toward the limit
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
    console.print("[yellow]Router gave no usable answer; enabling the default toolkits.[/yellow]")
    return fallback
