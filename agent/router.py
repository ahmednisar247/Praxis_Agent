import json
import re

from langchain_openai import ChatOpenAI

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


async def route_toolkits(task: str, registry) -> list[str]:
    valid = set(registry.enabled())
    llm = ChatOpenAI(
        base_url=LLM_BASE_URL, api_key=LLM_API_KEY, model=LLM_MODEL,
        temperature=0,
        max_tokens=1000,  # the model "thinks" first, and that counts toward the limit
    )
    reply = await llm.ainvoke([
        ("system", ROUTER_PROMPT.format(catalog=registry.catalog())),
        ("user", task),
    ])
    text = reply.content if isinstance(reply.content, str) else str(reply.content)
    match = re.search(r"\[.*?\]", text, re.DOTALL)
    try:
        names = json.loads(match.group(0)) if match else None
        if not isinstance(names, list):
            raise ValueError("not a list")
        return [n for n in names if n in valid]
    except Exception:
        console.print("[yellow]Router gave an unreadable answer; enabling all toolkits.[/yellow]")
        return sorted(valid)
