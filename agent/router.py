import json
import re

from langchain_openai import ChatOpenAI

from agent.approval import console
from config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL

ROUTER_PROMPT = """You decide which toolkits a task needs.
Reply with ONLY a JSON array of toolkit names, for example ["browser"].
A task may need several toolkits; include every one it needs.
Use [] if the task can be answered without any toolkit.

Toolkits:
{catalog}"""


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
