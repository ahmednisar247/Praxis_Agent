import asyncio
import importlib
import json
from dataclasses import dataclass
from pathlib import Path

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

from agent.approval import console
from agent.mcp_client import load_server_config

TOOLKITS_PATH = Path(__file__).resolve().parents[2] / "toolkits.json"


@dataclass
class Toolkit:
    name: str
    description: str
    enabled: bool
    source: dict
    read_only: set
    blocked: set
    one_at_a_time: set
    tools: list | None = None  # filled in when the toolkit is first activated

    @property
    def policy(self) -> dict:
        return {
            "read_only": self.read_only,
            "blocked": self.blocked,
            "one_at_a_time": self.one_at_a_time,
        }


class ToolkitRegistry:
    def __init__(self) -> None:
        raw = json.loads(TOOLKITS_PATH.read_text())
        self.toolkits: dict[str, Toolkit] = {
            name: Toolkit(
                name=name,
                description=cfg["description"],
                enabled=cfg.get("enabled", True),
                source=cfg["source"],
                read_only=set(cfg.get("read_only", [])),
                blocked=set(cfg.get("blocked", [])),
                one_at_a_time=set(cfg.get("one_at_a_time", [])),
            )
            for name, cfg in raw.items()
        }
        self._mcp = MultiServerMCPClient(load_server_config())
        self._sessions: list[tuple[asyncio.Task, asyncio.Event]] = []
        self._lock = asyncio.Lock()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        for task, stop in reversed(self._sessions):
            stop.set()
            try:
                await task
            except Exception as e:
                console.print(f"A toolkit did not shut down cleanly: {type(e).__name__}", style="yellow")

    def enabled(self) -> list[str]:
        return [n for n, t in self.toolkits.items() if t.enabled]

    def catalog(self) -> str:
        """One line per enabled toolkit; this is all the router sees."""
        return "\n".join(f"- {n}: {self.toolkits[n].description}" for n in self.enabled())

    async def activate(self, name: str) -> None:
        """Start the toolkit's backend (once) and load its tools."""
        tk = self.toolkits[name]
        if not tk.enabled:
            raise ValueError(f"Toolkit '{name}' is disabled")
        async with self._lock:
            if tk.tools is not None:
                return
            if tk.source["type"] == "mcp":
                tk.tools = await self._open_session(tk)
            elif tk.source["type"] == "python":
                tk.tools = importlib.import_module(tk.source["module"]).get_tools()
            else:
                raise ValueError(f"Unknown toolkit source: {tk.source}")
        unknown = (tk.read_only | tk.blocked | tk.one_at_a_time) - {t.name for t in tk.tools}
        if unknown:
            console.print(f"toolkits.json ({name}) names tools that do not exist: {', '.join(sorted(unknown))}",
                          style="yellow", markup=False)

    async def _open_session(self, tk: Toolkit) -> list:
        """Run each MCP session in its own task, so it is opened and closed by the same
        task no matter who asked for the toolkit."""
        ready = asyncio.get_running_loop().create_future()
        stop = asyncio.Event()

        async def own():
            try:
                async with self._mcp.session(tk.source["server"]) as session:
                    ready.set_result(await load_mcp_tools(session))
                    await stop.wait()
            except BaseException as e:
                if not ready.done():
                    ready.set_exception(e if isinstance(e, Exception) else RuntimeError("startup cancelled"))
                else:
                    raise
            finally:
                if not stop.is_set():
                    tk.tools = None  # the server went away; start it again next time

        task = asyncio.create_task(own())
        try:
            tools = await asyncio.shield(ready)
        except asyncio.CancelledError:
            task.cancel()
            raise
        self._sessions.append((task, stop))
        return tools

    def tools_of(self, name: str) -> list:
        tk = self.toolkits.get(name)
        if not tk or not tk.enabled:
            return []
        return [t for t in tk.tools or [] if t.name not in tk.blocked]
