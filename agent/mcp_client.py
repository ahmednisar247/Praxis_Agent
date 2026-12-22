import asyncio
import json
import os
from pathlib import Path

from langchain_mcp_adapters.client import MultiServerMCPClient

CONFIG_PATH = Path(__file__).resolve().parent.parent / "mcp_servers.json"


DISPLAY_VARS = ("DISPLAY", "WAYLAND_DISPLAY", "XDG_RUNTIME_DIR", "XAUTHORITY", "HOME", "PATH")


def load_server_config() -> dict:
    """Read mcp_servers.json and overlay the live desktop-session variables.

    The session's XAUTHORITY path changes at every login, so it is never stored."""
    cfg = json.loads(CONFIG_PATH.read_text())
    live = {k: os.environ[k] for k in DISPLAY_VARS if k in os.environ}
    if "DISPLAY" not in live and "WAYLAND_DISPLAY" not in live:
        print("WARNING: no desktop display found in this terminal; the browser will run "
              "headless. Start the agent from a terminal inside the desktop session.")
    for server in cfg.values():
        server.setdefault("env", {}).update(live)
    return cfg


async def load_tools():
    """Start the MCP servers listed in mcp_servers.json and return their tools."""
    client = MultiServerMCPClient(load_server_config())
    return await client.get_tools()


if __name__ == "__main__":
    tools = asyncio.run(load_tools())
    print(f"{len(tools)} tools loaded:")
    for t in tools:
        print(f"- {t.name}")
