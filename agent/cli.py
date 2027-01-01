import asyncio
import signal

from rich.console import Console
from rich.markup import escape

from agent import jobs, memory
from agent.approval import ApprovalGate, read_input
from agent.graph import build_graph, extract_blocks
from agent.router import route_toolkits
from agent.toolkits.registry import ToolkitRegistry

console = Console()


async def read_block() -> str:
    """Line-by-line entry that works even in terminals without bracketed paste."""
    console.print("Paste or type your text, then a line containing only /end", style="dim")
    lines = []
    while True:
        try:
            # flush=False keeps the rest of a paste that arrives line by line
            line = await read_input("", flush=False)
        except (EOFError, KeyboardInterrupt):
            return ""
        if line.strip() == "/end":
            return "\n".join(lines)
        lines.append(line)


async def run_task(task: str, registry, graph, config, previous: list) -> None:
    for i, block in enumerate(extract_blocks([task]), 1):
        console.print(f"captured code block {i} of this message: {len(block.splitlines())} lines, "
                      f"{len(block)} characters", style="dim")
    names = await route_toolkits(task, registry, previous)
    previous[:] = names
    console.print(f"[dim]router chose: {names or 'no toolkit'}[/dim]")
    active = []
    for name in names:
        try:
            await registry.activate(name)
            active.append(name)
        except Exception as e:  # one broken toolkit must not cancel the task
            console.print(f"[red]Could not start {name}:[/red] {escape(f'{type(e).__name__}: {e}')}")
    await graph.ainvoke({"messages": [("user", task)], "active_toolkits": active}, config)


async def main() -> None:
    gate = ApprovalGate()
    loop = asyncio.get_running_loop()

    # The registry opens each toolkit's backend only when a task needs it,
    # and keeps it open (so the browser keeps its page) until we exit.
    async with ToolkitRegistry() as registry:
        graph = build_graph(registry, gate)
        # No recursion_limit here: build_graph sets one that matches its own limits.
        config = {"configurable": {"thread_id": "cli"}}

        console.print(f"[green]Ready.[/green] Toolkits available: {', '.join(registry.enabled())}. "
                      "Type 'exit' to quit. Paste multiline text freely; Alt+Enter adds a line; /paste for block entry; /memory and /resume for projects.\n"
                      "Put code that must be saved exactly between ``` lines.")
        for job in jobs.list_jobs():
            if job["state"] == "running":
                console.print(f"Still running from earlier: {job['id']} {job['name']}", style="yellow",
                              markup=False)
        previous: list[str] = []
        for i, project in enumerate(memory.unfinished()[:5], 1):
            console.print(f"Unfinished project {i}: {project['root']}  (/resume {i})", style="yellow",
                          markup=False)
        while True:
            console.print()
            try:
                task = await read_input("You: ")
            except EOFError:  # Ctrl+D
                break
            except KeyboardInterrupt:  # Ctrl+C at the prompt clears the line
                continue
            if task.strip().lower() in {"exit", "quit"}:
                break
            if task.strip() == "/paste":
                task = await read_block()
            if task.startswith("/resume"):
                items = memory.unfinished()
                number = task[7:].strip() or "1"
                if not number.isdigit() or not 0 < int(number) <= len(items):
                    console.print("No such unfinished project.", style="yellow")
                    continue
                previous[:] = ["files", "shell"]
                task = (f"Resume the project at {items[int(number) - 1]['root']} and continue the unfinished "
                        "tasks in the project memory, using files and shell.")
            if task.strip() == "/memory":
                for project in memory.unfinished()[:3]:
                    console.print(memory.brief(project["root"]), markup=False)
                continue
            if not task.strip():
                continue
            gate.reset_task()
            running = asyncio.create_task(run_task(task, registry, graph, config, previous))
            loop.add_signal_handler(signal.SIGINT, running.cancel)  # Ctrl+C stops the task only
            try:
                await running
            except (asyncio.CancelledError, KeyboardInterrupt, EOFError):
                console.print("[red]Task interrupted.[/red]")
            except Exception as e:
                console.print(f"[red]Error:[/red] {escape(f'{type(e).__name__}: {e}')}")
            finally:
                loop.remove_signal_handler(signal.SIGINT)


if __name__ == "__main__":
    asyncio.run(main())