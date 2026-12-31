import asyncio
import signal

from rich.console import Console
from rich.markup import escape

from agent.approval import ApprovalGate, read_input
from agent.graph import build_graph
from agent.router import route_toolkits
from agent.toolkits.registry import ToolkitRegistry

console = Console()


async def run_task(task: str, registry, graph, config) -> None:
    names = await route_toolkits(task, registry)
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
                      "Type 'exit' to quit. Paste multiline text freely; Alt+Enter adds a line.")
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
            if not task.strip():
                continue
            gate.reset_task()
            running = asyncio.create_task(run_task(task, registry, graph, config))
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
