import asyncio
import json
import sys
import termios

from rich.console import Console
from rich.prompt import Prompt

console = Console()


def _flush_stdin() -> None:
    """Discard keystrokes typed ahead of the prompt, so nothing can answer it in advance."""
    try:
        termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
    except Exception:
        pass


def _ask(*args, **kwargs):
    _flush_stdin()
    return Prompt.ask(*args, **kwargs)


class ApprovalGate:
    def __init__(self) -> None:
        self.always: set[str] = set()

    def reset_task(self) -> None:
        """Forget 'always' approvals when a new task starts."""
        self.always.clear()

    async def check(self, name: str, args: dict, policy: dict) -> tuple[bool, str]:
        """Return (allowed, reason_if_denied). The policy comes from the tool's toolkit."""
        if name in policy["blocked"]:
            console.print(f"[red]Blocked by policy:[/red] {name}")
            return False, "This tool is blocked by policy."
        if name in policy["read_only"] or name in self.always:
            console.print(f"[dim]auto-approved: {name}[/dim]")
            return True, ""

        console.print(f"\n[bold yellow]Agent wants to run:[/bold yellow] {name}")
        console.print(json.dumps(args, indent=2, ensure_ascii=False))

        one_only = name in policy["one_at_a_time"]
        choices = ["y", "n"] if one_only else ["y", "a", "n"]
        hint = ("y = yes, n = no" if one_only else
                "y = yes, a = yes for this tool for the rest of this task, n = no")
        console.print(f"[dim]{hint}[/dim]")

        answer = await asyncio.to_thread(
            _ask, "Approve?", choices=choices, default="n"
        )
        if answer == "a":
            self.always.add(name)
            return True, ""
        if answer == "y":
            return True, ""

        reason = await asyncio.to_thread(
            _ask, "Reason for the agent (optional)", default=""
        )
        return False, reason or "The user denied this action."
