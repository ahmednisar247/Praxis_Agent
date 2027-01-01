import asyncio
import json
import sys

from prompt_toolkit import PromptSession
from prompt_toolkit.input.typeahead import clear_typeahead
from prompt_toolkit.key_binding import KeyBindings
from rich.console import Console

console = Console()

_keys = KeyBindings()


@_keys.add("escape", "enter")  # Alt+Enter adds a line; Enter submits
def _newline(event):
    event.current_buffer.insert_text("\n")


_session: PromptSession | None = None


async def ask(prompt: str) -> str:
    """read_input for use inside a running task: Ctrl+C or Ctrl+D cancels the task."""
    try:
        return await read_input(prompt)
    except (KeyboardInterrupt, EOFError):
        raise asyncio.CancelledError from None


async def read_input(prompt: str, flush: bool = True) -> str:
    """Read one answer. A pasted multiline block arrives as a single string.

    Anything typed or pasted before the prompt appeared is thrown away, so that
    leftover text can never answer a question."""
    global _session
    if _session is None:
        _session = PromptSession(key_bindings=_keys)
    try:
        import termios
        if flush:
            clear_typeahead(_session.app.input)
            termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except (ImportError, OSError, ValueError):
        pass  # not a terminal
    except Exception as exc:  # termios.error
        console.print(f"[dim]could not clear pending input: {type(exc).__name__}[/dim]")
    return (await _session.prompt_async(prompt)).replace("\r\n", "\n").replace("\r", "\n")


def _visible(text: str) -> str:
    """Show control characters, which could otherwise hide part of a command."""
    return "".join(c if c.isprintable() or c in "\n\t" else repr(c)[1:-1] for c in text)


def show_args(args: dict) -> None:
    """Print exactly what will run: no markup, and multiline text line by line."""
    for key, value in args.items():
        if isinstance(value, str) and "\n" in value:
            lines = value.split("\n")
            console.out(f"  {key}: ({len(lines)} lines)", highlight=False)
            for line in lines:
                console.out(f"    | {_visible(line)}", highlight=False)
        else:
            shown = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            console.out(f"  {key}: {_visible(shown)}", highlight=False)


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
        one_only = name in policy["one_at_a_time"]
        if name in policy["read_only"] or (name in self.always and not one_only):
            console.print(f"[dim]auto-approved: {name}[/dim]")
            return True, ""

        console.print(f"\n[bold yellow]Agent wants to run:[/bold yellow] {name}")
        show_args(args)

        choices = ["y", "n"] if one_only else ["y", "a", "n"]
        console.print("y = yes, n = no" if one_only else
                      "y = yes, a = yes for this tool for the rest of this task, n = no",
                      style="dim")
        while True:
            answer = (await ask(f"Approve? [{'/'.join(choices)}] (n): ")).strip().lower() or "n"
            if answer in choices:
                break
            console.print("[red]Please type one of the listed letters.[/red]")

        if answer == "a":
            self.always.add(name)
        if answer in ("a", "y"):
            return True, ""
        reason = (await ask("Reason for the agent (optional): ")).strip()
        return False, reason or "The user denied this action."