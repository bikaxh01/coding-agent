"""Terminal UI built on rich.

All user-facing output goes through :class:`TUI` — no bare ``print``/``click.echo``
in the application code. Configure colors via :data:`THEME` or by passing a
custom ``theme`` to ``TUI(...)``.

Usage::

    tui = TUI()
    tui.banner()
    async for event in agent.run(prompt=prompt):
        ...
        tui.stream_text(chunk)
    tui.show_usages(usages)
"""

from __future__ import annotations

from typing import Any

from rich import box
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

# Central color palette — tweak here to re-skin the whole UI.
THEME = Theme(
    {
        "app.title": "bold magenta",
        "app.subtitle": "dim cyan",
        "assistant": "white",
        "assistant.label": "bold green",
        "user.label": "bold cyan",
        "ok": "bold green",
        "warn": "bold yellow",
        "error": "bold red",
        "muted": "dim white",
        "accent": "cyan",
    }
)

APP_NAME = "coding-agent"
APP_TAGLINE = "your terminal coding companion"


class TUI:
    def __init__(
        self,
        console: Console | None = None,
        *,
        theme: Theme | None = None,
    ) -> None:
        self.console = console or Console(
            theme=theme or THEME,
            highlight=False,
            soft_wrap=False,
        )
        self._buffer = ""
        self._live: Live | None = None

    # ------------------------------------------------------------------
    # Header
    # ------------------------------------------------------------------
    def banner(self) -> None:
        title = Text(APP_NAME, style="app.title")
        title.append(f"  |  {APP_TAGLINE}", style="app.subtitle")
        self.console.print(
            Panel(
                title,
                box=box.HEAVY_HEAD,
                border_style="accent",
                padding=(0, 2),
            )
        )

    # ------------------------------------------------------------------
    # Streaming assistant output
    # ------------------------------------------------------------------
    def stream_text(self, chunk: str) -> None:
        if not chunk:
            return
        self._buffer += chunk
        if self._live is None:
            self._live = Live(
                Markdown(self._buffer),
                console=self.console,
                refresh_per_second=12,
                vertical_overflow="visible",
            )
            self._live.start()
        else:
            self._live.update(Markdown(self._buffer))

    def end_stream(self) -> None:
        if self._live is not None:
            self._live.update(Markdown(self._buffer))
            self._live.stop()
            self._live = None
        self._buffer = ""

    # ------------------------------------------------------------------
    # Result summaries
    # ------------------------------------------------------------------
    def show_usages(self, usages: dict[str, Any] | None) -> None:
        if not usages:
            return
        table = Table(
            box=box.ROUNDED,
            border_style="accent",
            header_style="app.subtitle",
            show_header=False,
            padding=(0, 1),
        )
        table.add_column("metric", style="muted")
        table.add_column("value", style="accent", justify="right")
        for key in ("prompt_tokens", "completion_tokens", "cached_tokens", "total_tokens"):
            if key in usages:
                table.add_row(key.replace("_", " "), str(usages[key]))
        self.console.print(Panel(table, title="token usage", border_style="accent", box=box.ROUNDED))

    def show_finish_reason(self, reason: str | None) -> None:
        if not reason:
            return
        style = "ok" if reason == "stop" else "warn"
        self.console.print(Text(f"finish reason: {reason}", style=style))

    def show_error(self, message: str | None) -> None:
        self.console.print(
            Panel(
                Text(message or "unknown error", style="error"),
                title="error",
                border_style="error",
                box=box.ROUNDED,
            )
        )

    def show_info(self, message: str) -> None:
        self.console.print(Text(message, style="muted"))
