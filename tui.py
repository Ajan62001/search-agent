"""Interactive chat window for the search agent (Textual TUI).

A scrolling transcript on top, an input box at the bottom. The agent runs in a
background thread so the UI stays responsive, and streams its tool calls and
results into the transcript as they happen. Conversation is multi-turn: the agent
remembers earlier results within the session.

    python agent.py        # launches this
"""
from __future__ import annotations

import os

from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.widgets import Footer, Header, Input, RichLog

import agent as agent_mod
import config
import indexer
import profile

HELP_TEXT = """Commands:
  /init [DIR]   rebuild the workspace map (default: the main focus dir)
  /help         show this help
  /quit         exit
Anything else is sent to the agent as a search request."""


class SearchChat(App):
    TITLE = "search agent"
    SUB_TITLE = "find files, content & text in images/PDFs"

    CSS = """
    Screen { layers: base; }
    #transcript {
        padding: 0 1;
        background: $surface;
        border: round $primary 30%;
        margin: 0 0 0 0;
    }
    #prompt {
        dock: bottom;
        border: round $accent;
        margin: 0;
    }
    """

    BINDINGS = [
        ("ctrl+c", "quit", "Quit"),
        ("ctrl+q", "quit", "Quit"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.agent = agent_mod.ChatAgent()

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield RichLog(id="transcript", wrap=True, markup=False, highlight=False)
        yield Input(id="prompt", placeholder="Ask me to find something… (Enter to send)")
        yield Footer()

    def on_mount(self) -> None:
        log = self.query_one("#transcript", RichLog)
        log.write(Text("Ask me to find files, file contents, or text inside "
                       "images/PDFs.", style="bold"))
        log.write(Text("Type /init to map your files, or /help for commands.",
                       style="dim"))
        self.query_one("#prompt", Input).focus()

    # --- user input ---
    def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        if not text:
            return
        inp = self.query_one("#prompt", Input)
        inp.value = ""
        log = self.query_one("#transcript", RichLog)

        if text.startswith("/"):
            self._handle_command(text, log, inp)
            return

        inp.disabled = True
        self.sub_title = "thinking…"
        log.write(Text.assemble(("\nyou  ", "bold cyan"), (text, "white")))
        self._run_agent(text)

    # --- slash commands ---
    def _handle_command(self, text: str, log: RichLog, inp: Input) -> None:
        parts = text.split()
        cmd, args = parts[0].lower(), parts[1:]
        if cmd == "/init":
            root = os.path.abspath(os.path.expanduser(args[0])) if args else config.MAIN_DIR
            log.write(Text(f"\n⚙ /init {root}", style="bold yellow"))
            log.write(Text("Scanning… this can take a moment.", style="dim"))
            inp.disabled = True
            self.sub_title = "indexing…"
            self._run_init(root)
        elif cmd in ("/help", "/?"):
            log.write(Text(HELP_TEXT, style="cyan"))
        elif cmd in ("/quit", "/exit"):
            self.exit()
        else:
            log.write(Text(f"Unknown command: {cmd} — try /help", style="red"))

    @work(thread=True)
    def _run_init(self, root: str) -> None:
        try:
            text = profile.write_profile(root)
            self.call_from_thread(self._status,
                                  "Map built. Indexing document contents (OCR)…")
            stats = indexer.build_index()
            self.agent.refresh_system_prompt()  # ongoing chat picks up map + index
            self.call_from_thread(self._after_init, root, text, stats)
        except Exception as exc:
            self.call_from_thread(self._render_event, ("result", f"ERROR: {exc}", False))
            self.call_from_thread(self._finish_turn)

    def _status(self, msg: str) -> None:
        self.query_one("#transcript", RichLog).write(Text(msg, style="dim"))

    def _after_init(self, root: str, text: str, stats: dict) -> None:
        log = self.query_one("#transcript", RichLog)
        log.write(Text(text, style="dim"))
        breakdown = ", ".join(f"{k}: {v}" for k, v in stats.get("by_indexer", {}).items())
        summary = (f"Map updated for {root}; indexed {stats['indexed']} documents"
                   + (f" ({breakdown})" if breakdown else "")
                   + f", {stats['skipped']} skipped. I'll use it from now on.")
        log.write(Text(summary, style="bold green"))
        self._finish_turn()

    # --- background agent run ---
    @work(thread=True)
    def _run_agent(self, query: str) -> None:
        def emit(event: tuple) -> None:
            self.call_from_thread(self._render_event, event)

        try:
            self.agent.ask(query, emit)
        except Exception as exc:  # surface ollama/network/etc. errors in the chat
            self.call_from_thread(self._render_event, ("result", f"ERROR: {exc}", False))
        finally:
            self.call_from_thread(self._finish_turn)

    def _render_event(self, event: tuple) -> None:
        log = self.query_one("#transcript", RichLog)
        kind = event[0]
        if kind == "tool":
            label = agent_mod.tool_label(event[1], event[2])
            log.write(Text("⚙ " + label, style="yellow"))
        elif kind == "result":
            text, ok = event[1], event[2]
            preview = text if len(text) < 700 else text[:700] + " …"
            log.write(Text(preview, style="green" if ok else "red"))
        elif kind == "answer":
            log.write(Text.assemble(("agent  ", "bold green"), (event[1], "white")))

    def _finish_turn(self) -> None:
        self.sub_title = self.SUB_TITLE
        inp = self.query_one("#prompt", Input)
        inp.disabled = False
        inp.focus()


def run_tui() -> None:
    SearchChat().run()


if __name__ == "__main__":
    run_tui()
