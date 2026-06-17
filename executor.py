"""Safe execution of read-only shell search commands.

The agent is only allowed to *read* the filesystem. We enforce that by:
  1. Forbidding redirection / chaining tokens (>, ;, &&, $(...), backticks ...).
  2. Validating every command in a pipeline against an allowlist.
  3. Special-casing `xargs` so it can't smuggle a write command past the check.
  4. Forbidding in-place flags (sed -i) and running with a timeout.
"""
from __future__ import annotations

import os
import shlex
import subprocess
from dataclasses import dataclass

import config


@dataclass
class CommandResult:
    ok: bool
    output: str          # combined stdout+stderr (or the rejection reason)
    exit_code: int | None = None


def _commands_in_segment(tokens: list[str]) -> list[str]:
    """Return every command name that a single pipeline segment will execute.

    Normally that's just tokens[0]. For `xargs [flags] CMD ...` we also return
    CMD, because xargs runs it directly and would otherwise bypass the allowlist.
    """
    if not tokens:
        return []
    cmds = [tokens[0]]
    if tokens[0] == "xargs":
        for tok in tokens[1:]:
            if tok.startswith("-"):
                continue
            cmds.append(tok)   # first non-flag token is the command xargs runs
            break
    return cmds


def _strip_quotes(s: str) -> str:
    """Remove single/double quoted spans so operator chars inside a regex are
    not mistaken for shell redirection. Real shell operators are never quoted."""
    out, quote = [], None
    for ch in s:
        if quote:
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
        else:
            out.append(ch)
    return "".join(out)


def validate(command: str) -> str | None:
    """Return None if the command is safe to run, else a human-readable reason."""
    if not command.strip():
        return "empty command"

    bare = _strip_quotes(command)
    for bad in config.FORBIDDEN_SUBSTRINGS:
        if bad in bare:
            return f"forbidden operator {bad!r} (no redirection, chaining, or substitution)"

    try:
        tokens = shlex.split(command)
    except ValueError as e:
        return f"could not parse command: {e}"

    for tok in tokens:
        if tok.split("=", 1)[0] in config.FORBIDDEN_ARGS:   # handles --output=FILE
            return f"forbidden argument {tok!r} (cannot execute or write to disk)"

    # Split into pipeline segments on '|' and validate each segment's command(s).
    segment: list[str] = []
    segments: list[list[str]] = []
    for tok in tokens:
        if tok == "|":
            segments.append(segment)
            segment = []
        else:
            segment.append(tok)
    segments.append(segment)

    for seg in segments:
        for cmd in _commands_in_segment(seg):
            if cmd not in config.ALLOWED_COMMANDS:
                return (f"command {cmd!r} is not allowed. Allowed: "
                        f"{', '.join(sorted(config.ALLOWED_COMMANDS))}")
    return None


def truncate(text: str) -> str:
    lines = text.splitlines()
    clipped = False
    if len(lines) > config.MAX_OUTPUT_LINES:
        lines = lines[: config.MAX_OUTPUT_LINES]
        clipped = True
    text = "\n".join(lines)
    if len(text) > config.MAX_OUTPUT_CHARS:
        text = text[: config.MAX_OUTPUT_CHARS]
        clipped = True
    if clipped:
        text += "\n... [output truncated; narrow your search to see more]"
    return text


def run(command: str) -> CommandResult:
    """Validate and run a read-only search command, returning a truncated result."""
    reason = validate(command)
    if reason:
        return CommandResult(ok=False, output=f"REJECTED: {reason}")

    env = {**os.environ, "PATH": config.SUBPROCESS_PATH}
    try:
        proc = subprocess.run(
            command,
            shell=True,                 # we vet the string ourselves above
            cwd=config.SEARCH_ROOT,
            capture_output=True,
            text=True,
            timeout=config.COMMAND_TIMEOUT,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return CommandResult(ok=False,
                             output=f"TIMEOUT after {config.COMMAND_TIMEOUT}s — narrow the search")

    # Prefer stdout (the actual results). Keep stderr brief so a noisy
    # `find` full of "Permission denied" doesn't drown the real output.
    stdout = (proc.stdout or "").strip()
    stderr = (proc.stderr or "").strip()
    if stdout and stderr:
        err_lines = stderr.splitlines()
        shown = "\n".join(err_lines[:3])
        more = f"\n... (+{len(err_lines) - 3} more stderr lines)" if len(err_lines) > 3 else ""
        out = f"{stdout}\n[stderr]\n{shown}{more}"
    else:
        out = stdout or stderr or "(no output)"
    return CommandResult(ok=True, output=truncate(out), exit_code=proc.returncode)
