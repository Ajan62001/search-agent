"""The knowledge base: a curated folder where the user drops reference documents.

The main focus is the directory the agent was launched from (config.MAIN_DIR).
The knowledge base (config.KNOWLEDGE_DIR) is secondary — manuals, scans, notes,
PDFs the user wants the agent to be able to consult. We list its contents into
the system prompt so the agent knows what reference material is available and can
`ocr`/grep it on demand.
"""
from __future__ import annotations

import os

import config


def _list_files() -> list[str]:
    os.makedirs(config.KNOWLEDGE_DIR, exist_ok=True)
    files = []
    for root, _dirs, names in os.walk(config.KNOWLEDGE_DIR):
        for n in names:
            files.append(os.path.relpath(os.path.join(root, n), config.KNOWLEDGE_DIR))
    return sorted(files)


def knowledge_for_prompt() -> str:
    """A listing of the knowledge base for the system prompt."""
    files = _list_files()
    header = f"\nKnowledge base (reference documents) at {config.KNOWLEDGE_DIR}:"
    if not files:
        return header + "\n(empty — the user can drop documents here to consult them)"
    shown = files[: config.KNOWLEDGE_LIST_MAX]
    lines = "\n".join(f"- {f}" for f in shown)
    more = (f"\n... (+{len(files) - len(shown)} more files)"
            if len(files) > len(shown) else "")
    return header + "\n" + lines + more
