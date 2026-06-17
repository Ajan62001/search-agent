"""Persistent self-notes so the agent gets faster over time.

The agent records durable facts it discovers ("PDFs live in ~/Documents",
"the invoices folder is ~/work/2024/invoices") via the `remember` tool. On the
next run those notes are loaded straight into the system prompt, so the agent
goes directly to the right place instead of re-scanning the filesystem.
"""
from __future__ import annotations

import json
import os
from datetime import datetime

import config


def _load_raw() -> list[dict]:
    try:
        with open(config.NOTES_FILE, encoding="utf-8") as f:
            return json.load(f).get("notes", [])
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def add_note(text: str) -> str:
    """Save a durable fact. Returns a short confirmation for the model."""
    text = text.strip()
    if not text:
        return "empty note, nothing saved"

    notes = _load_raw()
    # Dedupe on exact (case-insensitive) text; refresh timestamp instead.
    notes = [n for n in notes if n.get("text", "").lower() != text.lower()]
    notes.append({"text": text, "ts": datetime.now().isoformat(timespec="seconds")})
    notes = notes[-config.MAX_NOTES:]

    os.makedirs(config.DATA_DIR, exist_ok=True)
    with open(config.NOTES_FILE, "w", encoding="utf-8") as f:
        json.dump({"notes": notes}, f, indent=2)
    return f"saved note ({len(notes)} total)"


def notes_for_prompt() -> str:
    """Recent notes formatted for the system prompt, or '' if none."""
    notes = _load_raw()[-config.NOTES_IN_PROMPT:]
    if not notes:
        return ""
    lines = "\n".join(f"- {n['text']}" for n in notes)
    return ("\nNotes you saved on earlier runs (use them to search faster; "
            "verify before trusting if the filesystem may have changed):\n" + lines)
