"""Prompt construction for zero-shot and few-shot classification.

Prompt *text* lives in editable files under ``prompts/`` so non-engineers can
tweak wording without touching Python. This module only loads those templates
and fills in the taxonomy / few-shot examples.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import config

_ZERO_SHOT_TEMPLATE = config.PROMPTS_DIR / "system_zero_shot.txt"
_FEW_SHOT_TEMPLATE = config.PROMPTS_DIR / "system_few_shot.txt"
_FEW_SHOT_EXAMPLES = config.PROMPTS_DIR / "few_shot_examples.json"


def _categories_block() -> str:
    return "\n".join(f"- {c}" for c in config.CATEGORIES)


def _format_examples() -> str:
    """Render the few-shot examples as compact, model-readable blocks."""
    examples = json.loads(_FEW_SHOT_EXAMPLES.read_text(encoding="utf-8"))
    blocks = []
    for i, ex in enumerate(examples, 1):
        tags = json.dumps(
            [{"tag": t, "confidence": round(1.0 - 0.25 * j, 2)} for j, t in enumerate(ex["tags"])]
        )
        blocks.append(
            f'Example {i}\nTicket: "{ex["text"]}"\nOutput: {{"predictions": {tags}}}'
        )
    return "\n\n".join(blocks)


def system_prompt(few_shot: bool) -> str:
    """Return the system prompt for the requested strategy."""
    template_path: Path = _FEW_SHOT_TEMPLATE if few_shot else _ZERO_SHOT_TEMPLATE
    template = template_path.read_text(encoding="utf-8")
    filled = template.replace("{categories}", _categories_block()).replace(
        "{top_k}", str(config.TOP_K)
    )
    if few_shot:
        filled = filled.replace("{examples}", _format_examples())
    return filled


def user_prompt(ticket_text: str) -> str:
    """Wrap a ticket for the user turn."""
    return f'Ticket: "{ticket_text}"\n\nReturn the {config.TOP_K} best tags as JSON.'
