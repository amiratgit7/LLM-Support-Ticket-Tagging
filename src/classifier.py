"""High-level ticket tagger tying prompts + backend together."""
from __future__ import annotations

from . import config, llm, prompts


class TicketTagger:
    """Classify support tickets using a chosen strategy and backend.

    Parameters
    ----------
    strategy : "zero_shot" | "few_shot"
        Which prompt to use.
    backend : optional
        An LLM backend; defaults to the best available (see ``llm.get_backend``).
    """

    def __init__(self, strategy: str = "zero_shot", backend: llm.Backend | None = None):
        if strategy not in ("zero_shot", "few_shot"):
            raise ValueError("strategy must be 'zero_shot' or 'few_shot'")
        self.strategy = strategy
        self.backend = backend or llm.get_backend()
        self._system = prompts.system_prompt(few_shot=(strategy == "few_shot"))

    @property
    def backend_name(self) -> str:
        return self.backend.name

    def tag(self, ticket_text: str) -> list[dict]:
        """Return the top-K ranked tags for a single ticket."""
        user = prompts.user_prompt(ticket_text)
        preds = self.backend.tag(self._system, user)
        # Guarantee a non-empty, capped result even if the backend under-returns.
        if not preds:
            preds = [{"tag": config.CATEGORIES[0], "confidence": 0.0}]
        return preds[: config.TOP_K]

    def top_tag(self, ticket_text: str) -> str:
        return self.tag(ticket_text)[0]["tag"]
