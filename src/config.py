"""Central configuration for the LLM support-ticket auto-tagging project.

Categories, model settings, and paths live here so prompts, the classifier, and
the Streamlit app all agree on the label space. The taxonomy is intentionally
small and mutually distinct to keep evaluation meaningful.
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
PROMPTS_DIR = PROJECT_ROOT / "prompts"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

TICKETS_PATH = DATA_DIR / "tickets.csv"
RESULTS_PATH = REPORTS_DIR / "results.json"

for _d in (DATA_DIR, REPORTS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Tag taxonomy
# --------------------------------------------------------------------------- #
# The canonical set of support-ticket categories. Editing this list (and the
# matching prompt files in prompts/) is all that is needed to re-target the
# classifier to a different taxonomy.
CATEGORIES = [
    "Billing & Payment",
    "Login & Account Access",
    "Bug & Technical Issue",
    "Feature Request",
    "How-To Question",
    "Cancellation & Refund",
    "Shipping & Delivery",
    "General Feedback",
]

TOP_K = 3  # number of ranked tags to output per ticket

# --------------------------------------------------------------------------- #
# LLM settings
# --------------------------------------------------------------------------- #
# Default to Anthropic's most capable model; override with LLM_MODEL. For this
# high-volume classification task, "claude-haiku-4-5" is a cheaper alternative.
LLM_MODEL = os.getenv("LLM_MODEL", "claude-opus-4-8")
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "512"))
# "low" effort keeps latency/cost down — classification does not need deep reasoning.
LLM_EFFORT = os.getenv("LLM_EFFORT", "low")

# Forces the offline keyword fallback even if an API key is present (useful for
# fully-reproducible, no-cost runs / CI).
FORCE_OFFLINE = os.getenv("FORCE_OFFLINE", "0") == "1"
