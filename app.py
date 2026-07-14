"""Streamlit app for LLM-based support-ticket auto-tagging.

Run with:  streamlit run app.py

Paste a support ticket, pick a prompting strategy (zero-shot / few-shot), and get
the top-3 predicted tags. Works out of the box with the offline keyword fallback;
set ANTHROPIC_API_KEY to use Claude for real prompt-engineered classification.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src import config, llm
from src.classifier import TicketTagger

st.set_page_config(page_title="Support Ticket Auto-Tagger", page_icon="🏷️", layout="centered")

EXAMPLES = [
    "I was charged twice for my subscription this month — please refund the extra charge.",
    "The app crashes every time I try to upload a photo larger than 10MB.",
    "Could you add a dark mode to the mobile app? It would really help at night.",
    "I want to cancel my plan and get a refund for the unused days.",
]


@st.cache_resource
def get_backend(force_offline: bool):
    return llm.get_backend(force_offline=force_offline)


st.title("🏷️ Support Ticket Auto-Tagger")
st.caption(
    "Classify free-text support tickets into the top-3 most relevant tags using an "
    "LLM (Claude) with zero-shot or few-shot prompting."
)

# --- Sidebar: backend + strategy -----------------------------------------
with st.sidebar:
    st.header("Settings")
    creds = llm.credentials_available()
    st.write("**Backend**")
    if creds:
        st.success(f"Anthropic ready · `{config.LLM_MODEL}`")
        force_offline = st.toggle("Force offline keyword mode", value=False)
    else:
        st.warning("No `ANTHROPIC_API_KEY` found — using the offline keyword fallback.")
        st.caption("Set the key and reload for real LLM classification.")
        force_offline = True

    strategy = st.radio(
        "Prompting strategy",
        ["zero_shot", "few_shot"],
        format_func=lambda s: s.replace("_", "-").title(),
    )
    st.divider()
    st.write("**Taxonomy**")
    st.caption(" · ".join(config.CATEGORIES))

backend = get_backend(force_offline)
tagger = TicketTagger(strategy=strategy, backend=backend)

# --- Main: single ticket --------------------------------------------------
example = st.selectbox("Try an example (or type your own):", ["—"] + EXAMPLES)
default = "" if example == "—" else example
ticket = st.text_area("Support ticket", value=default, height=140,
                      placeholder="e.g. I can't log in even after resetting my password…")

if st.button("Tag ticket", type="primary", use_container_width=True):
    if not ticket.strip():
        st.warning("Please enter a ticket.")
    else:
        preds = tagger.tag(ticket)
        st.divider()
        st.subheader(f"Top-{config.TOP_K} tags · {strategy.replace('_', '-')} · {backend.name}")
        for rank, p in enumerate(preds, 1):
            c1, c2 = st.columns([3, 2])
            c1.markdown(f"**{rank}. {p['tag']}**")
            c2.progress(min(max(p["confidence"], 0.0), 1.0), text=f"{p['confidence']:.2f}")

st.caption(
    "Prompts live in `prompts/` and are fully editable. Evaluation: `python -m src.run`."
)
