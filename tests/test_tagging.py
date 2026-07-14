"""Smoke tests for the ticket-tagging pipeline.

These run against the deterministic offline backend so they need no API key and
stay fast + reproducible in CI.
"""
from __future__ import annotations

import pytest

from src import config, data, evaluate, llm, prompts
from src.classifier import TicketTagger


@pytest.fixture(scope="module")
def offline_tagger():
    return TicketTagger(strategy="zero_shot", backend=llm.OfflineBackend())


def test_dataset_loads_with_valid_labels():
    df = data.load_tickets()
    assert len(df) > 0
    assert set(df["label"]).issubset(set(config.CATEGORIES))


def test_prompts_contain_taxonomy():
    sys_zero = prompts.system_prompt(few_shot=False)
    sys_few = prompts.system_prompt(few_shot=True)
    for cat in config.CATEGORIES:
        assert cat in sys_zero and cat in sys_few
    # Few-shot must actually include worked examples.
    assert "Example 1" in sys_few


def test_tagger_returns_valid_topk(offline_tagger):
    preds = offline_tagger.tag("I was charged twice and need a refund for the extra charge.")
    assert 1 <= len(preds) <= config.TOP_K
    for p in preds:
        assert p["tag"] in config.CATEGORIES
        assert 0.0 <= p["confidence"] <= 1.0
    # Confidences must be ranked descending.
    confs = [p["confidence"] for p in preds]
    assert confs == sorted(confs, reverse=True)


def test_offline_backend_beats_random(offline_tagger):
    df = data.load_tickets()
    ranked = [offline_tagger.tag(t) for t in df["text"]]
    metrics = evaluate.evaluate_predictions(df["label"].tolist(), ranked)
    # 8 classes -> random top-1 ~0.125; the keyword baseline should clear 0.5.
    assert metrics["top1_accuracy"] > 0.5
    assert metrics["top3_accuracy"] >= metrics["top1_accuracy"]
