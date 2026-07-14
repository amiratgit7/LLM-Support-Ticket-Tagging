"""Run zero-shot vs few-shot tagging over the dataset and evaluate.

Usage:
    python -m src.run                 # auto-selects Anthropic if a key is set
    FORCE_OFFLINE=1 python -m src.run  # deterministic keyword baseline, no key

Produces:
    reports/results.json              # metrics + per-ticket top-3 predictions
    reports/figures/*.png             # comparison + confusion matrices
"""
from __future__ import annotations

import json

from . import config, data, evaluate, llm, visualize
from .classifier import TicketTagger


def run() -> dict:
    print("=" * 70)
    print("LLM SUPPORT-TICKET AUTO-TAGGING — ZERO-SHOT vs FEW-SHOT")
    print("=" * 70)

    df = data.load_tickets()
    gold = df["label"].tolist()
    texts = df["text"].tolist()

    backend = llm.get_backend()
    print(f"\nBackend: {backend.name.upper()}  |  Tickets: {len(df)}  |  Categories: {len(config.CATEGORIES)}")
    if backend.name == "offline":
        print("NOTE: no Anthropic credentials found — using the deterministic keyword")
        print("      fallback. Set ANTHROPIC_API_KEY for true zero/few-shot LLM results.")

    results: dict[str, dict] = {}
    per_ticket: dict[str, list] = {}

    for strategy in ("zero_shot", "few_shot"):
        print(f"\n--- {strategy} ---")
        tagger = TicketTagger(strategy=strategy, backend=backend)
        ranked = [tagger.tag(t) for t in texts]
        metrics = evaluate.evaluate_predictions(gold, ranked)
        results[strategy] = metrics
        per_ticket[strategy] = [
            {"ticket_id": int(tid), "text": txt, "gold": g,
             "predicted_top3": [p["tag"] for p in preds]}
            for tid, txt, g, preds in zip(df["ticket_id"], texts, gold, ranked)
        ]
        print(evaluate.format_metrics(metrics))
        cm = evaluate.confusion(gold, ranked)
        visualize.plot_confusion_matrix(cm, strategy)

    # --- comparison + persistence ----------------------------------------
    visualize.plot_strategy_comparison(results)

    delta = results["few_shot"]["top1_accuracy"] - results["zero_shot"]["top1_accuracy"]
    print("\n" + "-" * 70)
    print(f"Few-shot vs zero-shot Top-1 accuracy delta: {delta:+.4f}")
    if backend.name == "offline":
        print("(Offline baseline is prompt-agnostic, so the two strategies match.)")

    payload = {
        "backend": backend.name,
        "model": config.LLM_MODEL if backend.name == "anthropic" else "keyword-offline",
        "categories": config.CATEGORIES,
        "top_k": config.TOP_K,
        "metrics": results,
        "predictions": per_ticket,
    }
    config.RESULTS_PATH.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved results -> {config.RESULTS_PATH}")
    print(f"Figures -> {config.FIGURES_DIR}")
    print("=" * 70)
    return payload


if __name__ == "__main__":
    run()
