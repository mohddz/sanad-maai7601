"""Set-based precision/recall/F1 and outcome deltas used throughout the evaluation."""

from __future__ import annotations

from collections.abc import Iterable


def prf(predicted: Iterable[str], gold: Iterable[str]) -> dict[str, float]:
    p, g = set(predicted), set(gold)
    tp = len(p & g)
    precision = tp / len(p) if p else 0.0
    recall = tp / len(g) if g else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "predicted": len(p),
        "gold": len(g),
    }


def outcome_delta(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    """Change in each outcome from the original exercise to the re-run (negative = improvement
    for harms such as hours_without_help)."""
    return {k: after[k] - before[k] for k in before if k in after}
