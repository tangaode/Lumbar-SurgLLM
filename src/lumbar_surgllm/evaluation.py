"""Evaluation helpers for the public two-class task."""

from __future__ import annotations

from typing import Any

import numpy as np

from .labels import DISCECTOMY, FUSION, VALID_LABELS, normalize_label


def binary_metrics(gold: list[str], predicted: list[str]) -> dict[str, Any]:
    """Compute accuracy, precision, recall, and macro-F1."""
    pairs = [(normalize_label(g), normalize_label(p)) for g, p in zip(gold, predicted)]
    pairs = [(g, p) for g, p in pairs if g in VALID_LABELS]
    if not pairs:
        raise ValueError("No valid gold labels found.")

    correct = sum(1 for g, p in pairs if g == p)
    per_class: dict[str, dict[str, float | int]] = {}
    for label in (DISCECTOMY, FUSION):
        tp = sum(1 for g, p in pairs if g == label and p == label)
        fp = sum(1 for g, p in pairs if g != label and p == label)
        fn = sum(1 for g, p in pairs if g == label and p != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": sum(1 for g, _ in pairs if g == label),
        }

    macro_precision = float(np.mean([per_class[label]["precision"] for label in VALID_LABELS]))
    macro_recall = float(np.mean([per_class[label]["recall"] for label in VALID_LABELS]))
    macro_f1 = float(np.mean([per_class[label]["f1"] for label in VALID_LABELS]))
    return {
        "n_cases": len(pairs),
        "valid_predictions": sum(1 for _, p in pairs if p in VALID_LABELS),
        "accuracy": correct / len(pairs),
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "per_class": per_class,
    }
