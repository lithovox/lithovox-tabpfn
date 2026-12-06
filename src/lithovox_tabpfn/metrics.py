"""Voxel metrics for comparing TabPFN with lithovox-app's 2D indicator kriging."""

import math

import numpy as np


def _counts(values: np.ndarray, size: int) -> np.ndarray:
    counts = np.bincount(values, minlength=size)
    return counts[:size]


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, soils: int) -> list[list[int]]:
    """Rows are the true class, columns the predicted class; an empty prediction is the last
    column."""
    matrix = np.zeros((soils, soils + 1), dtype=int)
    for true, predicted in zip(y_true.tolist(), y_pred.tolist(), strict=True):
        column = predicted if predicted >= 0 else soils
        matrix[true, column] += 1
    return matrix.tolist()


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true == y_pred)) if len(y_true) else 0.0


def class_scores(y_true: np.ndarray, y_pred: np.ndarray, soils: int) -> list[dict]:
    """Precision, recall and F1 per soil that occurs in the truth."""
    scores = []
    for soil in range(soils):
        true = y_true == soil
        if not true.any():
            continue
        predicted = y_pred == soil
        tp = int(np.sum(true & predicted))
        fp = int(np.sum(~true & predicted))
        fn = int(np.sum(true & ~predicted))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        scores.append(
            {
                "soil": soil,
                "support": int(true.sum()),
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
    return scores


def macro_f1(scores: list[dict]) -> float:
    return float(np.mean([score["f1"] for score in scores])) if scores else 0.0


def balanced_accuracy(scores: list[dict]) -> float:
    return float(np.mean([score["recall"] for score in scores])) if scores else 0.0


def kappa(y_true: np.ndarray, y_pred: np.ndarray, soils: int) -> float:
    """Cohen's kappa, with an empty prediction as one extra class."""
    n = len(y_true)
    if n == 0:
        return 0.0
    true_counts = _counts(y_true, soils + 1)
    predicted = np.where(y_pred >= 0, y_pred, soils)
    predicted_counts = _counts(predicted, soils + 1)
    observed = float(np.mean(y_true == predicted))
    expected = float(np.sum(true_counts * predicted_counts)) / (n * n)
    return (observed - expected) / (1 - expected) if expected < 1 else 0.0


def probabilities(
    y_true: np.ndarray, proba: np.ndarray, soils: int
) -> tuple[float | None, float | None, float | None]:
    """Log loss, Brier score and expected calibration error for a full probability matrix."""
    if len(y_true) == 0 or proba.size == 0:
        return None, None, None
    proba = np.asarray(proba, dtype=float)
    if proba.shape != (len(y_true), soils):
        raise ValueError(f"Probabilities must be {len(y_true)} by {soils}")
    proba = np.clip(proba, 1e-12, None)
    proba = proba / proba.sum(axis=1, keepdims=True)
    one_hot = np.zeros_like(proba)
    one_hot[np.arange(len(y_true)), y_true] = 1.0
    log_loss = float(-np.mean(np.log(proba[np.arange(len(y_true)), y_true])))
    brier = float(np.mean(np.sum((proba - one_hot) ** 2, axis=1)))
    confidence = proba.max(axis=1)
    correct = (proba.argmax(axis=1) == y_true).astype(float)
    ece = 0.0
    for lower in np.linspace(0.0, 0.9, 10):
        upper = lower + 0.1
        in_bin = (confidence > lower) & (confidence <= upper)
        if in_bin.any():
            miss = abs(float(correct[in_bin].mean() - confidence[in_bin].mean()))
            ece += float(in_bin.mean()) * miss
    return log_loss, brier, ece


def _boundaries(codes: np.ndarray) -> np.ndarray:
    return np.flatnonzero(codes[1:] != codes[:-1]) + 1


def boundary_error(truth: np.ndarray, predicted: np.ndarray, dz: float) -> float | None:
    """Mean vertical distance (m) from a true layer boundary to the nearest predicted boundary."""
    true_boundaries = _boundaries(truth)
    if len(true_boundaries) == 0:
        return None
    predicted_boundaries = _boundaries(predicted)
    if len(predicted_boundaries) == 0:
        return float(len(truth) * dz)
    misses = [
        float(np.min(np.abs(predicted_boundaries - boundary))) * dz
        for boundary in true_boundaries
    ]
    return float(np.mean(misses))


def score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    soils: int,
    proba: np.ndarray | None = None,
    boundary_errors: list[float | None] | None = None,
) -> dict:
    """Scalar and per-class metrics for one fold and one method."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    class_scores_ = class_scores(y_true, y_pred, soils)
    log_loss, brier, ece = (
        probabilities(y_true, proba, soils) if proba is not None else (None, None, None)
    )
    usable_boundaries = [value for value in (boundary_errors or []) if value is not None]
    return {
        "n": int(len(y_true)),
        "accuracy": accuracy(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy(class_scores_),
        "macro_f1": macro_f1(class_scores_),
        "kappa": kappa(y_true, y_pred, soils),
        "empty_predictions": int(np.sum(y_pred < 0)),
        "confusion": confusion_matrix(y_true, y_pred, soils),
        "classes": class_scores_,
        "log_loss": log_loss,
        "brier": brier,
        "ece": ece,
        "boundary_error": float(np.mean(usable_boundaries)) if usable_boundaries else None,
    }


def bootstrap_interval(
    values: list[float], seed: int = 0, samples: int = 2000
) -> tuple[float, float] | None:
    """95% percentile bootstrap interval of the mean of `values` across folds."""
    if not values:
        return None
    array = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.array(
        [rng.choice(array, size=len(array), replace=True).mean() for _ in range(samples)]
    )
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def mean_std(values: list[float | None]) -> dict:
    usable = [value for value in values if value is not None and math.isfinite(value)]
    if not usable:
        return {"mean": None, "std": None, "folds": 0}
    return {
        "mean": float(np.mean(usable)),
        "std": float(np.std(usable, ddof=1)) if len(usable) > 1 else 0.0,
        "folds": len(usable),
    }
