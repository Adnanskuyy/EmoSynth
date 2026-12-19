"""Metrics — spec §10 reporting fields."""

from __future__ import annotations

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def metrics_dict(y_true, y_pred, label_names: list[str]) -> dict:
    """Weighted-F1 (headline), macro-F1, per-class F1, accuracy."""
    y_true, y_pred = list(y_true), list(y_pred)
    ids = list(range(len(label_names)))
    per_class = f1_score(y_true, y_pred, labels=ids, average=None, zero_division=0)
    out = {
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }
    out.update({f"f1_{name}": float(v) for name, v in zip(label_names, per_class)})
    return out


def confusion(y_true, y_pred, label_names: list[str]):
    """Rows = true, columns = predicted, in label_names order."""
    return confusion_matrix(y_true, y_pred, labels=list(range(len(label_names))))
