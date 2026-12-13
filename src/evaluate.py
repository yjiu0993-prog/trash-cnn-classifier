"""Evaluation metrics (Accuracy, Macro-P/R/F1), confusion matrix, and error analysis.
Owner: 丁锦春 (Model Evaluation, Visualization & Error Analysis)
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.dataset import CLASS_NAMES


def compute_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
    """Compute Accuracy and Macro Precision/Recall/F1 with zero_division=0."""
    acc = float(accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    return {
        "accuracy": acc,
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
    }


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader,
    device: torch.device,
    criterion: nn.Module | None = None,
) -> Dict[str, Any]:
    model.eval()
    y_true: List[int] = []
    y_pred: List[int] = []
    confidences: List[float] = []
    paths: List[str] = []
    total_loss = 0.0
    total_samples = 0

    for images, labels, batch_paths in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        if criterion is not None:
            loss = criterion(logits, labels)
            total_loss += float(loss.item()) * labels.size(0)
        probs = torch.softmax(logits, dim=1)
        max_probs, preds = torch.max(probs, dim=1)

        y_true.extend(labels.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())
        confidences.extend(max_probs.cpu().tolist())
        paths.extend(list(batch_paths))
        total_samples += labels.size(0)

    metrics = compute_metrics(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES)))).tolist()
    per_class = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    misclassified = [
        {
            "path": p,
            "true_label": CLASS_NAMES[yt],
            "pred_label": CLASS_NAMES[yp],
            "confidence": float(c),
        }
        for p, yt, yp, c in zip(paths, y_true, y_pred, confidences)
        if yt != yp
    ]
    misclassified.sort(key=lambda x: x["confidence"], reverse=True)

    return {
        "loss": total_loss / max(total_samples, 1) if criterion is not None else None,
        "metrics": metrics,
        "confusion_matrix": cm,
        "per_class": per_class,
        "misclassified": misclassified,
        "num_samples": total_samples,
    }
