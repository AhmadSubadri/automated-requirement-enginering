from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def classification_metrics(
    y_true: pd.Series, y_pred: np.ndarray, *, zero_division: int = 0
) -> dict[str, float]:
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=zero_division,
    )
    precision_weighted, recall_weighted, f1_weighted, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="weighted",
            zero_division=zero_division,
        )
    )

    semantic_mask = y_true.to_numpy() != "Other"
    if semantic_mask.any():
        semantic_precision, semantic_recall, semantic_f1, _ = (
            precision_recall_fscore_support(
                y_true.to_numpy()[semantic_mask],
                np.asarray(y_pred)[semantic_mask],
                average="macro",
                zero_division=zero_division,
            )
        )
    else:
        semantic_precision = semantic_recall = semantic_f1 = 0.0

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "precision_weighted": precision_weighted,
        "recall_weighted": recall_weighted,
        "f1_weighted": f1_weighted,
        "precision_non_other": semantic_precision,
        "recall_non_other": semantic_recall,
        "f1_non_other": semantic_f1,
    }


def evaluate_predictions(
    truth: pd.DataFrame,
    predictions: pd.DataFrame,
    *,
    model_name: str,
    protocol: str,
    zero_division: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    aggregate_rows: list[dict[str, object]] = []
    per_problem_rows: list[dict[str, object]] = []

    for target in ("Tag", "Class_Related", "Class_R"):
        aggregate_rows.append(
            {
                "model": model_name,
                "protocol": protocol,
                "target": target,
                **classification_metrics(
                    truth[target], predictions[target], zero_division=zero_division
                ),
            }
        )

        for problem_number, indices in truth.groupby("Problem_Number").groups.items():
            per_problem_rows.append(
                {
                    "model": model_name,
                    "protocol": protocol,
                    "problem_number": problem_number,
                    "target": target,
                    **classification_metrics(
                        truth.loc[indices, target],
                        predictions.loc[indices, target].to_numpy(),
                        zero_division=zero_division,
                    ),
                }
            )

    return pd.DataFrame(aggregate_rows), pd.DataFrame(per_problem_rows)
