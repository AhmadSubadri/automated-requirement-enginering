from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from automated_re_rpl.config import ExperimentConfig
from automated_re_rpl.data import load_requirements, preprocess_requirements
from automated_re_rpl.experiment import grouped_train_test_split


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def collect_classical_metrics() -> pd.DataFrame:
    paths = list(RESULTS.rglob("aggregate_metrics.csv"))
    if not paths:
        raise FileNotFoundError("No aggregate_metrics.csv files found in results.")
    return pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)


def collect_distilbert_metrics() -> pd.DataFrame:
    path = RESULTS / "grouped_holdout" / "distilbert" / "tag_model" / "metrics.json"
    if not path.exists():
        return pd.DataFrame()
    metrics = json.loads(path.read_text(encoding="utf-8"))
    return pd.DataFrame(
        [
            {
                "protocol": "grouped_holdout",
                "model": "distilbert",
                "target": "Tag",
                "accuracy": metrics["accuracy"],
                "precision_macro": metrics["precision_macro"],
                "recall_macro": metrics["recall_macro"],
                "f1_macro": metrics["f1_macro"],
                "device": metrics.get("device", "unknown"),
            }
        ]
    )


def audit_unseen_labels() -> pd.DataFrame:
    config = ExperimentConfig()
    tokens = preprocess_requirements(load_requirements(config.train_csv))
    train, test = grouped_train_test_split(
        tokens,
        test_size=config.test_size,
        random_state=config.random_state,
    )
    rows: list[dict[str, object]] = []
    for target in ("Tag", "Class_Related", "Class_R"):
        train_labels = set(train[target])
        test_labels = set(test[target])
        unseen_labels = test_labels - train_labels
        meaningful_test = test[test[target] != "Other"]
        unseen_rows = meaningful_test[meaningful_test[target].isin(unseen_labels)]
        rows.append(
            {
                "target": target,
                "train_label_count": len(train_labels),
                "test_label_count": len(test_labels),
                "unseen_test_label_count": len(unseen_labels),
                "meaningful_test_tokens": len(meaningful_test),
                "unseen_meaningful_tokens": len(unseen_rows),
                "unseen_meaningful_ratio": len(unseen_rows)
                / max(1, len(meaningful_test)),
            }
        )
    return pd.DataFrame(rows)


def percent(value: float) -> str:
    return f"{value * 100:.2f}%"


def main() -> None:
    classical = collect_classical_metrics()
    distilbert = collect_distilbert_metrics()
    consolidated = pd.concat([classical, distilbert], ignore_index=True, sort=False)
    consolidated = consolidated.sort_values(
        ["protocol", "target", "f1_macro"], ascending=[True, True, False]
    )
    consolidated.to_csv(RESULTS / "consolidated_metrics.csv", index=False)

    unseen = audit_unseen_labels()
    unseen.to_csv(RESULTS / "unseen_label_audit.csv", index=False)

    grouped = consolidated[consolidated["protocol"] == "grouped_holdout"]
    paper_external = consolidated[consolidated["protocol"] == "paper_external"]
    grouped_tag = grouped[grouped["target"] == "Tag"].sort_values(
        "f1_macro", ascending=False
    )

    lines = [
        "# Experiment Analysis",
        "",
        "## Main Result: Grouped Holdout",
        "",
        "The grouped 80:20 split contains 84 training requirements and 21 test requirements.",
        "No requirement appears in both sets.",
        "",
        "### Tag Ranking",
        "",
        "| Rank | Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for rank, (_, row) in enumerate(grouped_tag.iterrows(), start=1):
        lines.append(
            f"| {rank} | {row['model']} | {percent(row['accuracy'])} | "
            f"{percent(row['precision_macro'])} | {percent(row['recall_macro'])} | "
            f"{percent(row['f1_macro'])} |"
        )

    lines.extend(
        [
            "",
            "### Classical Models Across Targets",
            "",
            "| Model | Tag F1 | Class_Related F1 | Class_R F1 |",
            "|---|---:|---:|---:|",
        ]
    )
    pivot = classical[classical["protocol"] == "grouped_holdout"].pivot_table(
        index="model", columns="target", values="f1_macro"
    )
    for model, row in pivot.iterrows():
        lines.append(
            f"| {model} | {percent(row['Tag'])} | "
            f"{percent(row['Class_Related'])} | {percent(row['Class_R'])} |"
        )

    lines.extend(
        [
            "",
            "## Paper-External Replication",
            "",
            "This protocol is not an independent generalization test because 11 of the 12",
            "external requirements are exact copies of training requirements.",
            "",
            "| Model | Tag F1 | Class_Related F1 | Class_R F1 |",
            "|---|---:|---:|---:|",
        ]
    )
    external_pivot = paper_external.pivot_table(
        index="model", columns="target", values="f1_macro"
    )
    for model, row in external_pivot.iterrows():
        lines.append(
            f"| {model} | {percent(row['Tag'])} | "
            f"{percent(row['Class_Related'])} | {percent(row['Class_R'])} |"
        )

    lines.extend(
        [
            "",
            "## Unseen-Label Limitation",
            "",
            "| Target | Unseen labels | Meaningful test tokens with unseen labels |",
            "|---|---:|---:|",
        ]
    )
    for _, row in unseen.iterrows():
        lines.append(
            f"| {row['target']} | {int(row['unseen_test_label_count'])} | "
            f"{int(row['unseen_meaningful_tokens'])}/{int(row['meaningful_test_tokens'])} "
            f"({percent(row['unseen_meaningful_ratio'])}) |"
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- DistilBERT is the best Tag model on grouped holdout.",
            "- Logistic Regression is the strongest classical Tag model and the best",
            "  Class_Related model on grouped holdout.",
            "- XGBoost has the highest grouped Class_R macro F1, but the absolute score",
            "  remains too low for reliable deployment.",
            "- Relation targets are formulated as closed-set class-name classification.",
            "  A model cannot predict domain class labels absent from training, which",
            "  explains much of the collapse under a leakage-free split.",
            "- Accuracy is not sufficient because the Other class dominates. Macro F1",
            "  should be the primary metric.",
        ]
    )
    (RESULTS / "EXPERIMENT_ANALYSIS.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    print(f"Saved {RESULTS / 'consolidated_metrics.csv'}")
    print(f"Saved {RESULTS / 'unseen_label_audit.csv'}")
    print(f"Saved {RESULTS / 'EXPERIMENT_ANALYSIS.md'}")


if __name__ == "__main__":
    main()
