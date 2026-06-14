from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit

from automated_re_rpl.config import ExperimentConfig
from automated_re_rpl.data import load_requirements
from automated_re_rpl.pairwise import build_pairwise_datasets


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = ROOT / "paper" / "artifacts"
RANDOM_STATE = 42


def dataset_summary(
    requirements: pd.DataFrame,
    class_attribute: pd.DataFrame,
    pair_audit: pd.DataFrame,
) -> pd.DataFrame:
    attribute_count = sum(
        len(attribute.split(","))
        for value in requirements["Atributes"]
        for attribute in re.findall(r"\[([^\]]+)\]", str(value))
    )
    return pd.DataFrame(
        [
            {
                "requirements": len(requirements),
                "raw_class_entries": int(
                    requirements["Class"].str.count(",").add(1).sum()
                ),
                "raw_attribute_entries": int(attribute_count),
                "parsed_attribute_assignments": int(
                    pair_audit["Class_Attribute_Positives"].sum()
                ),
                "covered_class_attribute_positives": int(
                    class_attribute["Label"].sum()
                ),
                "raw_relationship_entries": int(
                    requirements["Relationship"].str.count(",").add(1).sum()
                ),
                "parsed_class_relationships": int(
                    pair_audit["Annotated_Class_Relationships"].sum()
                ),
                "covered_class_relationships": int(
                    pair_audit["Covered_Class_Relationships"].sum()
                ),
                "missing_values": int(requirements.isna().sum().sum()),
            }
        ]
    )


def split_manifest(requirements: pd.DataFrame) -> pd.DataFrame:
    problem_numbers = np.arange(1, len(requirements) + 1)
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=0.20, random_state=RANDOM_STATE
    )
    train_idx, test_idx = next(
        splitter.split(problem_numbers, groups=problem_numbers)
    )
    test_ids = set(problem_numbers[test_idx])
    return pd.DataFrame(
        {
            "problem_number": problem_numbers,
            "partition": [
                "test" if problem_number in test_ids else "train"
                for problem_number in problem_numbers
            ],
            "random_state": RANDOM_STATE,
        }
    )


def source_replication_results() -> pd.DataFrame:
    source = pd.read_csv(
        RESULTS / "03 result" / "strict_comparison_vs_source_svm.csv"
    )
    return source[
        [
            "target",
            "model",
            "accuracy",
            "precision_macro",
            "recall_macro",
            "f1_macro",
            "svm_f1",
            "f1_delta",
        ]
    ].sort_values(["target", "model"])


def grouped_results() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "01 result" / "all_model_comparison.csv").query(
        "protocol == 'grouped_holdout'"
    )


def optimized_results() -> pd.DataFrame:
    rows = []
    root = RESULTS / "optimized_grouped_holdout_free"
    for path in sorted(root.glob("*/aggregate_metrics.csv")):
        rows.append(pd.read_csv(path))
    return pd.concat(rows, ignore_index=True).sort_values(["target", "model"])


def pairwise_results() -> pd.DataFrame:
    return pd.read_csv(
        RESULTS / "pairwise_grouped_holdout" / "pairwise_comparison.csv"
    ).sort_values(["task", "rank_positive_f1"])


def pairwise_bootstrap(iterations: int = 3000) -> pd.DataFrame:
    root = RESULTS / "pairwise_grouped_holdout"
    rng = np.random.default_rng(RANDOM_STATE)
    rows = []
    for task in ("Class_Attribute", "Class_Class"):
        baseline = pd.read_csv(root / "source_svm" / task / "predictions.csv")
        problem_ids = np.array(sorted(baseline["Problem_Number"].unique()))
        for model_name in (
            "logistic_regression",
            "random_forest",
            "xgboost",
        ):
            alternative = pd.read_csv(
                root / model_name / task / "predictions.csv"
            )
            key_columns = ["Problem_Number", "Left", "Right", "Label"]
            if not baseline[key_columns].equals(alternative[key_columns]):
                raise ValueError(f"Prediction rows differ for {model_name}/{task}")

            groups = {}
            for problem_id in problem_ids:
                mask = baseline["Problem_Number"].eq(problem_id)
                groups[problem_id] = (
                    baseline.loc[mask, "Label"].to_numpy(),
                    baseline.loc[mask, "Prediction"].to_numpy(),
                    alternative.loc[mask, "Prediction"].to_numpy(),
                )

            deltas = np.empty(iterations)
            for iteration in range(iterations):
                sample = rng.choice(
                    problem_ids, size=len(problem_ids), replace=True
                )
                truth = np.concatenate([groups[item][0] for item in sample])
                source_predictions = np.concatenate(
                    [groups[item][1] for item in sample]
                )
                alternative_predictions = np.concatenate(
                    [groups[item][2] for item in sample]
                )
                deltas[iteration] = f1_score(
                    truth, alternative_predictions, zero_division=0
                ) - f1_score(truth, source_predictions, zero_division=0)

            point_delta = f1_score(
                alternative["Label"], alternative["Prediction"], zero_division=0
            ) - f1_score(
                baseline["Label"], baseline["Prediction"], zero_division=0
            )
            lower, upper = np.quantile(deltas, [0.025, 0.975])
            rows.append(
                {
                    "task": task,
                    "model": model_name,
                    "delta_f1_positive": point_delta,
                    "ci95_low": lower,
                    "ci95_high": upper,
                    "bootstrap_probability_nonpositive": float(
                        np.mean(deltas <= 0)
                    ),
                    "bootstrap_iterations": iterations,
                    "cluster_count": len(problem_ids),
                    "random_state": RANDOM_STATE,
                }
            )
    return pd.DataFrame(rows)


def artifact_inventory() -> pd.DataFrame:
    rows = []
    for path in sorted(RESULTS.rglob("*")):
        if "distilbert" in {part.lower() for part in path.parts}:
            continue
        if path.is_file() and path.suffix.lower() in {".csv", ".json", ".md"}:
            rows.append(
                {
                    "path": path.relative_to(ROOT).as_posix(),
                    "type": path.suffix.lower().lstrip("."),
                    "bytes": path.stat().st_size,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    requirements = load_requirements(ExperimentConfig().train_csv)
    class_attribute, class_class, pair_audit = build_pairwise_datasets(requirements)

    tables = {
        "dataset_summary": dataset_summary(
            requirements, class_attribute, pair_audit
        ),
        "split_manifest": split_manifest(requirements),
        "source_replication": source_replication_results(),
        "grouped_baseline": grouped_results(),
        "optimized_models": optimized_results(),
        "pairwise_results": pairwise_results(),
        "pairwise_bootstrap": pairwise_bootstrap(),
        "pairwise_dataset_audit": pair_audit,
        "artifact_inventory": artifact_inventory(),
    }

    for name, frame in tables.items():
        frame.to_csv(OUTPUT / f"{name}.csv", index=False)

    with pd.ExcelWriter(
        OUTPUT / "experimental_evidence.xlsx", engine="openpyxl"
    ) as writer:
        for name, frame in tables.items():
            frame.to_excel(writer, sheet_name=name[:31], index=False)

    summary = {
        "random_state": RANDOM_STATE,
        "test_ratio": 0.20,
        "train_requirements": int(
            tables["split_manifest"]["partition"].eq("train").sum()
        ),
        "test_requirements": int(
            tables["split_manifest"]["partition"].eq("test").sum()
        ),
        "class_attribute_pairs": {
            "total": len(class_attribute),
            "positive": int(class_attribute["Label"].sum()),
        },
        "class_class_pairs": {
            "total": len(class_class),
            "positive": int(class_class["Label"].sum()),
        },
        "source_files": [
            "data/raw/requirements.csv",
            "data/raw/evaluation_12.csv",
            "results/03 result/strict_comparison_vs_source_svm.csv",
            "results/optimized_grouped_holdout_free/*/aggregate_metrics.csv",
            "results/pairwise_grouped_holdout/pairwise_comparison.csv",
        ],
    }
    (OUTPUT / "experiment_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"Publication artifacts written to {OUTPUT}")


if __name__ == "__main__":
    main()
