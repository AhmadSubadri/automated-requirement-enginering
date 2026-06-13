from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from .config import ExperimentConfig
from .data import load_requirements, normalize_text, preprocess_requirements
from .evaluation import evaluate_predictions
from .features import target_features
from .models import build_model_pipeline


def grouped_train_test_split(
    token_data: pd.DataFrame,
    *,
    test_size: float,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state,
    )
    train_indices, test_indices = next(
        splitter.split(token_data, groups=token_data["Problem_Number"])
    )
    return (
        token_data.iloc[train_indices].reset_index(drop=True),
        token_data.iloc[test_indices].reset_index(drop=True),
    )


def source_notebook_train_split(
    token_data: pd.DataFrame,
    *,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reproduce the repository notebook's token-level 95:5 split."""
    train_data, validation_data = train_test_split(
        token_data,
        test_size=0.05,
        random_state=random_state,
    )
    return train_data.reset_index(drop=True), validation_data.reset_index(drop=True)


def remove_external_overlap(
    train_requirements: pd.DataFrame, external_requirements: pd.DataFrame
) -> pd.DataFrame:
    external_texts = {normalize_text(text) for text in external_requirements["Problem"]}
    keep_mask = ~train_requirements["Problem"].map(normalize_text).isin(external_texts)
    return train_requirements.loc[keep_mask].reset_index(drop=True)


def sequential_predict(models: dict[str, object], data: pd.DataFrame) -> pd.DataFrame:
    predictions = data[["Problem_Number", "Sentence", "Word", "POS"]].copy()
    predictions["Tag"] = models["Tag"].predict(
        predictions[list(target_features("Tag"))]
    )
    predictions["Class_Related"] = models["Class_Related"].predict(
        predictions[list(target_features("Class_Related"))]
    )
    predictions["Class_R"] = models["Class_R"].predict(
        predictions[list(target_features("Class_R"))]
    )
    return predictions


def train_model_family(
    model_name: str,
    train_data: pd.DataFrame,
    *,
    config: ExperimentConfig,
) -> tuple[dict[str, object], dict[str, float]]:
    models: dict[str, object] = {}
    training_seconds: dict[str, float] = {}

    for target in ("Tag", "Class_Related", "Class_R"):
        pipeline = build_model_pipeline(
            model_name,
            target,
            random_state=config.random_state,
            sentence_svd_components=config.sentence_svd_components,
        )
        started = time.perf_counter()
        pipeline.fit(train_data[list(target_features(target))], train_data[target])
        training_seconds[target] = time.perf_counter() - started
        models[target] = pipeline

    return models, training_seconds


def run_experiment(
    model_name: str,
    protocol: str,
    *,
    config: ExperimentConfig,
    save_models: bool = True,
) -> dict[str, Path]:
    raw_train = load_requirements(config.train_csv)
    external = load_requirements(config.external_test_csv)

    if protocol == "paper_external":
        train_requirements = raw_train
        train_data = preprocess_requirements(
            train_requirements, remove_stopwords=config.remove_stopwords
        )
        test_data = preprocess_requirements(
            external, remove_stopwords=config.remove_stopwords
        )
    elif protocol == "source_notebook_external":
        all_data = preprocess_requirements(
            raw_train, remove_stopwords=config.remove_stopwords
        )
        train_data, _ = source_notebook_train_split(
            all_data, random_state=config.random_state
        )
        test_data = preprocess_requirements(
            external, remove_stopwords=config.remove_stopwords
        )
    elif protocol == "external_no_overlap":
        train_requirements = remove_external_overlap(raw_train, external)
        train_data = preprocess_requirements(
            train_requirements, remove_stopwords=config.remove_stopwords
        )
        test_data = preprocess_requirements(
            external, remove_stopwords=config.remove_stopwords
        )
    elif protocol == "grouped_holdout":
        all_data = preprocess_requirements(
            raw_train, remove_stopwords=config.remove_stopwords
        )
        train_data, test_data = grouped_train_test_split(
            all_data,
            test_size=config.test_size,
            random_state=config.random_state,
        )
    else:
        raise ValueError(f"Unsupported protocol: {protocol}")

    models, training_seconds = train_model_family(
        model_name, train_data, config=config
    )
    prediction_started = time.perf_counter()
    predictions = sequential_predict(models, test_data)
    prediction_seconds = time.perf_counter() - prediction_started
    aggregate, per_problem = evaluate_predictions(
        test_data,
        predictions,
        model_name=model_name,
        protocol=protocol,
        zero_division=1 if protocol == "source_notebook_external" else 0,
    )

    output_dir = config.results_dir / protocol / model_name
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = config.models_dir / protocol / model_name
    model_dir.mkdir(parents=True, exist_ok=True)

    aggregate_path = output_dir / "aggregate_metrics.csv"
    per_problem_path = output_dir / "per_problem_metrics.csv"
    predictions_path = output_dir / "predictions.csv"
    metadata_path = output_dir / "metadata.json"
    aggregate.to_csv(aggregate_path, index=False)
    per_problem.to_csv(per_problem_path, index=False)
    predictions.to_csv(predictions_path, index=False)
    metadata_path.write_text(
        json.dumps(
            {
                "model": model_name,
                "protocol": protocol,
                "train_tokens": len(train_data),
                "test_tokens": len(test_data),
                "train_requirements": int(train_data["Problem_Number"].nunique()),
                "test_requirements": int(test_data["Problem_Number"].nunique()),
                "training_seconds": training_seconds,
                "prediction_seconds": prediction_seconds,
                "random_state": config.random_state,
                "remove_stopwords": config.remove_stopwords,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if save_models:
        for target, model in models.items():
            joblib.dump(model, model_dir / f"{target.lower()}.joblib")

    return {
        "aggregate": aggregate_path,
        "per_problem": per_problem_path,
        "predictions": predictions_path,
        "metadata": metadata_path,
    }
