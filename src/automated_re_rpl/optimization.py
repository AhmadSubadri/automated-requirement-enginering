from __future__ import annotations

import json
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from joblib import Memory
from sklearn.compose import ColumnTransformer
from sklearn.base import clone
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from .config import ExperimentConfig
from .evaluation import evaluate_predictions
from .features import extra_features, target_features
from .features import build_preprocessor
from .models import EncodedXGBClassifier


NUMERIC_FEATURES = (
    "Word_Length",
    "Sentence_Length",
    "Token_Position",
    "Has_Hyphen",
    "Is_Digit",
    "Is_Noun",
    "Is_Verb",
)


class FittedFeatureClassifier:
    def __init__(self, preprocessor, classifier) -> None:
        self.preprocessor = preprocessor
        self.classifier = classifier

    def predict(self, data: pd.DataFrame) -> np.ndarray:
        return self.classifier.predict(self.preprocessor.transform(data))


@dataclass
class TuningOutcome:
    best_estimator_: FittedFeatureClassifier
    best_score_: float
    best_params_: dict[str, object]


def add_engineered_features(data: pd.DataFrame) -> pd.DataFrame:
    frame = data.copy()
    sentence_groups = frame.groupby(
        ["Problem_Number", "Sentence_Number"], sort=False
    )["Word"]
    token_index = sentence_groups.cumcount()
    sentence_size = sentence_groups.transform("size")
    frame["Word_Length"] = frame["Word"].str.len().astype(float)
    frame["Sentence_Length"] = sentence_size.astype(float)
    frame["Token_Position"] = token_index / np.maximum(sentence_size - 1, 1)
    frame["Has_Hyphen"] = frame["Word"].str.contains("-", regex=False).astype(float)
    frame["Is_Digit"] = frame["Word"].str.fullmatch(r"\d+(?:\.\d+)?").astype(float)
    frame["Is_Noun"] = frame["POS"].str.startswith("NN").astype(float)
    frame["Is_Verb"] = frame["POS"].str.startswith("VB").astype(float)
    return frame


def _categorical_transformers(target: str, *, dense: bool) -> list[tuple]:
    transformers: list[tuple] = [
        (
            "pos_onehot",
            OneHotEncoder(handle_unknown="ignore", sparse_output=not dense),
            ["POS"],
        )
    ]
    for feature in extra_features(target):
        transformers.append(
            (
                f"{feature.lower()}_onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=not dense),
                [feature],
            )
        )
    return transformers


def build_logistic_preprocessor(target: str) -> ColumnTransformer:
    transformers: list[tuple] = [
        (
            "word_tfidf",
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
            "Word",
        ),
        (
            "word_char_tfidf",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(2, 5),
                min_df=2,
                sublinear_tf=True,
            ),
            "Word",
        ),
        (
            "sentence_tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=2,
                max_features=30000,
                sublinear_tf=True,
            ),
            "Sentence",
        ),
        (
            "numeric",
            StandardScaler(with_mean=False),
            list(NUMERIC_FEATURES),
        ),
    ]
    transformers.extend(_categorical_transformers(target, dense=False))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_dense_tree_preprocessor(target: str) -> ColumnTransformer:
    transformers: list[tuple] = [
        (
            "word_char_svd",
            Pipeline(
                [
                    (
                        "tfidf",
                        TfidfVectorizer(
                            analyzer="char_wb",
                            ngram_range=(2, 5),
                            min_df=2,
                            sublinear_tf=True,
                        ),
                    ),
                    (
                        "svd",
                        TruncatedSVD(
                            n_components=16,
                            n_iter=2,
                            random_state=42,
                        ),
                    ),
                ]
            ),
            "Word",
        ),
        (
            "sentence_svd",
            Pipeline(
                [
                    (
                        "tfidf",
                        TfidfVectorizer(
                            ngram_range=(1, 2),
                            min_df=2,
                            max_features=10000,
                            sublinear_tf=True,
                        ),
                    ),
                    (
                        "svd",
                        TruncatedSVD(
                            n_components=32,
                            n_iter=2,
                            random_state=42,
                        ),
                    ),
                ]
            ),
            "Sentence",
        ),
        ("numeric", "passthrough", list(NUMERIC_FEATURES)),
    ]
    transformers.extend(_categorical_transformers(target, dense=True))
    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.0,
    )


def build_optimized_pipeline(model_name: str, target: str, random_state: int) -> Pipeline:
    cache = Memory(
        location=str(Path(tempfile.gettempdir()) / "automated_re_rpl_cache"),
        verbose=0,
    )
    if model_name == "logistic_regression":
        return Pipeline(
            [
                ("preprocessor", build_logistic_preprocessor(target)),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=4000,
                        class_weight="balanced",
                        solver="lbfgs",
                        random_state=random_state,
                    ),
                ),
            ],
            memory=cache,
        )
    if model_name == "random_forest":
        return Pipeline(
            [
                ("preprocessor", build_dense_tree_preprocessor(target)),
                (
                    "classifier",
                    RandomForestClassifier(
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                ),
            ],
            memory=cache,
        )
    if model_name == "xgboost":
        return Pipeline(
            [
                ("preprocessor", build_dense_tree_preprocessor(target)),
                (
                    "classifier",
                    EncodedXGBClassifier(random_state=random_state),
                ),
            ],
            memory=cache,
        )
    raise ValueError(f"Unsupported model: {model_name}")


def parameter_distributions(model_name: str) -> dict[str, object]:
    if model_name == "logistic_regression":
        return {
            "classifier__C": loguniform(0.05, 30.0),
            "classifier__class_weight": [None, "balanced"],
        }
    if model_name == "random_forest":
        return {
            "classifier__n_estimators": randint(80, 221),
            "classifier__max_depth": [20, 35, 50],
            "classifier__min_samples_leaf": randint(1, 4),
            "classifier__max_features": ["sqrt", "log2", 0.3, 0.5, 0.7],
        }
    if model_name == "xgboost":
        return {
            "classifier__n_estimators": randint(25, 81),
            "classifier__max_depth": randint(2, 5),
            "classifier__learning_rate": loguniform(0.04, 0.2),
            "classifier__min_child_weight": randint(1, 5),
            "classifier__subsample": uniform(0.7, 0.3),
            "classifier__colsample_bytree": uniform(0.7, 0.3),
            "classifier__reg_alpha": loguniform(1e-3, 2.0),
            "classifier__reg_lambda": loguniform(0.5, 15.0),
        }
    raise ValueError(f"Unsupported model: {model_name}")


def tune_model(
    model_name: str,
    target: str,
    train_data: pd.DataFrame,
    *,
    random_state: int,
    n_iter: int,
    cv_splits: int = 2,
    max_tuning_groups: int | None = None,
    verbose: int = 1,
) -> TuningOutcome:
    if model_name == "logistic_regression":
        preprocessor = build_logistic_preprocessor(target)
        classifier = LogisticRegression(
            max_iter=4000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=random_state,
        )
    elif model_name == "random_forest":
        preprocessor = build_dense_tree_preprocessor(target)
        classifier = RandomForestClassifier(
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=random_state,
        )
    elif model_name == "xgboost":
        preprocessor = build_dense_tree_preprocessor(target)
        classifier = EncodedXGBClassifier(random_state=random_state)
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    tuning_data = train_data
    if max_tuning_groups is not None:
        unique_groups = np.array(sorted(train_data["Problem_Number"].unique()))
        if len(unique_groups) > max_tuning_groups:
            rng = np.random.default_rng(random_state)
            selected_groups = set(
                rng.choice(
                    unique_groups,
                    size=max_tuning_groups,
                    replace=False,
                ).tolist()
            )
            tuning_data = train_data[
                train_data["Problem_Number"].isin(selected_groups)
            ].reset_index(drop=True)

    features = list(target_features(target)) + list(NUMERIC_FEATURES)
    transformed_tuning = preprocessor.fit_transform(tuning_data[features])
    distributions = {
        key.removeprefix("classifier__"): value
        for key, value in parameter_distributions(model_name).items()
    }
    search = RandomizedSearchCV(
        classifier,
        param_distributions=distributions,
        n_iter=n_iter,
        scoring="f1_macro",
        n_jobs=-1 if model_name == "logistic_regression" else 1,
        cv=GroupKFold(n_splits=cv_splits),
        random_state=random_state,
        refit=True,
        verbose=verbose,
        error_score="raise",
    )
    search.fit(
        transformed_tuning,
        tuning_data[target],
        groups=tuning_data["Problem_Number"],
    )

    final_preprocessor = (
        build_logistic_preprocessor(target)
        if model_name == "logistic_regression"
        else build_dense_tree_preprocessor(target)
    )
    transformed_full_train = final_preprocessor.fit_transform(train_data[features])
    final_classifier = clone(classifier).set_params(**search.best_params_)
    final_classifier.fit(transformed_full_train, train_data[target])
    return TuningOutcome(
        best_estimator_=FittedFeatureClassifier(
            preprocessor=final_preprocessor,
            classifier=final_classifier,
        ),
        best_score_=search.best_score_,
        best_params_=search.best_params_,
    )


def sequential_optimized_predict(
    models: dict[str, object], data: pd.DataFrame
) -> pd.DataFrame:
    predictions = data[["Problem_Number", "Sentence", "Word", "POS"]].copy()
    for feature in NUMERIC_FEATURES:
        predictions[feature] = data[feature].to_numpy()
    predictions["Tag"] = models["Tag"].predict(
        predictions[list(target_features("Tag")) + list(NUMERIC_FEATURES)]
    )
    predictions["Class_Related"] = models["Class_Related"].predict(
        predictions[list(target_features("Class_Related")) + list(NUMERIC_FEATURES)]
    )
    predictions["Class_R"] = models["Class_R"].predict(
        predictions[list(target_features("Class_R")) + list(NUMERIC_FEATURES)]
    )
    return predictions


def run_optimized_model(
    model_name: str,
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    *,
    config: ExperimentConfig,
    output_root: Path,
    n_iter: int,
    save_models: bool = True,
    cv_splits: int = 2,
    max_tuning_groups: int | None = 35,
    resume: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    models: dict[str, object] = {}
    tuning_rows: list[dict[str, object]] = []
    output_dir = output_root / model_name
    output_dir.mkdir(parents=True, exist_ok=True)

    for target in ("Tag", "Class_Related", "Class_R"):
        checkpoint_path = output_dir / f"{target.lower()}_optimized.joblib"
        tuning_path = output_dir / f"{target.lower()}_tuning.json"
        if resume and checkpoint_path.exists() and tuning_path.exists():
            models[target] = joblib.load(checkpoint_path)
            tuning_rows.append(json.loads(tuning_path.read_text(encoding="utf-8")))
            print(f"Skipping completed checkpoint: {model_name} / {target}")
            continue

        started = time.perf_counter()
        search = tune_model(
            model_name,
            target,
            train_data,
            random_state=config.random_state,
            n_iter=n_iter,
            cv_splits=cv_splits,
            max_tuning_groups=max_tuning_groups,
        )
        models[target] = search.best_estimator_
        tuning_row = {
            "model": model_name,
            "target": target,
            "best_cv_f1_macro": search.best_score_,
            "training_seconds": time.perf_counter() - started,
            "best_params": json.dumps(search.best_params_, sort_keys=True),
            "cv_splits": cv_splits,
            "max_tuning_groups": max_tuning_groups,
        }
        tuning_rows.append(tuning_row)
        joblib.dump(models[target], checkpoint_path)
        tuning_path.write_text(
            json.dumps(tuning_row, indent=2), encoding="utf-8"
        )
        print(f"Saved checkpoint: {checkpoint_path}")

    predictions = sequential_optimized_predict(models, test_data)
    aggregate, per_problem = evaluate_predictions(
        test_data,
        predictions,
        model_name=model_name,
        protocol="optimized_grouped_holdout",
    )
    aggregate.to_csv(output_dir / "aggregate_metrics.csv", index=False)
    per_problem.to_csv(output_dir / "per_problem_metrics.csv", index=False)
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    pd.DataFrame(tuning_rows).to_csv(output_dir / "tuning_results.csv", index=False)
    if not save_models:
        for target in ("Tag", "Class_Related", "Class_R"):
            checkpoint_path = output_dir / f"{target.lower()}_optimized.joblib"
            checkpoint_path.unlink(missing_ok=True)
    return aggregate, pd.DataFrame(tuning_rows)


def run_source_svm_grouped_baseline(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    *,
    config: ExperimentConfig,
    output_root: Path,
) -> pd.DataFrame:
    models: dict[str, object] = {}
    for target in ("Tag", "Class_Related", "Class_R"):
        model = Pipeline(
            [
                (
                    "preprocessor",
                    build_preprocessor(
                        extra_features(target),
                        sentence_svd_components=config.sentence_svd_components,
                    ),
                ),
                ("classifier", SVC(kernel="linear", C=10)),
            ]
        )
        model.fit(train_data[list(target_features(target))], train_data[target])
        models[target] = model

    predictions = sequential_optimized_predict(models, test_data)
    aggregate, per_problem = evaluate_predictions(
        test_data,
        predictions,
        model_name="source_svm",
        protocol="optimized_grouped_holdout",
    )
    output_dir = output_root / "source_svm"
    output_dir.mkdir(parents=True, exist_ok=True)
    aggregate.to_csv(output_dir / "aggregate_metrics.csv", index=False)
    per_problem.to_csv(output_dir / "per_problem_metrics.csv", index=False)
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    return aggregate
