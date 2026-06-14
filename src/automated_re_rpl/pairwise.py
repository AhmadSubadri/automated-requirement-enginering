from __future__ import annotations

import json
import re
import time
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from nltk.stem import WordNetLemmatizer
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .data import ensure_nltk_resources
from .models import EncodedXGBClassifier


PAIR_NUMERIC_FEATURES = (
    "Left_Count",
    "Right_Count",
    "Token_Distance",
    "Same_Sentence",
    "Left_Length",
    "Right_Length",
)


def normalize_entity(value: str, lemmatizer: WordNetLemmatizer) -> str:
    words = re.findall(r"[A-Za-z0-9_-]+", str(value).lower())
    return " ".join(lemmatizer.lemmatize(word, pos="n") for word in words)


def parse_classes(value: str, lemmatizer: WordNetLemmatizer) -> list[str]:
    return list(
        dict.fromkeys(
            normalize_entity(item.strip(), lemmatizer)
            for item in str(value).split(",")
            if item.strip()
        )
    )


def parse_attribute_mapping(
    value: str, lemmatizer: WordNetLemmatizer
) -> dict[str, list[str]]:
    mapping: dict[str, list[str]] = {}
    for class_name, attributes in re.findall(
        r"(?:^|,\s*)([^,\[\]]+?)\s*\[([^\]]+)\]", str(value)
    ):
        normalized_class = normalize_entity(class_name, lemmatizer)
        mapping.setdefault(normalized_class, [])
        for attribute in attributes.split(","):
            normalized_attribute = normalize_entity(attribute, lemmatizer)
            if normalized_attribute and normalized_attribute not in mapping[normalized_class]:
                mapping[normalized_class].append(normalized_attribute)
    return mapping


def parse_class_relationships(
    value: str, lemmatizer: WordNetLemmatizer
) -> set[tuple[str, str]]:
    relationships: set[tuple[str, str]] = set()
    for raw_relationship in str(value).split(","):
        parts = re.split(r"\s+and\s+", raw_relationship.strip(), maxsplit=1)
        if len(parts) != 2:
            continue
        left = normalize_entity(parts[0], lemmatizer)
        right = normalize_entity(parts[1], lemmatizer)
        if left and right and left != right:
            relationships.add(tuple(sorted((left, right))))
    return relationships


_POSITION_LEMMATIZER = WordNetLemmatizer()


@lru_cache(maxsize=512)
def _normalized_text_tokens(text: str) -> tuple[str, ...]:
    return tuple(
        _POSITION_LEMMATIZER.lemmatize(token, pos="n")
        for token in re.findall(r"[A-Za-z0-9_-]+", text.lower())
    )


def _entity_positions(text: str, entity: str) -> list[int]:
    text_tokens = _normalized_text_tokens(text)
    entity_tokens = tuple(entity.split())
    if not entity_tokens:
        return []
    size = len(entity_tokens)
    return [
        index
        for index in range(len(text_tokens) - size + 1)
        if text_tokens[index : index + size] == entity_tokens
    ]


def _local_pair_context(text: str, left: str, right: str) -> str:
    tokens = _normalized_text_tokens(text)
    left_positions = _entity_positions(text, left)
    right_positions = _entity_positions(text, right)
    if not left_positions or not right_positions:
        return f"{left} {right}"

    left_position, right_position = min(
        (
            (left_position, right_position)
            for left_position in left_positions
            for right_position in right_positions
        ),
        key=lambda positions: abs(positions[0] - positions[1]),
    )
    start = max(0, min(left_position, right_position) - 8)
    end = min(
        len(tokens),
        max(left_position + len(left.split()), right_position + len(right.split()))
        + 9,
    )
    return " ".join(tokens[start:end])


def _pair_features(problem: str, left: str, right: str) -> dict[str, object]:
    left_positions = _entity_positions(problem, left)
    right_positions = _entity_positions(problem, right)
    distances = [
        abs(left_position - right_position)
        for left_position in left_positions
        for right_position in right_positions
    ]
    sentence_membership: dict[str, set[int]] = {left: set(), right: set()}
    sentences = re.split(r"(?<=[.!?])\s+", problem)
    for sentence_index, sentence in enumerate(sentences):
        if _entity_positions(sentence, left):
            sentence_membership[left].add(sentence_index)
        if _entity_positions(sentence, right):
            sentence_membership[right].add(sentence_index)
    same_sentence = bool(sentence_membership[left] & sentence_membership[right])
    return {
        "Pair_Text": f"{left} [SEP] {right}",
        "Local_Context": _local_pair_context(problem, left, right),
        "Context": problem.lower(),
        "Left": left,
        "Right": right,
        "Left_Count": float(len(left_positions)),
        "Right_Count": float(len(right_positions)),
        "Token_Distance": float(min(distances)) if distances else 999.0,
        "Same_Sentence": float(same_sentence),
        "Left_Length": float(len(left.split())),
        "Right_Length": float(len(right.split())),
    }


def build_pairwise_datasets(
    requirements: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build gold-candidate binary datasets for both relation tasks."""
    ensure_nltk_resources()
    lemmatizer = WordNetLemmatizer()
    attribute_rows: list[dict[str, object]] = []
    class_rows: list[dict[str, object]] = []
    audit_rows: list[dict[str, object]] = []

    for problem_index, requirement in requirements.reset_index(drop=True).iterrows():
        problem_number = problem_index + 1
        problem = str(requirement["Problem"])
        classes = parse_classes(requirement["Class"], lemmatizer)
        attribute_mapping = parse_attribute_mapping(
            requirement["Atributes"], lemmatizer
        )
        attributes = list(
            dict.fromkeys(
                attribute
                for values in attribute_mapping.values()
                for attribute in values
            )
        )
        positive_attribute_pairs = {
            (class_name, attribute)
            for class_name, values in attribute_mapping.items()
            for attribute in values
        }
        positive_class_pairs = parse_class_relationships(
            requirement["Relationship"], lemmatizer
        )
        available_class_pairs = set(combinations(sorted(classes), 2))

        for class_name in classes:
            for attribute in attributes:
                attribute_rows.append(
                    {
                        "Problem_Number": problem_number,
                        "Task": "Class_Attribute",
                        "Label": int(
                            (class_name, attribute) in positive_attribute_pairs
                        ),
                        **_pair_features(problem, class_name, attribute),
                    }
                )

        for left_class, right_class in sorted(available_class_pairs):
            class_rows.append(
                {
                    "Problem_Number": problem_number,
                    "Task": "Class_Class",
                    "Label": int(
                        (left_class, right_class) in positive_class_pairs
                    ),
                    **_pair_features(problem, left_class, right_class),
                }
            )

        covered_relationships = positive_class_pairs & available_class_pairs
        audit_rows.append(
            {
                "Problem_Number": problem_number,
                "Class_Count": len(classes),
                "Attribute_Count": len(attributes),
                "Class_Attribute_Candidates": len(classes) * len(attributes),
                "Class_Attribute_Positives": len(positive_attribute_pairs),
                "Class_Class_Candidates": len(available_class_pairs),
                "Annotated_Class_Relationships": len(positive_class_pairs),
                "Covered_Class_Relationships": len(covered_relationships),
                "Uncovered_Class_Relationships": len(
                    positive_class_pairs - available_class_pairs
                ),
            }
        )

    return (
        pd.DataFrame(attribute_rows),
        pd.DataFrame(class_rows),
        pd.DataFrame(audit_rows),
    )


def pairwise_grouped_split(
    data: pd.DataFrame, test_problem_numbers: set[int]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    test_mask = data["Problem_Number"].isin(test_problem_numbers)
    return (
        data.loc[~test_mask].reset_index(drop=True),
        data.loc[test_mask].reset_index(drop=True),
    )


def build_sparse_pair_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "pair_word",
                TfidfVectorizer(ngram_range=(1, 3), sublinear_tf=True),
                "Pair_Text",
            ),
            (
                "pair_char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    min_df=2,
                    sublinear_tf=True,
                ),
                "Pair_Text",
            ),
            (
                "local_context",
                TfidfVectorizer(
                    ngram_range=(1, 3),
                    min_df=2,
                    max_features=12000,
                    sublinear_tf=True,
                ),
                "Local_Context",
            ),
            (
                "context",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=12000,
                    sublinear_tf=True,
                ),
                "Context",
            ),
            (
                "numeric",
                StandardScaler(with_mean=False),
                list(PAIR_NUMERIC_FEATURES),
            ),
        ],
        remainder="drop",
    )


def build_dense_pair_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "pair_svd",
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
                                n_components=32,
                                n_iter=3,
                                random_state=42,
                            ),
                        ),
                    ]
                ),
                "Pair_Text",
            ),
            (
                "local_context_svd",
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
                                n_components=48,
                                n_iter=3,
                                random_state=42,
                            ),
                        ),
                    ]
                ),
                "Local_Context",
            ),
            ("numeric", "passthrough", list(PAIR_NUMERIC_FEATURES)),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )


def _classifier(model_name: str, random_state: int):
    if model_name == "source_svm":
        return SVC(kernel="linear", C=10, class_weight="balanced")
    if model_name == "logistic_regression":
        return LogisticRegression(
            C=1.0,
            max_iter=3000,
            class_weight="balanced",
            random_state=random_state,
        )
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_leaf=2,
            max_features=1.0,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=random_state,
        )
    if model_name == "xgboost":
        return EncodedXGBClassifier(
            n_estimators=60,
            max_depth=4,
            learning_rate=0.08,
            min_child_weight=2,
            random_state=random_state,
        )
    raise ValueError(f"Unsupported model: {model_name}")


def train_pairwise_model(
    model_name: str,
    train_data: pd.DataFrame,
    *,
    random_state: int = 42,
):
    preprocessor = (
        build_sparse_pair_preprocessor()
        if model_name in {"source_svm", "logistic_regression"}
        else build_dense_pair_preprocessor()
    )
    model = Pipeline(
        [("preprocessor", preprocessor), ("classifier", _classifier(model_name, random_state))]
    )
    model.fit(train_data, train_data["Label"])
    return model


def pairwise_metrics(
    truth: pd.Series, predictions: np.ndarray
) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(truth, predictions),
        "precision_positive": precision_score(
            truth, predictions, pos_label=1, zero_division=0
        ),
        "recall_positive": recall_score(
            truth, predictions, pos_label=1, zero_division=0
        ),
        "f1_positive": f1_score(truth, predictions, pos_label=1, zero_division=0),
        "f1_macro": f1_score(truth, predictions, average="macro", zero_division=0),
    }


def run_pairwise_experiment(
    model_name: str,
    task_name: str,
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    output_root: Path,
    *,
    random_state: int = 42,
    resume: bool = True,
) -> pd.DataFrame:
    output_dir = output_root / model_name / task_name
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.joblib"
    metrics_path = output_dir / "metrics.json"
    predictions_path = output_dir / "predictions.csv"

    if resume and model_path.exists() and metrics_path.exists():
        model = joblib.load(model_path)
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    else:
        started = time.perf_counter()
        model = train_pairwise_model(
            model_name, train_data, random_state=random_state
        )
        predictions = model.predict(test_data)
        metrics = {
            "model": model_name,
            "task": task_name,
            "train_pairs": len(train_data),
            "test_pairs": len(test_data),
            "train_positive_ratio": float(train_data["Label"].mean()),
            "test_positive_ratio": float(test_data["Label"].mean()),
            "training_seconds": time.perf_counter() - started,
            **pairwise_metrics(test_data["Label"], predictions),
        }
        joblib.dump(model, model_path)
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        prediction_frame = test_data[
            ["Problem_Number", "Left", "Right", "Label"]
        ].copy()
        prediction_frame["Prediction"] = predictions
        prediction_frame.to_csv(predictions_path, index=False)

    return pd.DataFrame([metrics])
