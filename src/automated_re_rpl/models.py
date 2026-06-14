from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

from .features import build_preprocessor, extra_features


class EncodedXGBClassifier(ClassifierMixin, BaseEstimator):
    """Allow XGBoost to train on the repository's string target labels."""

    def __init__(
        self,
        *,
        n_estimators: int = 60,
        max_depth: int = 5,
        learning_rate: float = 0.1,
        min_child_weight: float = 1.0,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_alpha: float = 0.0,
        reg_lambda: float = 1.0,
        balance_classes: bool = True,
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.balance_classes = balance_classes
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X: Any, y: Any) -> "EncodedXGBClassifier":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise ImportError(
                "XGBoost is not installed. Run `pip install -e .[xgboost]`."
            ) from exc

        self.label_encoder_ = LabelEncoder()
        encoded_y = self.label_encoder_.fit_transform(np.asarray(y))
        self.classes_ = self.label_encoder_.classes_
        if len(self.classes_) < 2:
            raise ValueError("XGBoost requires at least two target classes.")

        model_params = dict(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            min_child_weight=self.min_child_weight,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
            tree_method="hist",
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        if len(self.classes_) == 2:
            model_params.update(
                objective="binary:logistic",
                eval_metric="logloss",
            )
        else:
            model_params.update(
                objective="multi:softprob",
                eval_metric="mlogloss",
                multi_strategy="multi_output_tree",
            )
        self.model_ = XGBClassifier(**model_params)
        sample_weight = (
            compute_sample_weight(class_weight="balanced", y=encoded_y)
            if self.balance_classes
            else None
        )
        self.model_.fit(X, encoded_y, sample_weight=sample_weight)
        return self

    def predict(self, X: Any) -> np.ndarray:
        predictions = self.model_.predict(X).astype(int)
        return self.label_encoder_.inverse_transform(predictions)


def build_classifier(model_name: str, *, random_state: int) -> BaseEstimator:
    if model_name == "logistic_regression":
        return LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=3000,
            random_state=random_state,
            solver="lbfgs",
        )
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=80,
            class_weight="balanced_subsample",
            max_features="sqrt",
            max_depth=30,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=random_state,
        )
    if model_name == "xgboost":
        return EncodedXGBClassifier(random_state=random_state)
    raise ValueError(f"Unsupported model: {model_name}")


def build_model_pipeline(
    model_name: str,
    target: str,
    *,
    random_state: int,
    sentence_svd_components: int,
) -> Pipeline:
    return Pipeline(
        [
            (
                "preprocessor",
                build_preprocessor(
                    extra_features(target),
                    sentence_svd_components=sentence_svd_components,
                ),
            ),
            ("classifier", build_classifier(model_name, random_state=random_state)),
        ]
    )
