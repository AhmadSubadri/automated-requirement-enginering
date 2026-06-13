from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ExperimentConfig:
    train_csv: Path = PROJECT_ROOT / "data" / "raw" / "requirements.csv"
    external_test_csv: Path = PROJECT_ROOT / "data" / "raw" / "evaluation_12.csv"
    results_dir: Path = PROJECT_ROOT / "results"
    models_dir: Path = PROJECT_ROOT / "models"
    random_state: int = 42
    test_size: float = 0.20
    sentence_svd_components: int = 100
    remove_stopwords: bool = False


TARGETS = ("Tag", "Class_Related", "Class_R")
BASE_FEATURES = ("Sentence", "Word", "POS")
MODEL_NAMES = ("logistic_regression", "random_forest", "xgboost")

