from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def build_preprocessor(
    extra_categorical_features: tuple[str, ...] = (),
    *,
    sentence_svd_components: int = 100,
) -> ColumnTransformer:
    transformers: list[tuple[str, object, object]] = [
        (
            "word_tfidf",
            TfidfVectorizer(ngram_range=(1, 2)),
            "Word",
        ),
        (
            "sentence_tfidf",
            Pipeline(
                [
                    ("tfidf", TfidfVectorizer()),
                    (
                        "svd",
                        TruncatedSVD(
                            n_components=sentence_svd_components,
                            random_state=42,
                        ),
                    ),
                ]
            ),
            "Sentence",
        ),
        (
            "pos_onehot",
            OneHotEncoder(handle_unknown="ignore"),
            ["POS"],
        ),
    ]

    for feature in extra_categorical_features:
        transformers.append(
            (
                f"{feature.lower()}_onehot",
                OneHotEncoder(handle_unknown="ignore"),
                [feature],
            )
        )

    return ColumnTransformer(transformers=transformers, remainder="drop")


def target_features(target: str) -> tuple[str, ...]:
    if target == "Tag":
        return ("Sentence", "Word", "POS")
    if target == "Class_Related":
        return ("Sentence", "Word", "POS", "Tag")
    if target == "Class_R":
        return ("Sentence", "Word", "POS", "Tag", "Class_Related")
    raise ValueError(f"Unknown target: {target}")


def extra_features(target: str) -> tuple[str, ...]:
    if target == "Tag":
        return ()
    if target == "Class_Related":
        return ("Tag",)
    if target == "Class_R":
        return ("Tag", "Class_Related")
    raise ValueError(f"Unknown target: {target}")

