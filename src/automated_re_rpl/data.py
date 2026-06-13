from __future__ import annotations

import re
import string
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

import nltk
import pandas as pd
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer


NLTK_RESOURCES = {
    "tokenizers/punkt": "punkt",
    "taggers/averaged_perceptron_tagger": "averaged_perceptron_tagger",
    "corpora/wordnet": "wordnet",
    "corpora/omw-1.4": "omw-1.4",
    "corpora/stopwords": "stopwords",
}

NLTK_39_RESOURCES = {
    "tokenizers/punkt_tab": "punkt_tab",
    "taggers/averaged_perceptron_tagger_eng": "averaged_perceptron_tagger_eng",
}


def ensure_nltk_resources(download: bool = False) -> None:
    missing: list[str] = []
    resources = dict(NLTK_RESOURCES)
    if _nltk_version() >= (3, 9):
        resources.update(NLTK_39_RESOURCES)

    for resource_path, package in resources.items():
        candidates = (resource_path, f"{resource_path}.zip")
        if not any(_nltk_resource_exists(candidate) for candidate in candidates):
            missing.append(package)

    if missing and download:
        for package in missing:
            nltk.download(package, quiet=True)
        return ensure_nltk_resources(download=False)

    if missing:
        joined = ", ".join(missing)
        raise RuntimeError(
            f"Missing NLTK resources: {joined}. Run `automated-re download-nltk`."
        )


def _nltk_version() -> tuple[int, int]:
    match = re.match(r"(\d+)\.(\d+)", nltk.__version__)
    return (int(match.group(1)), int(match.group(2))) if match else (0, 0)


def _nltk_resource_exists(resource_path: str) -> bool:
    try:
        nltk.data.find(resource_path)
        return True
    except (LookupError, OSError):
        return False


def normalize_text(value: str) -> str:
    return " ".join(str(value).lower().split())


def load_requirements(path: Path | str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"Problem", "Class", "Atributes", "Relationship"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    return frame


def get_wordnet_pos(treebank_tag: str) -> str:
    if treebank_tag.startswith("J"):
        return wordnet.ADJ
    if treebank_tag.startswith("V"):
        return wordnet.VERB
    if treebank_tag.startswith("N"):
        return wordnet.NOUN
    if treebank_tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


def extract_class_attribute_mapping(
    attribute_string: str, lemmatizer: WordNetLemmatizer
) -> dict[str, list[str]]:
    mapping: dict[str, list[str]] = {}
    groups = re.findall(r"(\w+)\s*\[([^\]]+)\]", str(attribute_string))
    for class_name, attributes in groups:
        class_label = lemmatizer.lemmatize(class_name.lower(), pos="n")
        mapping[class_label] = [
            lemmatizer.lemmatize(attribute.strip().lower(), pos="n")
            for attribute in attributes.split(",")
        ]
    return mapping


def parse_relationships(
    relationship_string: str, lemmatizer: WordNetLemmatizer
) -> list[tuple[str, str]]:
    relationships: list[tuple[str, str]] = []
    for raw_relationship in str(relationship_string).split(","):
        parts = [part.strip() for part in re.split(r"\s+and\s+", raw_relationship, maxsplit=1)]
        if len(parts) != 2:
            continue
        relationships.append(
            tuple(
                lemmatizer.lemmatize(class_name.lower(), pos="n")
                for class_name in parts
            )
        )
    return relationships


def preprocess_requirements(
    requirements: pd.DataFrame,
    *,
    remove_stopwords: bool = False,
) -> pd.DataFrame:
    """Reproduce the token-level labeling strategy used by the source notebook."""
    ensure_nltk_resources()
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words("english")) if remove_stopwords else set()
    rows: list[dict[str, object]] = []
    global_sentence_number = 0

    for row_index, requirement in requirements.reset_index(drop=True).iterrows():
        problem_number = row_index + 1
        problem_text = str(requirement["Problem"])
        class_mapping = extract_class_attribute_mapping(
            requirement["Atributes"], lemmatizer
        )
        relationships = parse_relationships(requirement["Relationship"], lemmatizer)
        classes = [
            lemmatizer.lemmatize(item.strip().lower(), pos="n")
            for item in str(requirement["Class"]).split(",")
        ]

        for sentence in nltk.sent_tokenize(problem_text):
            global_sentence_number += 1
            words = [
                word
                for word in nltk.word_tokenize(sentence)
                if word not in string.punctuation
            ]
            pos_tags = nltk.pos_tag(words)
            lemmas = [
                lemmatizer.lemmatize(word.lower(), pos=get_wordnet_pos(pos))
                for word, pos in pos_tags
            ]
            normalized_sentence = " ".join(lemmas)

            for lemma, (_, pos) in zip(lemmas, pos_tags):
                if lemma in stop_words:
                    continue

                tag = "Other"
                class_related = "Other"
                class_relationship = "Other"

                for class_name, attributes in class_mapping.items():
                    if lemma in attributes:
                        tag = "Attribute"
                        class_related = class_name
                        break

                if tag == "Other" and lemma in classes:
                    tag = "Class"
                    class_related = lemma
                    for left_class, right_class in relationships:
                        if lemma == left_class:
                            class_relationship = right_class
                            break
                        if lemma == right_class:
                            class_relationship = left_class
                            break

                rows.append(
                    {
                        "Problem_Number": problem_number,
                        "Sentence_Number": global_sentence_number,
                        "Problem": problem_text,
                        "Sentence": normalized_sentence,
                        "Word": lemma,
                        "POS": pos,
                        "Tag": tag,
                        "Class_Related": class_related,
                        "Class_R": class_relationship,
                    }
                )

    return pd.DataFrame(rows)


@dataclass(frozen=True)
class OverlapMatch:
    test_problem: int
    train_problem: int
    similarity: float
    exact_match: bool


def audit_overlap(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    matches: list[OverlapMatch] = []
    normalized_train = [normalize_text(value) for value in train["Problem"]]

    for test_index, problem in enumerate(test["Problem"]):
        normalized_test = normalize_text(problem)
        similarities = [
            SequenceMatcher(None, normalized_test, candidate).ratio()
            for candidate in normalized_train
        ]
        best_index = max(range(len(similarities)), key=similarities.__getitem__)
        matches.append(
            OverlapMatch(
                test_problem=test_index + 1,
                train_problem=best_index + 1,
                similarity=similarities[best_index],
                exact_match=normalized_test == normalized_train[best_index],
            )
        )

    return pd.DataFrame([match.__dict__ for match in matches])
