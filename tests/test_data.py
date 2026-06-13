import pandas as pd

from automated_re_rpl.data import (
    audit_overlap,
    extract_class_attribute_mapping,
    normalize_text,
    parse_relationships,
)
from nltk.stem import WordNetLemmatizer


def test_normalize_text():
    assert normalize_text("  A   USER Logs In ") == "a user logs in"


def test_annotation_parsers():
    lemmatizer = WordNetLemmatizer()
    mapping = extract_class_attribute_mapping(
        "User [Name, Email], Order [Status]", lemmatizer
    )
    relationships = parse_relationships("User and Order", lemmatizer)
    assert mapping == {"user": ["name", "email"], "order": ["status"]}
    assert relationships == [("user", "order")]


def test_overlap_audit_detects_exact_match():
    train = pd.DataFrame({"Problem": ["A user places an order."]})
    test = pd.DataFrame({"Problem": ["  A user places an order.  "]})
    result = audit_overlap(train, test)
    assert bool(result.loc[0, "exact_match"])
    assert result.loc[0, "similarity"] == 1.0

