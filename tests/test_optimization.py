import pandas as pd

from automated_re_rpl.optimization import NUMERIC_FEATURES, add_engineered_features


def test_add_engineered_features():
    frame = pd.DataFrame(
        {
            "Problem_Number": [1, 1],
            "Sentence_Number": [1, 1],
            "Word": ["user", "logs-in"],
            "POS": ["NN", "VBZ"],
        }
    )
    result = add_engineered_features(frame)
    assert set(NUMERIC_FEATURES).issubset(result.columns)
    assert result["Token_Position"].tolist() == [0.0, 1.0]
    assert result["Has_Hyphen"].tolist() == [0.0, 1.0]
    assert result["Is_Noun"].tolist() == [1.0, 0.0]
    assert result["Is_Verb"].tolist() == [0.0, 1.0]

