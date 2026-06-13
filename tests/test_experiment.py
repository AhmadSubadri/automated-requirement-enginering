import pandas as pd

from automated_re_rpl.experiment import grouped_train_test_split, remove_external_overlap


def test_grouped_split_keeps_requirements_separate():
    frame = pd.DataFrame(
        {
            "Problem_Number": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
            "Word": list("abcdefghij"),
        }
    )
    train, test = grouped_train_test_split(frame, test_size=0.4, random_state=42)
    assert set(train["Problem_Number"]).isdisjoint(set(test["Problem_Number"]))


def test_remove_external_overlap():
    train = pd.DataFrame({"Problem": ["Same text", "Different text"]})
    test = pd.DataFrame({"Problem": [" same   text "]})
    filtered = remove_external_overlap(train, test)
    assert filtered["Problem"].tolist() == ["Different text"]

