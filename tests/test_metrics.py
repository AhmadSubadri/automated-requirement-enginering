import numpy as np
import pandas as pd

from automated_re_rpl.evaluation import classification_metrics


def test_metrics_include_non_other_score():
    truth = pd.Series(["Other", "Class", "Attribute", "Other"])
    prediction = np.array(["Other", "Class", "Other", "Other"])
    metrics = classification_metrics(truth, prediction)
    assert metrics["accuracy"] == 0.75
    assert 0.0 <= metrics["f1_non_other"] <= 1.0

