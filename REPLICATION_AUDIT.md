# Replication Audit

## What Matches the Source Repository

- The same 105 training requirements and 12 external evaluation requirements.
- NLTK sentence/word tokenization, POS tagging, lowercase, and WordNet lemmatization.
- The same token labels: `Tag`, `Class_Related`, and `Class_R`.
- The processed training dataset contains 19,195 tokens, matching the notebook output.
- Word TF-IDF with `(1, 2)` n-grams.
- Sentence TF-IDF followed by TruncatedSVD with 100 components.
- One-hot POS, predicted Tag, and predicted Class_Related features.
- Sequential inference from Tag to Class_Related to Class_R.

## Differences in the First Experiment Run

- `paper_external` trained on all 19,195 tokens. The source notebook trains on 95%
  after a token-level `train_test_split(test_size=0.05, random_state=42)`.
- The first run used `zero_division=0`; the prediction notebook uses
  `zero_division=1` for per-requirement classification reports.
- The first run reports aggregate metrics across all external tokens in addition to
  per-requirement metrics.
- The alternative classifiers use model-specific hyperparameters and balancing.
- TruncatedSVD is seeded for reproducibility, while the source notebook leaves its
  random state implicit.

Therefore, the completed `paper_external` results are a controlled project
experiment, but not a strict source-notebook replication.

## New Strict Protocol

Use `source_notebook_external` or run
`notebooks/03_source_notebook_replication_colab.ipynb`. It restores the 95:5 token
split and the source notebook's per-requirement `zero_division=1` evaluation.

## Paper vs Repository Conflict

The paper and repository do not define one identical protocol:

- The paper states an 80:20 split; the repository uses 95:5.
- The paper reports final SVM values of `C=1`, `C=10`, and `C=100` for the three
  targets; the repository uses `C=10` for all three.
- The paper says stop words are discarded; the repository computes a filtered frame
  but trains on the unfiltered frame.

No experiment can simultaneously be identical to both descriptions. Reports must
state whether they replicate the published method or the public implementation.

