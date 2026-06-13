from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


TAG_LABELS = ("Other", "Class", "Attribute")


@dataclass
class TransformerConfig:
    model_name: str = "distilbert-base-uncased"
    epochs: int = 3
    batch_size: int = 8
    learning_rate: float = 5e-5
    max_length: int = 256
    random_state: int = 42


def _require_transformer_dependencies():
    try:
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "Install transformer dependencies with `pip install -e .[transformer]`."
        ) from exc
    return torch, AutoModelForTokenClassification, AutoTokenizer


def build_sequences(token_data: pd.DataFrame) -> list[dict[str, object]]:
    sequences: list[dict[str, object]] = []
    grouped = token_data.groupby(["Problem_Number", "Sentence_Number"], sort=False)
    for (problem_number, sentence_number), group in grouped:
        sequences.append(
            {
                "problem_number": int(problem_number),
                "sentence_number": int(sentence_number),
                "words": group["Word"].tolist(),
                "labels": group["Tag"].tolist(),
            }
        )
    return sequences


class TokenDataset:
    def __init__(self, sequences, tokenizer, max_length: int):
        self.items = []
        label_to_id = {label: index for index, label in enumerate(TAG_LABELS)}
        for sequence in sequences:
            encoding = tokenizer(
                sequence["words"],
                is_split_into_words=True,
                truncation=True,
                max_length=max_length,
                padding="max_length",
                return_tensors="pt",
            )
            word_ids = encoding.word_ids(batch_index=0)
            labels: list[int] = []
            previous_word_id = None
            for word_id in word_ids:
                if word_id is None or word_id == previous_word_id:
                    labels.append(-100)
                else:
                    labels.append(label_to_id[sequence["labels"][word_id]])
                previous_word_id = word_id
            item = {key: value.squeeze(0) for key, value in encoding.items()}
            item["labels"] = __import__("torch").tensor(labels)
            self.items.append(item)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def train_distilbert_tag_model(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    output_dir: Path,
    *,
    config: TransformerConfig | None = None,
) -> dict[str, float]:
    """Fine-tune DistilBERT for Tag only; relation extraction remains future work."""
    config = config or TransformerConfig()
    torch, AutoModelForTokenClassification, AutoTokenizer = (
        _require_transformer_dependencies()
    )
    from torch.optim import AdamW
    from torch.utils.data import DataLoader
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    random.seed(config.random_state)
    np.random.seed(config.random_state)
    torch.manual_seed(config.random_state)

    tokenizer = AutoTokenizer.from_pretrained(config.model_name, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(
        config.model_name,
        num_labels=len(TAG_LABELS),
        id2label={index: label for index, label in enumerate(TAG_LABELS)},
        label2id={label: index for index, label in enumerate(TAG_LABELS)},
    )

    train_dataset = TokenDataset(
        build_sequences(train_data), tokenizer, config.max_length
    )
    test_dataset = TokenDataset(build_sequences(test_data), tokenizer, config.max_length)
    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True
    )
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = AdamW(model.parameters(), lr=config.learning_rate)

    model.train()
    for _ in range(config.epochs):
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad()
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()

    true_labels: list[int] = []
    predicted_labels: list[int] = []
    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            labels = batch["labels"]
            model_inputs = {
                key: value.to(device) for key, value in batch.items() if key != "labels"
            }
            predictions = model(**model_inputs).logits.argmax(dim=-1).cpu()
            mask = labels != -100
            true_labels.extend(labels[mask].tolist())
            predicted_labels.extend(predictions[mask].tolist())

    precision, recall, f1, _ = precision_recall_fscore_support(
        true_labels, predicted_labels, average="macro", zero_division=0
    )
    metrics = {
        "accuracy": accuracy_score(true_labels, predicted_labels),
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
        "device": str(device),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    return metrics

