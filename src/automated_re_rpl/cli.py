from __future__ import annotations

import argparse
import json

import pandas as pd

from .config import MODEL_NAMES, ExperimentConfig
from .data import audit_overlap, ensure_nltk_resources, load_requirements
from .experiment import run_experiment


PROTOCOLS = (
    "source_notebook_external",
    "paper_external",
    "external_no_overlap",
    "grouped_holdout",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="automated-re",
        description="Run controlled AutomatedRE model comparisons.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("download-nltk", help="Download required NLTK resources.")
    subparsers.add_parser("audit", help="Audit overlap between training and test data.")

    run_parser = subparsers.add_parser("run", help="Train and evaluate classifiers.")
    run_parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_NAMES,
        default=list(MODEL_NAMES),
    )
    run_parser.add_argument(
        "--protocols",
        nargs="+",
        choices=PROTOCOLS,
        default=["paper_external", "grouped_holdout"],
    )
    run_parser.add_argument("--remove-stopwords", action="store_true")
    run_parser.add_argument("--no-save-models", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = ExperimentConfig(
        remove_stopwords=getattr(args, "remove_stopwords", False)
    )

    if args.command == "download-nltk":
        ensure_nltk_resources(download=True)
        print("NLTK resources are ready.")
        return

    if args.command == "audit":
        train = load_requirements(config.train_csv)
        test = load_requirements(config.external_test_csv)
        overlap = audit_overlap(train, test)
        config.results_dir.mkdir(parents=True, exist_ok=True)
        output_path = config.results_dir / "dataset_overlap.csv"
        overlap.to_csv(output_path, index=False)
        print(overlap.to_string(index=False))
        print(f"\nExact overlaps: {int(overlap['exact_match'].sum())}/{len(overlap)}")
        print(f"Saved: {output_path}")
        return

    ensure_nltk_resources()
    completed: list[dict[str, str]] = []
    for protocol in args.protocols:
        for model_name in args.models:
            print(f"Running {model_name} with {protocol}...")
            outputs = run_experiment(
                model_name,
                protocol,
                config=config,
                save_models=not args.no_save_models,
            )
            completed.append(
                {"model": model_name, "protocol": protocol, **outputs}
            )
    print(json.dumps(completed, indent=2, default=str))


if __name__ == "__main__":
    main()
