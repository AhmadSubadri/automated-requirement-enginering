from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks"


def markdown(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": dedent(source).strip().splitlines(keepends=True),
    }


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": dedent(source).strip().splitlines(keepends=True),
    }


def write_notebook(name: str, cells: list[dict]) -> None:
    notebook = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"name": name, "provenance": []},
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.x"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
    (NOTEBOOK_DIR / name).write_text(
        json.dumps(notebook, indent=1, ensure_ascii=True), encoding="utf-8"
    )


CLASSICAL_CELLS = [
    markdown(
        """
        # Automated Requirements Engineering: Classical Model Comparison

        Notebook ini membandingkan **Logistic Regression**, **Random Forest**, dan
        **XGBoost** dengan fitur yang sama seperti paper: TF-IDF kata, TF-IDF kalimat
        + TruncatedSVD, serta one-hot POS.

        Tiga target diprediksi secara berantai:

        1. `Tag`: Class, Attribute, atau Other
        2. `Class_Related`: class pemilik attribute
        3. `Class_R`: hubungan antar-class

        Jalankan notebook dari atas ke bawah. Simpan seluruh folder
        `automated-re-rpl` di Google Drive agar source code, dataset, dan hasil tetap
        berada dalam satu proyek.
        """
    ),
    markdown(
        """
        ## 1. Runtime dan dependensi

        GPU tidak dibutuhkan oleh Logistic Regression dan Random Forest. XGBoost
        pada konfigurasi multi-class proyek ini memakai CPU secara default karena
        strategi vector-leaf lebih hemat untuk ratusan label hubungan.
        """
    ),
    code(
        """
        %pip install -q "xgboost>=2.0,<4" "nltk>=3.8,<4" "scikit-learn>=1.4,<2"
        """
    ),
    code(
        """
        from pathlib import Path
        import os
        import sys

        try:
            from google.colab import drive
            drive.mount('/content/drive')
        except ImportError:
            pass

        CANDIDATES = [
            Path('/content/drive/MyDrive/automated-re-rpl'),
            Path('/content/automated-re-rpl'),
            Path.cwd(),
        ]
        PROJECT_DIR = next(
            (path for path in CANDIDATES if (path / 'src' / 'automated_re_rpl').exists()),
            None,
        )
        if PROJECT_DIR is None:
            raise FileNotFoundError(
                'Folder automated-re-rpl tidak ditemukan. Upload folder ke '
                '/content/drive/MyDrive/automated-re-rpl atau ubah CANDIDATES.'
            )

        sys.path.insert(0, str(PROJECT_DIR / 'src'))
        os.chdir(PROJECT_DIR)
        print('PROJECT_DIR =', PROJECT_DIR)
        """
    ),
    code(
        """
        from automated_re_rpl.data import ensure_nltk_resources

        ensure_nltk_resources(download=True)
        # Colab currently uses NLTK 3.9+, which requires these split resources.
        print('NLTK resources ready.')
        """
    ),
    markdown(
        """
        ## 2. Audit dataset

        Paper memakai 105 requirement untuk pengembangan model dan 12 requirement
        DoMoBOT untuk comparative evaluation. Audit wajib dilakukan sebelum training
        karena data evaluasi tidak selalu independen dari data training.
        """
    ),
    code(
        """
        from IPython.display import display
        from automated_re_rpl.config import ExperimentConfig
        from automated_re_rpl.data import audit_overlap, load_requirements

        config = ExperimentConfig()
        train_requirements = load_requirements(config.train_csv)
        external_requirements = load_requirements(config.external_test_csv)
        overlap = audit_overlap(train_requirements, external_requirements)
        display(overlap)
        print(f"Exact overlap: {overlap['exact_match'].sum()}/{len(overlap)}")
        """
    ),
    code(
        """
        from automated_re_rpl.data import preprocess_requirements

        token_data = preprocess_requirements(train_requirements)
        print('Requirement training:', token_data['Problem_Number'].nunique())
        print('Token training:', len(token_data))
        display(token_data.head())
        display(token_data['Tag'].value_counts().to_frame('count'))
        """
    ),
    markdown(
        """
        ## 3. Protokol eksperimen

        - `paper_external`: training 105 requirement, testing 12 requirement. Ini
          paling dekat dengan comparative evaluation paper, tetapi 11 dari 12 test
          merupakan salinan data training.
        - `external_no_overlap`: 11 salinan dihapus dari training sebelum menguji 12
          requirement. Ini menunjukkan kemampuan generalisasi ke data eksternal.
        - `grouped_holdout`: split 80:20 berdasarkan requirement, bukan berdasarkan
          token. Tidak ada requirement yang muncul di kedua sisi split.

        Untuk laporan, tampilkan `paper_external` sebagai replikasi dan
        `grouped_holdout` sebagai evaluasi utama. `external_no_overlap` dapat menjadi
        analisis tambahan.
        """
    ),
    code(
        """
        MODELS = ['logistic_regression', 'random_forest', 'xgboost']
        PROTOCOLS = ['paper_external', 'grouped_holdout']
        SAVE_MODELS = False

        # Untuk uji cepat, gunakan satu model/protokol dahulu, misalnya:
        # MODELS = ['logistic_regression']
        # PROTOCOLS = ['grouped_holdout']
        """
    ),
    markdown(
        """
        ## 4. Training dan evaluasi

        Setiap kombinasi menyimpan `aggregate_metrics.csv`,
        `per_problem_metrics.csv`, `predictions.csv`, dan `metadata.json` dalam
        folder `results`. XGBoost dapat memerlukan waktu lebih lama karena target
        hubungan memiliki ratusan kelas.
        """
    ),
    code(
        """
        import pandas as pd
        from automated_re_rpl.experiment import run_experiment

        output_files = []
        for protocol in PROTOCOLS:
            for model_name in MODELS:
                print(f'\\n=== {model_name} | {protocol} ===')
                outputs = run_experiment(
                    model_name,
                    protocol,
                    config=config,
                    save_models=SAVE_MODELS,
                )
                output_files.append({
                    'model': model_name,
                    'protocol': protocol,
                    **{key: str(value) for key, value in outputs.items()},
                })
        pd.DataFrame(output_files)
        """
    ),
    markdown("## 5. Tabel perbandingan hasil"),
    code(
        """
        metric_frames = []
        for item in output_files:
            metric_frames.append(pd.read_csv(item['aggregate']))

        comparison = pd.concat(metric_frames, ignore_index=True)
        columns = [
            'protocol', 'model', 'target', 'accuracy', 'precision_macro',
            'recall_macro', 'f1_macro', 'f1_weighted', 'f1_non_other'
        ]
        display(comparison[columns].sort_values(['protocol', 'target', 'f1_macro'], ascending=[True, True, False]))

        comparison.to_csv(config.results_dir / 'all_model_comparison.csv', index=False)
        """
    ),
    code(
        """
        f1_table = comparison.pivot_table(
            index=['protocol', 'model'],
            columns='target',
            values='f1_macro',
        ).reset_index()
        display(f1_table)
        """
    ),
    markdown(
        """
        ## 6. Baseline yang dilaporkan paper

        Nilai ini hanya referensi publikasi. Perbandingan utama harus menggunakan
        protokol, preprocessing, dan definisi averaging yang sama. Karena repository
        paper tidak sepenuhnya konsisten dengan metodologi tertulis, jelaskan
        perbedaan tersebut dalam laporan.
        """
    ),
    code(
        """
        paper_baseline = pd.DataFrame([
            {'target': 'Tag', 'paper_model': 'SVM', 'precision': 0.85, 'recall': 0.82, 'f1': 0.83, 'accuracy': 0.92},
            {'target': 'Class_Related', 'paper_model': 'SVM', 'precision': 0.97, 'recall': 0.66, 'f1': 0.65, 'accuracy': 0.94},
            {'target': 'Class_R', 'paper_model': 'SVM', 'precision': 0.98, 'recall': 0.97, 'f1': 0.97, 'accuracy': 0.97},
        ])
        display(paper_baseline)
        """
    ),
    markdown(
        """
        ## 7. Ekspor hasil

        Jalankan sel berikut jika ingin mengunduh seluruh hasil sebagai ZIP.
        """
    ),
    code(
        """
        import shutil

        archive = shutil.make_archive('/content/automated_re_results', 'zip', config.results_dir)
        print('Archive:', archive)

        try:
            from google.colab import files
            files.download(archive)
        except ImportError:
            pass
        """
    ),
]


TRANSFORMER_CELLS = [
    markdown(
        """
        # DistilBERT Additional Experiment

        Notebook ini adalah eksperimen tambahan, bukan pengganti perbandingan
        terkontrol model klasik. DistilBERT mengganti representasi TF-IDF dengan
        contextual embedding dan saat ini diterapkan pada target `Tag` saja:
        `Class`, `Attribute`, dan `Other`.

        Aktifkan **GPU runtime** di Colab melalui Runtime > Change runtime type > T4 GPU.
        """
    ),
    code(
        """
        %pip install -q "transformers>=4.40,<6" "torch>=2.1" "nltk>=3.8,<4" "scikit-learn>=1.4,<2"
        """
    ),
    code(
        """
        from pathlib import Path
        import os
        import sys

        from google.colab import drive
        drive.mount('/content/drive')

        CANDIDATES = [
            Path('/content/drive/MyDrive/automated-re-rpl'),
            Path('/content/automated-re-rpl'),
        ]
        PROJECT_DIR = next(
            (path for path in CANDIDATES if (path / 'src' / 'automated_re_rpl').exists()),
            None,
        )
        if PROJECT_DIR is None:
            raise FileNotFoundError('Folder automated-re-rpl tidak ditemukan di Google Drive.')

        sys.path.insert(0, str(PROJECT_DIR / 'src'))
        os.chdir(PROJECT_DIR)
        print('PROJECT_DIR =', PROJECT_DIR)
        """
    ),
    code(
        """
        import torch
        from automated_re_rpl.data import ensure_nltk_resources

        ensure_nltk_resources(download=True)
        # Colab currently uses NLTK 3.9+, which requires split tokenizer/tagger data.
        print('CUDA available:', torch.cuda.is_available())
        if torch.cuda.is_available():
            print('GPU:', torch.cuda.get_device_name(0))
        """
    ),
    markdown("## Dataset dan grouped split"),
    code(
        """
        from automated_re_rpl.config import ExperimentConfig
        from automated_re_rpl.data import load_requirements, preprocess_requirements
        from automated_re_rpl.experiment import grouped_train_test_split

        config = ExperimentConfig()
        requirements = load_requirements(config.train_csv)
        token_data = preprocess_requirements(requirements)
        train_data, test_data = grouped_train_test_split(
            token_data,
            test_size=config.test_size,
            random_state=config.random_state,
        )
        print('Train requirements:', train_data['Problem_Number'].nunique())
        print('Test requirements:', test_data['Problem_Number'].nunique())
        print('Train tokens:', len(train_data), '| Test tokens:', len(test_data))
        """
    ),
    markdown("## Fine-tuning DistilBERT untuk Tag"),
    code(
        """
        from automated_re_rpl.transformer import TransformerConfig, train_distilbert_tag_model

        transformer_config = TransformerConfig(
            model_name='distilbert-base-uncased',
            epochs=3,
            batch_size=8,
            learning_rate=5e-5,
            max_length=256,
            random_state=42,
        )

        metrics = train_distilbert_tag_model(
            train_data,
            test_data,
            config.results_dir / 'grouped_holdout' / 'distilbert' / 'tag_model',
            config=transformer_config,
        )
        metrics
        """
    ),
    markdown(
        """
        ## Interpretasi

        Bandingkan `f1_macro` DistilBERT hanya dengan target `Tag` dari model klasik.
        Jangan membandingkannya langsung dengan `Class_Related` atau `Class_R`, karena
        notebook ini belum memodelkan relation extraction. DistilBERT juga bukan
        eksperimen *classifier-only*: tokenizer dan representasi teks ikut berubah.
        """
    ),
]


if __name__ == "__main__":
    write_notebook("01_classical_models_colab.ipynb", CLASSICAL_CELLS)
    write_notebook("02_distilbert_colab.ipynb", TRANSFORMER_CELLS)
    print(f"Generated notebooks in {NOTEBOOK_DIR}")
