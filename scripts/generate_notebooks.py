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


SOURCE_REPLICATION_CELLS = [
    markdown(
        """
        # Strict Source-Notebook Classifier Comparison

        Notebook ini mengikuti implementasi repository sumber sedekat mungkin:

        - preprocessing dan label token yang sama;
        - fitur TF-IDF Word, TF-IDF Sentence + SVD 100, dan one-hot POS;
        - split token `test_size=0.05, random_state=42` untuk training model;
        - inferensi berantai `Tag -> Class_Related -> Class_R`;
        - evaluasi per requirement dengan macro average dan `zero_division=1`.

        Perbedaan yang disengaja hanya classifier dan konfigurasi internalnya.
        Hasil ini disebut replikasi **notebook repository**, bukan replikasi persis
        metodologi paper, karena paper menulis split 80:20 dan hyperparameter SVM
        yang berbeda dari kode repository.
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
        from google.colab import drive

        drive.mount('/content/drive')
        PROJECT_DIR = Path('/content/drive/MyDrive/automated-re-rpl')
        if not (PROJECT_DIR / 'src' / 'automated_re_rpl').exists():
            raise FileNotFoundError(f'Project tidak ditemukan: {PROJECT_DIR}')
        sys.path.insert(0, str(PROJECT_DIR / 'src'))
        os.chdir(PROJECT_DIR)
        print('PROJECT_DIR =', PROJECT_DIR)
        """
    ),
    code(
        """
        from automated_re_rpl.data import ensure_nltk_resources
        ensure_nltk_resources(download=True)
        """
    ),
    code(
        """
        from automated_re_rpl.config import ExperimentConfig
        from automated_re_rpl.data import load_requirements, preprocess_requirements
        from automated_re_rpl.experiment import source_notebook_train_split

        config = ExperimentConfig()
        tokens = preprocess_requirements(load_requirements(config.train_csv))
        source_train, source_validation = source_notebook_train_split(
            tokens, random_state=config.random_state
        )
        print('All tokens:', len(tokens))
        print('Source training tokens:', len(source_train))
        print('Source validation tokens:', len(source_validation))
        """
    ),
    code(
        """
        import pandas as pd
        from automated_re_rpl.experiment import run_experiment

        MODELS = ['logistic_regression', 'random_forest', 'xgboost']
        outputs = []
        for model_name in MODELS:
            print(f'\\n=== {model_name} ===')
            paths = run_experiment(
                model_name,
                'source_notebook_external',
                config=config,
                save_models=False,
            )
            outputs.append({'model': model_name, **{k: str(v) for k, v in paths.items()}})
        pd.DataFrame(outputs)
        """
    ),
    markdown("## Aggregate metrics across all 12 requirements"),
    code(
        """
        aggregate = pd.concat(
            [pd.read_csv(item['aggregate']) for item in outputs], ignore_index=True
        )
        display(aggregate[[
            'model', 'target', 'accuracy', 'precision_macro',
            'recall_macro', 'f1_macro', 'f1_weighted'
        ]].sort_values(['target', 'f1_macro'], ascending=[True, False]))
        """
    ),
    markdown("## Per-requirement metrics matching the source evaluation style"),
    code(
        """
        per_problem = pd.concat(
            [pd.read_csv(item['per_problem']) for item in outputs], ignore_index=True
        )
        display(per_problem.sort_values(['model', 'problem_number', 'target']))
        per_problem.to_csv(
            config.results_dir / 'source_notebook_per_problem_comparison.csv',
            index=False,
        )
        """
    ),
]


OPTIMIZATION_CELLS = [
    markdown(
        """
        # Optimized Model-Specific Pipelines

        Versi ini dirancang untuk batas sesi Google Colab gratis. Jalankan **satu
        model per sesi**. Setiap target langsung disimpan sebagai checkpoint ke
        Google Drive, sehingga runtime yang terputus dapat dilanjutkan tanpa
        mengulang target yang sudah selesai.

        Prinsip validitas:

        - holdout dibagi berdasarkan requirement dan tidak dipakai untuk tuning;
        - hyperparameter dipilih dengan `GroupKFold` hanya pada training set;
        - macro F1 adalah metrik utama;
        - SVM baseline dilatih dan diuji pada split grouped yang sama;
        - hasil notebook 03 tetap menjadi eksperimen classifier-only yang terpisah.

        Optimasi model:

        - Logistic Regression: word + character TF-IDF, sentence bigrams, POS, dan
          fitur linguistik;
        - Random Forest: character/sentence TF-IDF yang direduksi menjadi dense SVD;
        - XGBoost: dense SVD, class-balanced sample weights, dan regularisasi yang
          dituning.
        """
    ),
    code(
        """
        %pip install -q "xgboost>=2.0,<4" "nltk>=3.8,<4" "scipy>=1.10,<2" "scikit-learn>=1.4,<2"
        """
    ),
    code(
        """
        from pathlib import Path
        import os
        import sys
        from google.colab import drive

        drive.mount('/content/drive')
        PROJECT_DIR = Path('/content/drive/MyDrive/automated-re-rpl')
        if not (PROJECT_DIR / 'src' / 'automated_re_rpl').exists():
            raise FileNotFoundError(f'Project tidak ditemukan: {PROJECT_DIR}')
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
        print('GPU available:', torch.cuda.is_available())
        print('Catatan: pipeline scikit-learn utama tetap berjalan pada CPU.')
        """
    ),
    markdown("## 1. Locked grouped holdout"),
    code(
        """
        from automated_re_rpl.config import ExperimentConfig
        from automated_re_rpl.data import load_requirements, preprocess_requirements
        from automated_re_rpl.experiment import grouped_train_test_split
        from automated_re_rpl.optimization import add_engineered_features

        config = ExperimentConfig()
        requirements = load_requirements(config.train_csv)
        tokens = add_engineered_features(preprocess_requirements(requirements))
        train_data, test_data = grouped_train_test_split(
            tokens,
            test_size=config.test_size,
            random_state=config.random_state,
        )
        print('Train requirements:', train_data['Problem_Number'].nunique())
        print('Test requirements:', test_data['Problem_Number'].nunique())
        print('Train tokens:', len(train_data), '| Test tokens:', len(test_data))
        assert set(train_data['Problem_Number']).isdisjoint(test_data['Problem_Number'])
        """
    ),
    markdown(
        """
        ## 2. Unseen-label audit

        `Class_Related` dan `Class_R` masih merupakan klasifikasi nama class secara
        tertutup. Label test yang tidak ada dalam training secara matematis tidak
        dapat diprediksi oleh model mana pun.
        """
    ),
    code(
        """
        import pandas as pd

        unseen_rows = []
        for target in ['Tag', 'Class_Related', 'Class_R']:
            unseen = set(test_data[target]) - set(train_data[target])
            meaningful = test_data[test_data[target] != 'Other']
            unseen_tokens = meaningful[meaningful[target].isin(unseen)]
            unseen_rows.append({
                'target': target,
                'unseen_labels': len(unseen),
                'meaningful_test_tokens': len(meaningful),
                'unseen_meaningful_tokens': len(unseen_tokens),
                'unseen_ratio': len(unseen_tokens) / max(1, len(meaningful)),
            })
        unseen_audit = pd.DataFrame(unseen_rows)
        display(unseen_audit)
        """
    ),
    markdown("## 3. SVM baseline on the same split"),
    code(
        """
        from automated_re_rpl.optimization import run_source_svm_grouped_baseline

        OUTPUT_ROOT = config.results_dir / 'optimized_grouped_holdout_free'
        svm_path = OUTPUT_ROOT / 'source_svm' / 'aggregate_metrics.csv'
        if svm_path.exists():
            print('Loading existing SVM baseline:', svm_path)
            svm_metrics = pd.read_csv(svm_path)
        else:
            svm_metrics = run_source_svm_grouped_baseline(
                train_data,
                test_data,
                config=config,
                output_root=OUTPUT_ROOT,
            )
        display(svm_metrics[['model', 'target', 'accuracy', 'f1_macro', 'f1_weighted']])
        """
    ),
    markdown(
        """
        ## 4. Pilih satu model untuk sesi ini

        Jalankan berurutan pada sesi terpisah: `logistic_regression`,
        `random_forest`, lalu `xgboost`. Jika sesi terputus, jalankan ulang model
        yang sama; checkpoint target yang telah selesai akan dilewati otomatis.
        """
    ),
    code(
        """
        MODEL_TO_RUN = 'logistic_regression'
        # Pilihan: logistic_regression, random_forest, xgboost

        FREE_COLAB_SETTINGS = {
            'logistic_regression': {'n_iter': 4, 'max_tuning_groups': 40},
            'random_forest': {'n_iter': 2, 'max_tuning_groups': 30},
            'xgboost': {'n_iter': 1, 'max_tuning_groups': 24},
        }
        FREE_COLAB_SETTINGS[MODEL_TO_RUN]
        """
    ),
    markdown("## 5. Tune dan evaluasi satu model"),
    code(
        """
        from automated_re_rpl.optimization import run_optimized_model

        settings = FREE_COLAB_SETTINGS[MODEL_TO_RUN]
        print(f'===== {MODEL_TO_RUN} =====')
        aggregate, tuning = run_optimized_model(
            MODEL_TO_RUN,
            train_data,
            test_data,
            config=config,
            output_root=OUTPUT_ROOT,
            n_iter=settings['n_iter'],
            save_models=True,
            cv_splits=2,
            max_tuning_groups=settings['max_tuning_groups'],
            resume=True,
        )
        display(tuning)
        display(aggregate)
        """
    ),
    markdown("## 6. Final comparison against SVM"),
    code(
        """
        metric_paths = sorted(OUTPUT_ROOT.glob('*/aggregate_metrics.csv'))
        comparison = pd.concat(
            [pd.read_csv(path) for path in metric_paths], ignore_index=True
        )
        comparison['rank'] = comparison.groupby('target')['f1_macro'].rank(
            method='min', ascending=False
        )
        display(
            comparison[[
                'target', 'rank', 'model', 'accuracy', 'precision_macro',
                'recall_macro', 'f1_macro', 'f1_weighted', 'f1_non_other'
            ]].sort_values(['target', 'rank'])
        )

        pivot = comparison.pivot_table(
            index='model', columns='target', values='f1_macro'
        ).reset_index()
        display(pivot)
        comparison.to_csv(OUTPUT_ROOT / 'optimized_comparison.csv', index=False)
        print('Completed model folders:', [path.parent.name for path in metric_paths])
        """
    ),
    markdown(
        """
        ## 7. Decision rule

        Sebuah model hanya dinyatakan lebih unggul pada target tertentu jika macro F1
        holdout-nya lebih tinggi daripada `source_svm` pada baris target yang sama.
        Accuracy tidak digunakan sebagai penentu utama karena label `Other` dominan.

        Tabel akhir akan lengkap setelah notebook dijalankan tiga kali dengan nilai
        `MODEL_TO_RUN` yang berbeda. Jangan menghapus checkpoint `.joblib` sampai
        ketiga model selesai.
        """
    ),
]


PAIRWISE_CELLS = [
    markdown(
        """
        # Pairwise Relation Classification

        Eksperimen ini memperbaiki formulasi target relasi. Model tidak lagi
        memprediksi nama class global. Sebaliknya, model menerima kandidat pasangan
        dari requirement baru dan memprediksi `Related` atau `Not Related`.

        Dua task:

        - `Class_Attribute`: apakah attribute dimiliki class kandidat?
        - `Class_Class`: apakah dua class kandidat memiliki relationship?

        Ini mengatasi unseen labels karena nama class baru menjadi input, bukan
        target. Evaluasi ini menggunakan **gold candidates** dari anotasi untuk
        mengisolasi kualitas relation classifier. Karena formulasi target berubah,
        hasilnya merupakan eksperimen pengembangan dan tidak boleh dibandingkan
        langsung dengan angka multiclass relasi paper.
        """
    ),
    code(
        """
        %pip install -q "xgboost>=2.0,<4" "nltk>=3.8,<4" "scipy>=1.10,<2" "scikit-learn==1.6.1"
        """
    ),
    code(
        """
        from pathlib import Path
        import os
        import sys
        from google.colab import drive

        drive.mount('/content/drive')
        PROJECT_DIR = Path('/content/drive/MyDrive/automated-re-rpl')
        if not (PROJECT_DIR / 'src' / 'automated_re_rpl').exists():
            raise FileNotFoundError(f'Project tidak ditemukan: {PROJECT_DIR}')
        sys.path.insert(0, str(PROJECT_DIR / 'src'))
        os.chdir(PROJECT_DIR)
        print('PROJECT_DIR =', PROJECT_DIR)
        """
    ),
    code(
        """
        from automated_re_rpl.data import ensure_nltk_resources
        ensure_nltk_resources(download=True)
        """
    ),
    markdown("## 1. Build pairwise datasets"),
    code(
        """
        import numpy as np
        import pandas as pd
        from sklearn.model_selection import GroupShuffleSplit

        from automated_re_rpl.config import ExperimentConfig
        from automated_re_rpl.data import load_requirements
        from automated_re_rpl.pairwise import (
            build_pairwise_datasets,
            pairwise_grouped_split,
        )

        config = ExperimentConfig()
        requirements = load_requirements(config.train_csv)
        class_attribute, class_class, dataset_audit = build_pairwise_datasets(requirements)

        problem_numbers = np.arange(1, len(requirements) + 1)
        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=config.test_size,
            random_state=config.random_state,
        )
        train_idx, test_idx = next(
            splitter.split(problem_numbers, groups=problem_numbers)
        )
        test_problem_numbers = set(problem_numbers[test_idx].tolist())

        ca_train, ca_test = pairwise_grouped_split(
            class_attribute, test_problem_numbers
        )
        cc_train, cc_test = pairwise_grouped_split(
            class_class, test_problem_numbers
        )

        print('Train requirements:', len(set(problem_numbers) - test_problem_numbers))
        print('Test requirements:', len(test_problem_numbers))
        print('Class-Attribute pairs:', len(ca_train), '/', len(ca_test))
        print('Class-Class pairs:', len(cc_train), '/', len(cc_test))
        display(dataset_audit.describe())
        """
    ),
    markdown("## 2. Dataset quality and class balance"),
    code(
        """
        balance = pd.DataFrame([
            {
                'task': 'Class_Attribute',
                'train_pairs': len(ca_train),
                'test_pairs': len(ca_test),
                'train_positive_ratio': ca_train['Label'].mean(),
                'test_positive_ratio': ca_test['Label'].mean(),
            },
            {
                'task': 'Class_Class',
                'train_pairs': len(cc_train),
                'test_pairs': len(cc_test),
                'train_positive_ratio': cc_train['Label'].mean(),
                'test_positive_ratio': cc_test['Label'].mean(),
            },
        ])
        display(balance)
        print(
            'Uncovered annotated class relationships:',
            int(dataset_audit['Uncovered_Class_Relationships'].sum()),
        )
        """
    ),
    markdown(
        """
        ## 3. Pilih satu model per sesi

        Jalankan `source_svm` terlebih dahulu sebagai baseline, lalu tiga model pada
        sesi terpisah. Checkpoint setiap task disimpan otomatis di Google Drive.
        """
    ),
    code(
        """
        MODEL_TO_RUN = 'source_svm'
        # Pilihan: source_svm, logistic_regression, random_forest, xgboost

        OUTPUT_ROOT = config.results_dir / 'pairwise_grouped_holdout'
        """
    ),
    markdown("## 4. Train/evaluate selected model"),
    code(
        """
        from automated_re_rpl.pairwise import run_pairwise_experiment

        task_results = []
        for task_name, train_pairs, test_pairs in [
            ('Class_Attribute', ca_train, ca_test),
            ('Class_Class', cc_train, cc_test),
        ]:
            print(f'\\n=== {MODEL_TO_RUN} / {task_name} ===')
            result = run_pairwise_experiment(
                MODEL_TO_RUN,
                task_name,
                train_pairs,
                test_pairs,
                OUTPUT_ROOT,
                random_state=config.random_state,
                resume=True,
            )
            task_results.append(result)
            display(result)
        """
    ),
    markdown("## 5. Final comparison"),
    code(
        """
        import json

        rows = []
        for metrics_path in OUTPUT_ROOT.glob('*/*/metrics.json'):
            rows.append(json.loads(metrics_path.read_text(encoding='utf-8')))

        comparison = pd.DataFrame(rows)
        comparison['rank_positive_f1'] = comparison.groupby('task')['f1_positive'].rank(
            method='min', ascending=False
        )
        display(
            comparison.sort_values(['task', 'rank_positive_f1'])[[
                'task', 'rank_positive_f1', 'model', 'accuracy',
                'precision_positive', 'recall_positive', 'f1_positive', 'f1_macro',
                'training_seconds'
            ]]
        )
        comparison.to_csv(OUTPUT_ROOT / 'pairwise_comparison.csv', index=False)
        """
    ),
    markdown(
        """
        ## 6. Interpretation rule

        Gunakan `f1_positive` sebagai metrik utama karena kelas positif adalah relasi
        yang ingin ditemukan. Macro F1 menjadi metrik pendamping. Accuracy saja dapat
        menyesatkan ketika kandidat negatif lebih banyak.

        Tabel akhir lengkap setelah notebook dijalankan empat kali dengan
        `MODEL_TO_RUN` berbeda. Restart sesi tidak menghapus hasil karena seluruh
        checkpoint berada di Google Drive.
        """
    ),
    markdown(
        """
        ## 7. Uji coba pada requirement baru

        Bagian ini mendemonstrasikan penggunaan langsung hasil penelitian untuk
        membentuk elemen diagram class dari requirement baru.

        - Mode `manual` memakai daftar kandidat class/attribute yang ditentukan
          analis. Ini konsisten dengan evaluasi notebook 05 yang menggunakan gold
          candidates dan tepat untuk menguji relation classifier.
        - Mode `automatic` memakai model `Tag` dari notebook 04 untuk membentuk
          kandidat. Ini merupakan demonstrasi end-to-end eksploratif karena error
          ekstraksi kandidat akan memengaruhi hasil relasi.

        Model task terbaik berdasarkan grouped holdout dipakai secara default:
        Random Forest untuk class-attribute dan Logistic Regression untuk
        class-class.
        """
    ),
    code(
        """
        INFERENCE_MODE = 'manual'  # Pilihan: manual, automatic

        NEW_REQUIREMENT = (
            'An online bookstore manages customers, books, and orders. '
            'Each customer has a customer id, name, and email. Each book has an '
            'ISBN, title, and price. An order has an order number and order date. '
            'A customer places orders, and each order contains one or more books.'
        )

        # Dipakai pada mode manual. Ganti sesuai hasil analisis requirement baru.
        MANUAL_CLASSES = ['customer', 'book', 'order']
        MANUAL_ATTRIBUTES = [
            'customer id', 'name', 'email', 'isbn', 'title', 'price',
            'order number', 'order date'
        ]

        CLASS_ATTRIBUTE_MODEL = 'random_forest'
        CLASS_CLASS_MODEL = 'logistic_regression'
        TAG_MODEL_FOR_AUTOMATIC_MODE = 'random_forest'
        """
    ),
    code(
        """
        import joblib

        from automated_re_rpl.pairwise import (
            class_diagram_plantuml,
            extract_candidates_with_tag_model,
            predict_requirement_relations,
        )

        ca_model_path = (
            OUTPUT_ROOT / CLASS_ATTRIBUTE_MODEL / 'Class_Attribute' / 'model.joblib'
        )
        cc_model_path = (
            OUTPUT_ROOT / CLASS_CLASS_MODEL / 'Class_Class' / 'model.joblib'
        )
        baseline_ca_model_path = (
            OUTPUT_ROOT / 'source_svm' / 'Class_Attribute' / 'model.joblib'
        )
        baseline_cc_model_path = (
            OUTPUT_ROOT / 'source_svm' / 'Class_Class' / 'model.joblib'
        )
        for required_path in [
            ca_model_path, cc_model_path,
            baseline_ca_model_path, baseline_cc_model_path,
        ]:
            if not required_path.exists():
                raise FileNotFoundError(
                    f'Model belum tersedia: {required_path}. Jalankan sesi model terkait.'
                )

        ca_inference_model = joblib.load(ca_model_path)
        cc_inference_model = joblib.load(cc_model_path)
        baseline_ca_model = joblib.load(baseline_ca_model_path)
        baseline_cc_model = joblib.load(baseline_cc_model_path)

        if INFERENCE_MODE == 'automatic':
            tag_model_path = (
                config.results_dir / 'optimized_grouped_holdout_free'
                / TAG_MODEL_FOR_AUTOMATIC_MODE / 'tag_optimized.joblib'
            )
            if not tag_model_path.exists():
                raise FileNotFoundError(
                    f'Model Tag belum tersedia: {tag_model_path}. '
                    'Jalankan/download hasil notebook 04 atau gunakan mode manual.'
                )
            tag_model = joblib.load(tag_model_path)
            inferred_classes, inferred_attributes, token_predictions = (
                extract_candidates_with_tag_model(NEW_REQUIREMENT, tag_model)
            )
            display(token_predictions[['Sentence', 'Word', 'POS', 'Predicted_Tag']])
        elif INFERENCE_MODE == 'manual':
            inferred_classes = MANUAL_CLASSES
            inferred_attributes = MANUAL_ATTRIBUTES
        else:
            raise ValueError("INFERENCE_MODE harus 'manual' atau 'automatic'.")

        print('Classes:', inferred_classes)
        print('Attributes:', inferred_attributes)

        ca_predictions, cc_predictions = predict_requirement_relations(
            NEW_REQUIREMENT,
            inferred_classes,
            inferred_attributes,
            ca_inference_model,
            cc_inference_model,
        )

        print('\\nPredicted class-attribute relationships:')
        display(
            ca_predictions.loc[ca_predictions['Prediction'].eq(1), [
                'Left', 'Right', 'Token_Distance', 'Same_Sentence'
            ]].reset_index(drop=True)
        )
        print('\\nPredicted class-class relationships:')
        display(
            cc_predictions.loc[cc_predictions['Prediction'].eq(1), [
                'Left', 'Right', 'Token_Distance', 'Same_Sentence'
            ]].reset_index(drop=True)
        )
        """
    ),
    markdown(
        """
        ## 8. Tabel publikasi dari grouped holdout

        Bagian ini mengevaluasi model hybrid dan SVM pada requirement test 20%
        yang tidak digunakan untuk training. Ground truth berasal dari anotasi
        dataset, sehingga hasil ini merupakan bukti eksperimen utama. Tabel
        dihasilkan per requirement dan dapat digunakan sebagai padanan fungsi
        Tabel 4 dan Tabel 5 pada paper rujukan.
        """
    ),
    code(
        """
        import nltk
        from nltk.corpus import stopwords

        from automated_re_rpl.pairwise import pairwise_metrics

        PUBLICATION_OUTPUT = config.results_dir / 'pairwise_holdout_publication'
        PUBLICATION_OUTPUT.mkdir(parents=True, exist_ok=True)

        holdout_ca = ca_test.copy()
        holdout_cc = cc_test.copy()
        publication_model_names = {
            'Source_SVM': 'source_svm',
            'Logistic_Regression': 'logistic_regression',
            'Random_Forest': 'random_forest',
            'XGBoost': 'xgboost',
        }
        for display_name, directory_name in publication_model_names.items():
            ca_publication_model = joblib.load(
                OUTPUT_ROOT / directory_name / 'Class_Attribute' / 'model.joblib'
            )
            cc_publication_model = joblib.load(
                OUTPUT_ROOT / directory_name / 'Class_Class' / 'model.joblib'
            )
            holdout_ca[display_name] = ca_publication_model.predict(holdout_ca)
            holdout_cc[display_name] = cc_publication_model.predict(holdout_cc)

        # Hybrid memilih model terbaik berdasarkan grouped holdout untuk tiap task.
        holdout_ca['Proposed_Hybrid'] = holdout_ca['Random_Forest']
        holdout_cc['Proposed_Hybrid'] = holdout_cc['Logistic_Regression']

        evaluated_models = [
            'Source_SVM', 'Logistic_Regression', 'Random_Forest',
            'XGBoost', 'Proposed_Hybrid',
        ]

        per_requirement_rows = []
        for problem_id in sorted(test_problem_numbers):
            for task_name, frame in [
                ('Class_Attribute', holdout_ca),
                ('Class_Class', holdout_cc),
            ]:
                subset = frame.loc[frame['Problem_Number'].eq(problem_id)]
                for model_name in evaluated_models:
                    per_requirement_rows.append({
                        'requirement_id': int(problem_id),
                        'task': task_name,
                        'model': model_name,
                        'pairs': len(subset),
                        **pairwise_metrics(subset['Label'], subset[model_name]),
                    })

        holdout_per_requirement_metrics = pd.DataFrame(per_requirement_rows)
        holdout_per_requirement_comparison = holdout_per_requirement_metrics.pivot(
            index=['requirement_id', 'task', 'pairs'],
            columns='model',
            values=[
                'accuracy', 'precision_positive', 'recall_positive',
                'f1_positive', 'f1_macro',
            ],
        ).reset_index()
        holdout_per_requirement_comparison.columns = [
            '_'.join(str(part) for part in column if str(part))
            if isinstance(column, tuple) else column
            for column in holdout_per_requirement_comparison.columns
        ]

        aggregate_rows = []
        for task_name, frame in [
            ('Class_Attribute', holdout_ca),
            ('Class_Class', holdout_cc),
        ]:
            for model_name in evaluated_models:
                aggregate_rows.append({
                    'task': task_name,
                    'model': model_name,
                    'requirements': frame['Problem_Number'].nunique(),
                    'pairs': len(frame),
                    **pairwise_metrics(frame['Label'], frame[model_name]),
                })
        holdout_aggregate_comparison = pd.DataFrame(aggregate_rows)

        english_stopwords = set(stopwords.words('english'))
        statistics_rows = []
        for problem_id in sorted(test_problem_numbers):
            requirement = requirements.iloc[problem_id - 1]
            problem_text = str(requirement['Problem'])
            words = [
                word.lower()
                for word in nltk.word_tokenize(problem_text)
                if any(character.isalnum() for character in word)
            ]
            audit = dataset_audit.iloc[problem_id - 1]
            statistics_rows.append({
                'requirement_id': int(problem_id),
                'split': 'test',
                'annotation_source': 'dataset_ground_truth',
                'sentences': len(nltk.sent_tokenize(problem_text)),
                'words': len(words),
                'unique_words': len(set(words)),
                'stop_words': sum(word in english_stopwords for word in words),
                'words_after_stopword_removal': sum(
                    word not in english_stopwords for word in words
                ),
                'classes': int(audit['Class_Count']),
                'attributes': int(audit['Attribute_Count']),
                'annotated_relationships': int(
                    audit['Annotated_Class_Relationships']
                ),
                'covered_relationships': int(
                    audit['Covered_Class_Relationships']
                ),
                'requirement_text': problem_text,
            })
        holdout_requirement_statistics = pd.DataFrame(statistics_rows)

        display(holdout_aggregate_comparison)
        display(holdout_per_requirement_comparison)
        display(holdout_requirement_statistics.drop(columns='requirement_text'))

        holdout_per_requirement_metrics.to_csv(
            PUBLICATION_OUTPUT / 'holdout_per_requirement_metrics.csv', index=False
        )
        holdout_per_requirement_comparison.to_csv(
            PUBLICATION_OUTPUT / 'holdout_per_requirement_comparison.csv',
            index=False,
        )
        holdout_aggregate_comparison.to_csv(
            PUBLICATION_OUTPUT / 'holdout_aggregate_comparison.csv', index=False
        )
        holdout_requirement_statistics.to_csv(
            PUBLICATION_OUTPUT / 'holdout_requirement_statistics.csv', index=False
        )
        holdout_ca.to_csv(
            PUBLICATION_OUTPUT / 'holdout_class_attribute_predictions.csv',
            index=False,
        )
        holdout_cc.to_csv(
            PUBLICATION_OUTPUT / 'holdout_class_class_predictions.csv', index=False
        )
        print('Publication tables saved to:', PUBLICATION_OUTPUT)
        """
    ),
    markdown("## 9. Export hasil uji coba requirement baru dan PlantUML"),
    code(
        """
        CASE_OUTPUT = config.results_dir / 'pairwise_case_study'
        CASE_OUTPUT.mkdir(parents=True, exist_ok=True)

        ca_predictions.to_csv(
            CASE_OUTPUT / 'new_requirement_class_attribute_predictions.csv',
            index=False,
        )
        cc_predictions.to_csv(
            CASE_OUTPUT / 'new_requirement_class_class_predictions.csv',
            index=False,
        )

        plantuml_source = class_diagram_plantuml(
            inferred_classes, ca_predictions, cc_predictions
        )
        (CASE_OUTPUT / 'new_requirement_class_diagram.puml').write_text(
            plantuml_source, encoding='utf-8'
        )
        print(plantuml_source)
        print('\\nSaved to:', CASE_OUTPUT)
        """
    ),
    markdown(
        """
        ## 10. Evaluasi studi kasus eksternal beranotasi (opsional)

        Untuk menghasilkan tabel studi kasus seperti evaluasi per requirement pada
        paper rujukan, isi `CASE_STUDIES` dengan requirement independen yang telah
        dianotasi dan diverifikasi ahli. Contoh di bawah hanya template ilustratif;
        jangan digunakan sebagai bukti publikasi sebelum anotasinya divalidasi.
        """
    ),
    code(
        """
        CASE_STUDIES = pd.DataFrame([
            {
                'System': 'Illustrative Bookstore',
                'Domain': 'Business',
                'Problem': NEW_REQUIREMENT,
                'Class': 'Customer, Book, Order',
                'Atributes': (
                    'Customer [Customer ID, Name, Email], '
                    'Book [ISBN, Title, Price], '
                    'Order [Order Number, Order Date]'
                ),
                'Relationship': 'Customer and Order, Order and Book',
                'Expert_Validated': False,
            },
            {
                'System': 'Illustrative Clinic Appointment',
                'Domain': 'Health',
                'Problem': (
                    'A clinic manages patients, doctors, and appointments. Each '
                    'patient has a patient id, name, and phone number. Each doctor '
                    'has a doctor id, name, and specialty. Each appointment has an '
                    'appointment id, date, and time. A patient books appointments, '
                    'and every appointment is assigned to a doctor.'
                ),
                'Class': 'Patient, Doctor, Appointment',
                'Atributes': (
                    'Patient [Patient ID, Name, Phone Number], '
                    'Doctor [Doctor ID, Name, Specialty], '
                    'Appointment [Appointment ID, Date, Time]'
                ),
                'Relationship': (
                    'Patient and Appointment, Doctor and Appointment'
                ),
                'Expert_Validated': False,
            },
        ])

        # Tambahkan minimal dua requirement independen dan ubah menjadi True hanya
        # setelah dua ahli/anggota kelompok menyepakati anotasi ground truth.
        display(CASE_STUDIES)
        """
    ),
    code(
        """
        import nltk
        from nltk.corpus import stopwords

        from automated_re_rpl.pairwise import build_pairwise_datasets, pairwise_metrics

        if not CASE_STUDIES['Expert_Validated'].all():
            print(
                'PERINGATAN: ada studi kasus yang belum divalidasi ahli. '
                'Hasil berikut hanya demonstrasi, bukan bukti publikasi.'
            )

        study_input = CASE_STUDIES[
            ['Problem', 'Class', 'Atributes', 'Relationship']
        ]
        study_ca, study_cc, study_audit = build_pairwise_datasets(study_input)
        study_ca['Prediction'] = ca_inference_model.predict(study_ca)
        study_cc['Prediction'] = cc_inference_model.predict(study_cc)
        study_ca['SVM_Prediction'] = baseline_ca_model.predict(study_ca)
        study_cc['SVM_Prediction'] = baseline_cc_model.predict(study_cc)

        evaluation_rows = []
        for problem_number, case in CASE_STUDIES.reset_index(drop=True).iterrows():
            problem_id = problem_number + 1
            for task_name, frame in [
                ('Class_Attribute', study_ca),
                ('Class_Class', study_cc),
            ]:
                subset = frame.loc[frame['Problem_Number'].eq(problem_id)]
                for model_name, prediction_column in [
                    ('Proposed_Hybrid', 'Prediction'),
                    ('Source_SVM', 'SVM_Prediction'),
                ]:
                    evaluation_rows.append({
                        'system': case['System'],
                        'domain': case['Domain'],
                        'expert_validated': bool(case['Expert_Validated']),
                        'task': task_name,
                        'model': model_name,
                        'pairs': len(subset),
                        **pairwise_metrics(
                            subset['Label'], subset[prediction_column]
                        ),
                    })

        case_study_results = pd.DataFrame(evaluation_rows)
        display(case_study_results)

        comparison_metrics = [
            'accuracy', 'precision_positive', 'recall_positive',
            'f1_positive', 'f1_macro',
        ]
        case_study_comparison = case_study_results.pivot(
            index=['system', 'domain', 'expert_validated', 'task', 'pairs'],
            columns='model',
            values=comparison_metrics,
        ).reset_index()
        case_study_comparison.columns = [
            '_'.join(str(part) for part in column if str(part))
            if isinstance(column, tuple) else column
            for column in case_study_comparison.columns
        ]
        display(case_study_comparison)

        english_stopwords = set(stopwords.words('english'))
        statistics_rows = []
        for problem_number, case in CASE_STUDIES.reset_index(drop=True).iterrows():
            words = [
                word.lower()
                for word in nltk.word_tokenize(case['Problem'])
                if any(character.isalnum() for character in word)
            ]
            audit = study_audit.iloc[problem_number]
            statistics_rows.append({
                'system': case['System'],
                'domain': case['Domain'],
                'expert_validated': bool(case['Expert_Validated']),
                'sentences': len(nltk.sent_tokenize(case['Problem'])),
                'words': len(words),
                'unique_words': len(set(words)),
                'stop_words': sum(word in english_stopwords for word in words),
                'words_after_stopword_removal': sum(
                    word not in english_stopwords for word in words
                ),
                'classes': int(audit['Class_Count']),
                'attributes': int(audit['Attribute_Count']),
                'annotated_relationships': int(
                    audit['Annotated_Class_Relationships']
                ),
                'covered_relationships': int(audit['Covered_Class_Relationships']),
            })
        case_study_statistics = pd.DataFrame(statistics_rows)
        display(case_study_statistics)

        case_study_results.to_csv(
            CASE_OUTPUT / 'case_study_metrics.csv', index=False
        )
        case_study_comparison.to_csv(
            CASE_OUTPUT / 'case_study_comparison.csv', index=False
        )
        case_study_statistics.to_csv(
            CASE_OUTPUT / 'case_study_statistics.csv', index=False
        )
        study_ca.to_csv(
            CASE_OUTPUT / 'case_study_class_attribute_predictions.csv', index=False
        )
        study_cc.to_csv(
            CASE_OUTPUT / 'case_study_class_class_predictions.csv', index=False
        )
        """
    ),
]


if __name__ == "__main__":
    write_notebook("01_classical_models_colab.ipynb", CLASSICAL_CELLS)
    write_notebook("02_distilbert_colab.ipynb", TRANSFORMER_CELLS)
    write_notebook(
        "03_source_notebook_replication_colab.ipynb", SOURCE_REPLICATION_CELLS
    )
    write_notebook("04_optimized_models_colab.ipynb", OPTIMIZATION_CELLS)
    write_notebook("05_pairwise_relations_colab.ipynb", PAIRWISE_CELLS)
    print(f"Generated notebooks in {NOTEBOOK_DIR}")
