# Automated RE RPL

Proyek eksperimen untuk membandingkan model klasifikasi pada ekstraksi komponen
class diagram dari natural-language requirements. Dataset dan target mengikuti
paper *Automated Requirements Engineering Framework for Agile Model-Driven
Development*.

## Model

- Logistic Regression
- Random Forest
- XGBoost
- DistilBERT sebagai eksperimen tambahan untuk target `Tag`

Ketiga model klasik menggunakan feature engineering yang sama:

- TF-IDF kata dengan unigram dan bigram
- TF-IDF kalimat dan TruncatedSVD
- One-hot encoding POS

Target diprediksi berurutan: `Tag`, `Class_Related`, lalu `Class_R`.

## Google Colab

1. Upload seluruh folder `automated-re-rpl` ke:
   `/content/drive/MyDrive/automated-re-rpl`.
2. Buka [01_classical_models_colab.ipynb](notebooks/01_classical_models_colab.ipynb)
   di Google Colab untuk eksperimen utama.
3. Jalankan semua sel dari atas ke bawah.
4. Buka [02_distilbert_colab.ipynb](notebooks/02_distilbert_colab.ipynb)
   dan aktifkan GPU hanya untuk eksperimen tambahan DistilBERT.
5. Untuk perbandingan yang mengikuti kode repository sumber secara ketat, jalankan
   [03_source_notebook_replication_colab.ipynb](notebooks/03_source_notebook_replication_colab.ipynb).
6. Untuk eksperimen feature engineering dan hyperparameter tuning per model,
   jalankan [04_optimized_models_colab.ipynb](notebooks/04_optimized_models_colab.ipynb).
7. Untuk formulasi relasi `Related/Not Related` yang mendukung class baru, jalankan
   [05_pairwise_relations_colab.ipynb](notebooks/05_pairwise_relations_colab.ipynb).

### Notebook 04 pada Colab Gratis

Notebook 04 dijalankan satu model per sesi melalui variabel `MODEL_TO_RUN`:

1. `logistic_regression`
2. `random_forest`
3. `xgboost`

Setelah satu model selesai, buka/restart sesi lalu ganti `MODEL_TO_RUN`. Checkpoint
setiap target disimpan di Google Drive. Jika sesi terputus, jalankan ulang model yang
sama dan target yang telah selesai akan dilewati otomatis.

### Notebook 05 pada Colab Gratis

Notebook 05 juga dijalankan satu model per sesi. Urutannya adalah `source_svm`,
`logistic_regression`, `random_forest`, lalu `xgboost`. Setiap model mengevaluasi
task `Class_Attribute` dan `Class_Class`; hasilnya disimpan di
`results/pairwise_grouped_holdout/<model>/`.

SVM pada notebook 05 adalah baseline untuk formulasi pairwise yang sama. Angkanya
tidak boleh dibandingkan langsung dengan skor relasi multiclass pada paper karena
target prediksi telah berubah menjadi `Related/Not Related`.

Hasil disimpan di `results/<protocol>/<model>/` dan dapat diunduh sebagai ZIP dari
sel terakhir notebook klasik.

## Protokol

- `paper_external`: replikasi comparative evaluation paper. Sebelas dari 12 data
  test identik dengan data training, sehingga hasil ini tidak boleh dianggap
  sebagai bukti generalisasi.
- `source_notebook_external`: mengikuti implementasi notebook sumber dengan split
  token 95:5 dan evaluasi per requirement menggunakan `zero_division=1`.
- `external_no_overlap`: data eksternal yang identik dihapus dari training.
- `grouped_holdout`: split 80:20 berdasarkan requirement. Ini protokol utama yang
  mencegah token dari requirement yang sama masuk ke training dan testing.
- `optimized_grouped_holdout`: memakai split grouped yang sama, tetapi setiap model
  memperoleh feature engineering dan tuning yang sesuai. SVM juga dijalankan pada
  split identik sebagai baseline.
- `pairwise_grouped_holdout`: memprediksi status relasi untuk pasangan kandidat
  class-attribute dan class-class pada requirement yang benar-benar terpisah.

Gunakan `paper_external` untuk membandingkan dengan publikasi dan
`grouped_holdout` untuk kesimpulan utama penelitian.

## Menjalankan Lokal

```powershell
python -m pip install -e ".[dev,xgboost]"
automated-re download-nltk
automated-re audit
automated-re run --models logistic_regression random_forest xgboost --protocols paper_external grouped_holdout
```

Pengujian:

```powershell
python -m pytest -q
```

## Struktur

```text
data/raw/          Dataset asli
notebooks/         Notebook Google Colab
src/               Package eksperimen
tests/             Pengujian otomatis
results/           Metrik dan prediksi
models/            Model joblib yang disimpan
```

Notebook dibangkitkan oleh `scripts/generate_notebooks.py`. Setelah mengubah
generator, jalankan kembali script tersebut agar file `.ipynb` tetap sinkron.
