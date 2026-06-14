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

Setelah empat model tersedia, bagian akhir notebook 05 dapat digunakan untuk:

- menguji requirement baru dengan kandidat manual atau kandidat otomatis dari
  model `Tag` notebook 04;
- menghasilkan tabel publikasi dari 21 requirement test grouped holdout melalui
  `results/pairwise_holdout_publication/`;
- membandingkan Logistic Regression, Random Forest, XGBoost, konfigurasi hybrid,
  dan SVM pada requirement serta pasangan kandidat yang sama;
- mengekspor prediksi relasi dan sumber diagram PlantUML;
- mengevaluasi studi kasus beranotasi per sistem;
- membandingkan model hybrid dengan SVM pada kasus yang sama melalui
  `case_study_comparison.csv`, sebagai padanan fungsi Tabel 4;
- menghasilkan `case_study_statistics.csv` sebagai padanan fungsi Tabel 5.

Studi kasus hanya boleh dilaporkan sebagai bukti eksperimen jika
`expert_validated=True` dan requirement-nya independen dari data training.
Contoh bawaan Bookstore dan Clinic hanya demonstrasi penggunaan kode.

Untuk manuscript, gunakan `holdout_aggregate_comparison.csv`,
`holdout_per_requirement_comparison.csv`, dan
`holdout_requirement_statistics.csv` sebagai hasil utama. Ketiganya memakai
ground truth dataset dan split requirement-level 80:20 (`random_state=42`).

Checkpoint notebook 05 dibuat dengan scikit-learn 1.6.1. Jalankan sel instalasi
pertama dan restart runtime bila Colab sebelumnya telah memuat versi berbeda.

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

## Manuskrip

Draf artikel jurnal dan paket tabel publikasi tersedia di
[paper/MANUSCRIPT.md](paper/MANUSCRIPT.md), versi Indonesia di
[paper/MANUSCRIPT_ID.md](paper/MANUSCRIPT_ID.md), dan petunjuk paket pada
[paper/README.md](paper/README.md).
Artefak CSV, JSON, split manifest, dan workbook Excel dapat dibangun ulang dengan:

```powershell
$env:PYTHONPATH = "src"
python scripts/build_publication_artifacts.py
```
