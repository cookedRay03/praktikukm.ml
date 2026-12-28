# UAP Machine Learning — Educational Text Classification Using Deep Learning

## Judul Tema UAP
**Educational Text Classification Using Deep Learning**

## Dataset
- **Sumber:** [ajibawa-2023/Education-High-School-Students](https://huggingface.co/datasets/ajibawa-2023/Education-High-School-Students/viewer/default/train?row=0)

---

## Deskripsi Dataset Raw
*(Detail lebih lengkap dapat dilihat di `output/eda/raw/`)*

- **Deskripsi:** Kumpulan teks materi pembelajaran bergaya buku ajar untuk siswa SMA (High School) berbahasa Inggris yang dihasilkan secara sintetis dari prompt instruksi penulisan sub-unit materi lintas berbagai mata pelajaran/topik.
- **Tipe:** Text Bahasa Alami (Inggris)
- **Ekstensi:** JSON
- **Jumlah data:** 255.404 baris data (dibagi jadi 4 file)
  - `Dataset-0`: 59,034
  - `Dataset-1`: 59,002
  - `Dataset-2`: 59,032
  - `Dataset-3`: 78,336
- **Ukuran data:** 1.50 GB (dibagi jadi 4 file)
  - `Dataset-0`: 356 MB
  - `Dataset-1`: 356 MB
  - `Dataset-2`: 356 MB
  - `Dataset-3`: 472 MB
- **Atribut:** 3 (`text_token_length`, `prompt`, `text`)
  - **Token (`text_token_length`):** tipe `int` — Jumlah token pada teks hasil generasi.
  - **Prompt (`prompt`):** tipe `str` — Instruksi penulisan sub-unit buku ajar yang memuat topik/judul kursus, bab, sub-bab, serta kriteria gaya penulisan untuk siswa SMA.
  - **Hasil Prompt (`text`):** tipe `str` — Teks materi pembelajaran lengkap berbahasa Inggris yang dihasilkan berdasarkan `prompt`.
- **Kualitas data:**
  - **Missing values:** `text_token_length`: 0, `prompt`: 0, `text`: 0
  - **Duplikat values:** `prompt`: 2,599, `text`: 0
  - **Top 15 judul buku:**
    1. Discussion (891)
    2. Graduate Research (599)
    3. Curricular Practical Training (301)
    4. Undergraduate Research (215)
    5. TGR Dissertation (157)
    6. Directed Reading (156)
    7. Individual Work (148)
    8. The Chinese Empire from the Mongol Invasion to the Boxer Uprising (134)
    9. Weather and Storms (130)
    10. Nineteenth Century America (121)
    11. TGR Project (121)
    12. Latin Syntax I (116)
    13. Political Economy I (116)
    14. Machine Learning (116)
    15. Modern China Studies: State of the Field (114)

---

## Deskripsi Dataset Preprocessed
*(Detail lebih lengkap dapat dilihat di `output/eda/preprocessed/`)*

- **Deskripsi:** Subset bersih sebanyak **75.000 baris** yang diambil dari dataset raw (`Dataset-0` dan `Dataset-1`), diberi label 6 domain akademik menggunakan *weak supervision* berbasis kamus kata kunci berbobot pada `course_title` (`reference/label_dataset.py`), dibersihkan dari baris header/judul di awal `text` untuk mencegah *data leakage*, serta disaring minimal `50` kata per dokumen.
- **Format Output:** Parquet (`train.parquet`, `val.parquet`, `test.parquet`) dan JSON (`train.json`, `val.json`, `test.json`), ditambah `label_map.json` dan `split_summary.json`.
- **Kolom:** `text`, `label_id`, `label`, `course_title`, `word_count`, `text_token_length` *(saat training, hanya `text` yang digunakan sebagai fitur input)*.
- **Metode Split:** `StratifiedGroupKFold` (10-fold: 8 train / 1 val / 1 test, `groups=course_title`, `seed=42`) dengan **0 overlap** `course_title` antar split:
  - **Train:** 60,056 baris (80.07%) — 5,748 kursus unik (`113.29 MB` Parquet)
  - **Val:** 7,500 baris (10.00%) — 718 kursus unik (`14.11 MB` Parquet)
  - **Test:** 7,444 baris (9.93%) — 717 kursus unik (`13.96 MB` Parquet)
- **Distribusi 6 Kelas Domain Akademik (75.000 baris):**
  - `0` — Computer Science & Engineering: 6,287 (8.38%)
  - `1` — Mathematics & Statistics: 3,375 (4.50%)
  - `2` — Natural Sciences: 7,759 (10.35%)
  - `3` — Health & Medicine: 6,395 (8.53%)
  - `4` — Social Sciences & Business: 21,506 (28.67%)
  - `5` — Humanities & Arts: 29,678 (39.57%)

---

## Model yang Digunakan

### Model 1 (`05_train_bilstm.ipynb` — BiLSTM-Attention)
- **Tujuan:** Model *deep learning* sekuensial berbasis token/word embedding sekaligus *benchmark* klasik.
- **Tahapan di Notebook:**
  - **Benchmark Klasik:** `TF-IDF + Logistic Regression` (`tfidf_metrics.json`, `tfidf_logreg.joblib`).
  - **Eksperimen Tuning:** Perbandingan `Baseline 1-layer BiLSTM` vs `Tuned 2-layer BiLSTM + Attention` (`tuning_log.csv`).
  - **Pelatihan & Output:** Dijalankan di Google Colab (GPU T4); menyimpan model terbaik (`best_bilstm.pt`, `vocab.json`, `config.json`, `history.csv`) ke `Outputs/models/bilstm/` serta metrik & probabilitas prediksi (`bilstm_metrics.json`, `bilstm_val_probs.npy`, `bilstm_test_probs.npy`, `bilstm_learning_curve.png`) ke `Outputs/eval/`.

### Model 2 (`06_train_distilbert.ipynb` — DistilBERT Fine-Tuning)
- **Tujuan:** Model *transformer pretrained* untuk klasifikasi teks edukatif dengan representasi kontekstual.
- **Konfigurasi Utama:** Fine-tuning `DistilBERT` dengan `max_length=256`, `fp16=True`, selama `3 epochs` (estimasi ~15–25 menit di GPU T4 untuk ~60k data latih).
- **Output:** Menyimpan model terbaik & tokenizer ke `Outputs/models/distilbert/` serta metrik & probabilitas prediksi (`distilbert_metrics.json`, `distilbert_val_probs.npy`, `distilbert_test_probs.npy`, `distilbert_learning_curve.png`) ke `Outputs/eval/`.

---

## Struktur Folder Penelitian
- `dataset/`
  - `raw/`: Menyimpan file dataset mentah hasil unduhan dari Hugging Face (isi folder di-ignore oleh Git kecuali `.gitkeep`; unduh ulang menggunakan `program/01-download_dataset.ipynb`).
  - `preprocessed/`: Menyimpan hasil preprocessing & split (`train/val/test` dalam format `.parquet` dan `.json`, `label_map.json`, `split_summary.json`; isi folder di-ignore oleh Git kecuali `.gitkeep`).
- `output/`: Menyimpan hasil luaran analisis dan preprocessing:
  - `eda/raw/`: Laporan, tabel CSV, JSON, dan grafik EDA dataset raw.
  - `eda/preprocessed/`: Laporan, tabel CSV, JSON, dan grafik EDA dataset preprocessed.
  - `preprocessing/`: Ringkasan dan grafik distribusi split (`split_summary.json`, `split_distribution.png`).
- `program/`: Berisi notebook tahapan penelitian dari awal hingga evaluasi:
  - `01-download_dataset.ipynb`: Unduh dataset raw dari Hugging Face ke `dataset/raw/`.
  - `02-raw_eda.ipynb`: EDA dataset raw ke `output/eda/raw/`.
  - `03-preprocessing.ipynb`: Labeling, pembersihan, split `train/val/test`, dan ekspor Parquet + JSON ke `dataset/preprocessed/`.
  - `04-preprocessed_eda.ipynb`: EDA dataset preprocessed ke `output/eda/preprocessed/`.
  - `05_train_bilstm.ipynb`: Benchmark TF-IDF + Logistic Regression & training BiLSTM-Attention (Google Colab T4).
  - `06_train_distilbert.ipynb`: Fine-tuning DistilBERT (Google Colab T4).
  - `07_eval_and_xai.ipynb`: Evaluasi komparatif, Soft-Voting Ensemble, Error Analysis, dan XAI (LIME).
- `reference/`: Berisi dokumen dan skrip referensi penelitian (`MODUL UJIAN AKHIR PRAKTIKUM MACHINE LEARNING.pdf`, `label_dataset.py`, `eda_report.md`, dan contoh split referensi).
- `readme.txt` & `README.md`: Dokumen ringkasan rencana, deskripsi dataset, model, struktur folder, dan panduan menjalankan proyek.

---

## Pipeline Penelitian
1. Download Dataset (`01-download_dataset.ipynb`)
2. Raw EDA (`02-raw_eda.ipynb`)
3. Preprocessing & Weak-Supervision Labeling (`03-preprocessing.ipynb`)
4. Preprocessed EDA (`04-preprocessed_eda.ipynb`)
5. Upload `dataset/preprocessed/` ke Google Drive (`MyDrive/ML_UAP/Outputs/data/` & `label_map.json` ke `MyDrive/ML_UAP/Outputs/models/`)
6. Training Model 1: BiLSTM-Attention (`05_train_bilstm.ipynb` di Google Colab T4)
7. Training Model 2: DistilBERT (`06_train_distilbert.ipynb` di Google Colab T4)
8. Evaluasi Komparatif, Ensemble & XAI LIME (`07_eval_and_xai.ipynb`)

---

## Cara Menjalankan Project (Clone & Setup)

### 1. Clone Repository
```bash
git clone <URL_REPO_GITHUB_ANDA>
cd <NAMA_FOLDER_REPO>
```

### 2. Siapkan Environment Python (Lokal)
Disarankan menggunakan Python 3.10–3.12 dan virtual environment:
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux / macOS:
source venv/bin/activate

pip install huggingface_hub pandas numpy pyarrow matplotlib seaborn scikit-learn nbformat jupyter
```

### 3. Jalankan Pipeline Lokal (Download, EDA, Preprocessing)
Jalankan notebook secara berurutan dari folder `program/`:
1. **`program/01-download_dataset.ipynb`** — Mengunduh 4 file JSON + `README.md` (~1.51 GB) dari Hugging Face ke `dataset/raw/`.
2. **`program/02-raw_eda.ipynb`** *(opsional)* — Menghasilkan laporan dan grafik EDA dataset raw ke `output/eda/raw/`.
3. **`program/03-preprocessing.ipynb`** — Melakukan labeling 6 kelas, pembersihan header, dan split `train/val/test` (75.000 baris) ke `dataset/preprocessed/` (format `.parquet` dan `.json`).
4. **`program/04-preprocessed_eda.ipynb`** *(opsional)* — Menghasilkan laporan dan grafik EDA dataset preprocessed ke `output/eda/preprocessed/`.

### 4. Jalankan Training & Evaluasi (Google Colab T4 GPU)
1. Upload hasil dari `dataset/preprocessed/` ke Google Drive sesuai struktur yang dibaca notebook training:
   - `MyDrive/ML_UAP/Outputs/data/` → `train.parquet`, `val.parquet`, `test.parquet`
   - `MyDrive/ML_UAP/Outputs/models/` → `label_map.json`
2. Buka notebook di Google Colab dengan runtime **GPU T4** (`Runtime` → `Change runtime type` → `T4 GPU`), lalu jalankan berurutan:
   - `program/05_train_bilstm.ipynb`
   - `program/06_train_distilbert.ipynb`
   - `program/07_eval_and_xai.ipynb`
   - `link: wira-uap-ml.streamlit.app`
