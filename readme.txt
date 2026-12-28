== UAP ==

Judul Tema UAP:
Educational Text Classification Using Deep Learning

Dataset:
https://huggingface.co/datasets/ajibawa-2023/Education-High-School-Students/viewer/default/train?row=0 

Deskripsi dataset:
- Deskripsi: Kumpulan teks materi pembelajaran bergaya buku ajar untuk siswa SMA (High School) berbahasa Inggris yang dihasilkan secara sintetis dari prompt instruksi penulisan sub-unit materi lintas berbagai mata pelajaran/topik.
- Tipe: Text Bahasa Alami (Inggris)
- Ekstensi: JSON
- Jumlah data: 255.404 baris data (dibagi jadi 4)
-- Dataset-0: 59,034
-- Dataset-1: 59,002
-- Dataset-2: 59,032
-- Dataset-3: 78,336
- Ukuran data: 1.50 GB (dibagi jadi 4)
-- Dataset-0: 356 MB
-- Dataset-1: 356 MB
-- Dataset-2: 356 MB
-- Dataset-3: 472 MB
- Atribut: 3 (Token, Prompt, Hasil Prompt)
-- Token: tipe: int, deskripsi: Jumlah token pada teks hasil generasi (`text_token_length`).
-- Prompt: tipe: str, deskripsi: Instruksi penulisan sub-unit buku ajar yang memuat topik/judul kursus, bab, sub-bab, serta kriteria gaya penulisan untuk siswa SMA (`prompt`).
-- Hasil Prompt: tipe: str, deskripsi: Teks materi pembelajaran lengkap berbahasa Inggris yang dihasilkan berdasarkan prompt (`text`).
- Kualitas data:
-- Missing values: text_token_length 0, prompt 0, text 0
-- Duplikat values: prompt: 2599, text: 0
-- Top 15 judul buku: 

Struktur Folder Penelitian
- dataset/: Menyimpan file dataset mentah hasil unduhan dari Hugging Face (isi folder di-ignore oleh Git kecuali `.gitkeep`; unduh ulang menggunakan `program/01-download_dataset.ipynb`).
- output/: Menyimpan hasil luaran proses analisis dan pemodelan (seperti subfolder `eda/` untuk hasil Exploratory Data Analysis).
- program/: Berisi notebook/skrip kode penelitian (`01-download_dataset.ipynb`, `02-simple_eda.ipynb`, dan tahapan berikutnya).
- reference/: Berisi dokumen referensi penelitian (`MODUL UJIAN AKHIR PRAKTIKUM MACHINE LEARNING.pdf`, `eda_report.md`).
- readme.txt: Dokumen ringkasan rencana, deskripsi dataset, struktur folder, dan pipeline penelitian.


Pipeline Penelitian:
- Download Dataset
- Simple eda
- Upload dataset ke Google Drive