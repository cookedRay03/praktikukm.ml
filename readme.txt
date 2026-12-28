== UAP ==

Judul Tema UAP:
Educational Text Classification Using Deep Learning

Dataset:
https://huggingface.co/datasets/ajibawa-2023/Education-High-School-Students/viewer/default/train?row=0 

Deskripsi dataset:
- Deskripsi: ____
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
-- Token: tipe: int, deskripsi: ____
-- Prompt: tipe: str, deskripsi: ____
-- Hasil Prompt: tipe: str, deskripsi: ____
- Kualitas data:
-- Missing values: text_token_length 0, prompt 0, text 0
-- Duplikat values: prompt: 2599, text: 0
-- Top 15 judul buku: 

Struktur Folder Penelitian
- dataset
- output
- program
- reference
- readme.txt


Pipeline Penelitian:
- Download Dataset
- Simple eda
- Upload dataset ke Google Drive