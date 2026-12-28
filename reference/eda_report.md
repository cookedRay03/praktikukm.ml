# Laporan EDA — `ajibawa-2023/Education-High-School-Students`

## 1. Ringkasan Dataset
- **Total baris:** 255,404
- **Total file JSON:** 4
- **Total ukuran file:** 1543.26 MB
- **Kolom:** `text_token_length`, `prompt`, `text`
- **Tipe data:** `text_token_length`: `int`, `prompt`: `str`, `text`: `str`

### Rincian per File
| File | Ukuran (MB) | Jumlah Baris |
| --- | ---: | ---: |
| `Education-High-School-Students-0-Final.json` | 356.61 | 59,034 |
| `Education-High-School-Students-1-Final.json` | 356.90 | 59,002 |
| `Education-High-School-Students-2-Final.json` | 356.83 | 59,032 |
| `Education-High-School-Students-3-Final.json` | 472.92 | 78,336 |

## 2. Kualitas Data
- **Missing / Null values:** `text_token_length`: 0, `prompt`: 0, `text`: 0
- **String kosong / hanya spasi:** `prompt`: 0, `text`: 0
- **Duplikat `prompt`:** 2,599
- **Duplikat `text`:** 0
- **Duplikat pasangan `(prompt, text)`:** 0

## 3. Statistik Deskriptif Fitur Numerik
| Fitur | Mean | Std | Min | P5 | Q1 | Median | Q3 | P95 | P99 | Max | Outlier IQR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `text_token_length` | 1,035.97 | 300.58 | 8.00 | 640.00 | 855.00 | 998.00 | 1,183.00 | 1,583.00 | 1,955.00 | 2,503.00 | 12,803 (5.01%) |
| `prompt_char_len` | 1,224.28 | 113.63 | 975.00 | 1,055.00 | 1,144.00 | 1,215.00 | 1,293.00 | 1,423.00 | 1,543.00 | 2,271.00 | 3,614 (1.42%) |
| `prompt_word_count` | 193.88 | 15.65 | 160.00 | 171.00 | 183.00 | 193.00 | 203.00 | 221.00 | 238.00 | 344.00 | 3,907 (1.53%) |
| `text_char_len` | 4,918.72 | 1,362.91 | 12.00 | 3,069.00 | 4,117.00 | 4,778.00 | 5,615.00 | 7,337.00 | 8,902.00 | 13,296.00 | 12,283 (4.81%) |
| `text_word_count` | 694.81 | 186.00 | 2.00 | 449.00 | 585.00 | 675.00 | 788.00 | 1,026.00 | 1,242.00 | 1,878.00 | 12,754 (4.99%) |
| `token_per_word` | 1.49 | 0.19 | 1.17 | 1.32 | 1.41 | 1.47 | 1.54 | 1.71 | 1.97 | 42.63 | 9,296 (3.64%) |

- **Korelasi `text_word_count` vs `text_token_length` (Pearson):** `0.9490`
- **Rata-rata rasio token/kata:** `1.490`

## 4. Struktur Prompt & Cakupan Topik
- **Prompt cocok pola template buku (`textbook on "..."`):** 255,080 (99.87%)
- **Jumlah judul kursus/buku unik:** 10,058
- **Prompt memiliki info bab (`chapter: "..."`):** 185,608 (72.67%)
- **Prompt memiliki info sub-unit (`sub-unit titled "..."`):** 255,404 (100.00%)

### Top 15 Kursus / Judul Buku Terbanyak
| Peringkat | Judul Kursus / Buku | Jumlah Sub-Unit |
| ---: | --- | ---: |
| 1 | Discussion | 891 |
| 2 | Graduate Research | 599 |
| 3 | Curricular Practical Training | 301 |
| 4 | Undergraduate Research | 215 |
| 5 | TGR Dissertation | 157 |
| 6 | Directed Reading | 156 |
| 7 | Individual Work | 148 |
| 8 | The Chinese Empire from the Mongol Invasion to the Boxer Uprising | 134 |
| 9 | Weather and Storms | 130 |
| 10 | Nineteenth Century America | 121 |
| 11 | TGR Project | 121 |
| 12 | Latin Syntax I | 116 |
| 13 | Political Economy I | 116 |
| 14 | Machine Learning | 116 |
| 15 | Modern China Studies: State of the Field | 114 |

## 5. Karakteristik Konten pada `text`
| Karakteristik | Persentase Baris |
| --- | ---: |
| Mengandung tanda tanya (?) | 60.38% |
| Mengandung bullet/list (- atau *) | 36.17% |
| Mengandung list bernomor (1. / 2.) | 28.41% |
| Mengandung LaTeX / simbol $ | 4.96% |
| Mengandung blok kode (```) | 1.24% |
| Mengandung heading Markdown (#) | 14.63% |
| Mengandung tahun (1000-2099) | 29.76% |

## 6. Daftar Visualisasi
1. ![Rows per Shard](01_rows_per_shard.png)
2. ![Token Length Distribution](02_token_length_distribution.png)
3. ![Length Distributions](03_length_distributions.png)
4. ![Top Courses](04_top_courses.png)
5. ![Chapter and Structure](05_chapter_and_structure.png)
6. ![Top Course Keywords](06_top_course_keywords.png)

## 7. File Output Tambahan
- `eda_summary.json` — ringkasan metrik lengkap dalam format JSON
- `shard_stats.csv` — statistik per file JSON
- `descriptive_stats.csv` — statistik deskriptif fitur numerik
- `top_courses.csv` — 30 judul kursus/buku terbanyak
- `sample_rows.csv` — 10 contoh baris (preview)