# Indonesian Hoax Classification

Perbandingan **Multinomial Naive Bayes**, **Random Forest**, dan **XGBoost** untuk klasifikasi berita hoaks berbahasa Indonesia dengan dua kondisi teks: **Full Text** dan **Preprocessed Text**.

Penelitian ini membandingkan tiga model klasik secara terkontrol pada 23.954 dokumen berlabel, memakai TF-IDF di dalam pipeline, pembagian data 80:10:10 yang group-aware, dan hyperparameter tuning berbasis F1-Score kelas Hoaks.

## Penulis

- Iqbal Febryan Santoso (24081010136)
- Alviando Desta Praditya (24081010132)
- Muhammad Ariel Eka Ramadani (24081010137)

Program Studi Informatika, Fakultas Ilmu Komputer, UPN "Veteran" Jawa Timur.

## Hasil Utama

F1-Score kelas Hoaks pada data validasi (2.395 dokumen):

| Model | Kondisi Teks | Baseline | Setelah Tuning |
|---|---|---:|---:|
| Multinomial Naive Bayes | Full Text | 0,9833 | **0,9859** |
| Multinomial Naive Bayes | Preprocessed Text | 0,9833 | **0,9855** |
| Random Forest | Full Text | 0,9869 | 0,9802 |
| Random Forest | Preprocessed Text | 0,9872 | 0,9823 |
| XGBoost | Full Text | **0,9958** | 0,9932 |
| XGBoost | Preprocessed Text | 0,9932 | 0,9920 |

Model terpilih adalah **XGBoost baseline Full Text** (dipilih dari F1-Score validasi, bukan hasil tuning). Model dilatih ulang pada gabungan data latih dan validasi (21.559 dokumen), lalu dievaluasi satu kali pada 2.395 data uji:

| Metrik | Nilai |
|---|---:|
| Accuracy | 0,9967 |
| Precision kelas Hoaks | 0,9958 |
| Recall kelas Hoaks | 0,9975 |
| F1-Score kelas Hoaks | 0,9966 |
| Macro F1-Score | 0,9967 |
| False positive / false negative | 5 / 3 |
| Waktu prediksi | 0,396 detik |

## Dataset

Dataset mentah tidak disertakan di repositori ini karena lisensinya melarang redistribusi publik. Hasil pemrosesan yang dipakai penelitian tersedia di `data/processed/` (cleaned, preprocessed, splits, dan tfidf) untuk keperluan reproduksi non-komersial; lihat [data/processed/README.md](data/processed/README.md).

- Sumber: [Deteksi Berita Hoaks Indo - Dataset](https://www.kaggle.com/datasets/mochamadabdulazis/deteksi-berita-hoaks-indo-dataset) (Kaggle, Mochamad Abdul Azis)
- Lisensi: Custom - Research and Education Only (non-komersial, tanpa redistribusi publik)
- Untuk menjalankan ulang dari data mentah: unduh dari Kaggle, lalu simpan sebagai `data/raw/dataset.csv`

Pembaca dataset memakai delimiter titik koma (;). Pastikan file sesuai versi yang dipakai penelitian: 23.958 baris awal dengan kolom sumber, url, judul, narasi, label, dan clean_text. Setelah dibersihkan: 23.954 dokumen berlabel (12.139 Asli, 11.815 Hoaks).

## Struktur Repositori

~~~
indonesian-hoax-classification/
├── main.py                    # entry point seluruh tahap
├── requirements.txt
├── README.md
├── LICENSE                    # MIT (kode saja)
├── CITATION.cff
├── src/
│   ├── config.py              # path dan konstanta eksperimen
│   ├── data_loader.py         # baca data/raw/dataset.csv
│   ├── data_cleaning.py       # buang label kosong, bentuk full_text
│   ├── preprocessing.py       # case folding, cleaning, Sastrawi
│   ├── data_split.py          # union-find + StratifiedGroupKFold
│   ├── tfidf.py               # TF-IDF fit pada data latih
│   ├── baseline.py            # 6 konfigurasi baseline
│   ├── confusion_matrix.py    # plot dari baseline_results.csv
│   ├── tuning.py              # RandomizedSearchCV
│   ├── final_training.py      # latih ulang XGBoost Full Text
│   └── final_testing.py       # evaluasi sekali pada data uji
├── data/
│   ├── raw/README.md          # petunjuk unduh dataset (tidak disertakan)
│   └── processed/             # cleaned, preprocessed, splits, tfidf
├── models/                    # generated .joblib (tidak di-commit)
├── results/
│   ├── baseline_results.csv
│   ├── tuning_results.csv
│   ├── final_test_metrics.csv
│   ├── final_test_confusion_matrix.csv
│   ├── final_test_classification_report.txt
│   ├── final_test_predictions.csv
│   ├── final_training_summary.csv
│   └── confusion_matrices/*.png
└── docs/
    └── paper.pdf
~~~

## Instalasi

Python 3.11 (sesuai lingkungan penelitian).

~~~bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
~~~

Untuk reproduksi yang persis, kunci versi paket dari lingkungan yang dipakai, misalnya dengan `pip freeze > requirements-lock.txt`.

## Menjalankan Pipeline

Jalankan dari root repositori. Setiap tahap juga bisa dijalankan langsung dengan `python -m src.<modul>`.

| Tahap | Perintah | Output |
|---|---|---|
| 1. Cleaning | `python main.py clean` | data/processed/cleaned_dataset.csv |
| 2. Preprocessing | `python main.py preprocess` | data/processed/preprocessed_dataset.csv |
| 3. Split group-aware | `python main.py split` | data/processed/splits/*.csv |
| 4. TF-IDF | `python main.py tfidf` | data/processed/tfidf/ |
| 5. Baseline | `python main.py baseline` | models/baseline/, results/baseline_results.csv |
| 6. Confusion matrix | `python main.py confusion-matrix` | results/confusion_matrices/ |
| 7. Tuning | `python main.py tuning` | models/tuned/, results/tuning_results.csv |
| 8. Final training | `python main.py final-train` | models/final/, results/final_training_summary.csv |
| 9. Final testing | `python main.py final-test` | results/final_test_* |

Atau jalankan semuanya berurutan:

~~~bash
python main.py all
~~~

Tahap tuning adalah yang paling lama (puluhan menit hingga jam, tergantung CPU).

## Detail Eksperimen

- Dataset awal 23.958 baris; 4 baris tanpa label dikeluarkan; 23.954 dokumen berlabel.
- Pembagian group-aware 80:10:10: 19.164 latih, 2.395 validasi, 2.395 uji. Teks identik dikelompokkan dengan union-find dan StratifiedGroupKFold; tidak ada grup yang muncul di lebih dari satu subset.
- TF-IDF: n-gram (1, 2), max_features 50.000, min_df 2, sublinear_tf True, lowercase True. Vectorizer di-fit hanya pada data latih.
- Baseline: MultinomialNB alpha=1.0; RandomForestClassifier n_estimators=200, max_depth=None, max_features="sqrt"; XGBClassifier n_estimators=200, max_depth=6, learning_rate=0.1.
- Tuning: RandomizedSearchCV 5 fold (StratifiedGroupKFold), metrik F1-Score kelas Hoaks, 20 iterasi untuk Multinomial NB dan 15 iterasi untuk Random Forest dan XGBoost.
- Random seed: 42.

## Catatan Validitas

Seluruh berita Hoaks berasal dari satu sumber (turnbackHoax), sedangkan seluruh berita Asli berasal dari tiga portal (Kompas, Antara, Detik). Label karena itu berkorelasi sempurna dengan sumber berita. Skor tinggi pada dataset ini menunjukkan kemampuan membedakan gaya dan format antarsumber, belum bukti kemampuan mendeteksi hoaks secara umum. Lihat paper untuk analisis lengkap.

## Paper dan Sitasi

Paper tersedia di [docs/paper.pdf](docs/paper.pdf).

~~~bibtex
@article{santoso2026hoaks,
  title   = {Perbandingan Multinomial Naive Bayes, Random Forest, dan XGBoost untuk Klasifikasi Hoaks Indonesia},
  author  = {Santoso, Iqbal Febryan and Praditya, Alviando Desta and Ramadani, Muhammad Ariel Eka},
  journal = {Jurnal Sarjana Teknik Informatika},
  year    = {2026}
}
~~~

## Lisensi

Kode di repositori ini memakai lisensi MIT (lihat [LICENSE](LICENSE)). Lisensi tersebut tidak berlaku untuk dataset; dataset memiliki lisensi terpisah dari Kaggle dan tidak didistribusikan di sini.
