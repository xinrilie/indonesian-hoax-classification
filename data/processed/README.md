# Data Terproses

Folder ini memuat turunan dataset yang dipakai dalam eksperimen. Dataset mentah tidak disertakan; untuk menjalankan ulang pipeline dari awal, unduh dataset dari Kaggle sesuai petunjuk di [../raw/README.md](../raw/README.md).

## Isi

| File / folder | Keterangan |
|---|---|
| `cleaned_dataset.csv` | 23.954 dokumen berlabel setelah pembersihan label dan penggabungan teks |
| `preprocessed_dataset.csv` | Hasil case folding, pembersihan, stopword removal, dan stemming Sastrawi |
| `splits/train.csv` | 19.164 dokumen data latih |
| `splits/validation.csv` | 2.395 dokumen data validasi |
| `splits/test.csv` | 2.395 dokumen data uji |
| `tfidf/` | Vectorizer TF-IDF dan matriks fitur untuk kondisi Full Text dan Preprocessed Text |
| `duplicate_records.csv` | Daftar record dengan teks duplikat |
| `preprocessed_duplicate_audit.csv` | Audit duplikat setelah preprocessing |
| `conflicting_records.csv` | Record dengan label bertentangan (kosong) |

`preprocessing_checkpoint.csv` (file sementara untuk melanjutkan preprocessing) tidak di-commit.

## Lisensi dan atribusi

Seluruh isi berita dan hak ciptanya tetap milik sumber asli: TurnBackHoax.id, Antaranews, Kompas, dan Detik.com. Data ini berasal dari [Deteksi Berita Hoaks Indo - Dataset](https://www.kaggle.com/datasets/mochamadabdulazis/deteksi-berita-hoaks-indo-dataset) karya Mochamad Abdul Azis dengan lisensi *Custom - Research and Education Only*. Turunan ini disertakan hanya untuk keperluan riset dan pendidikan non-komersial. Jika kamu pemilik hak cipta dan ingin data dihapus, silakan hubungi penulis repositori.
