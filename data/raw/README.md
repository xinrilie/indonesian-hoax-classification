# Dataset

Dataset tidak disertakan di repositori ini karena lisensinya melarang redistribusi publik.

- Sumber: Deteksi Berita Hoaks Indo - Dataset (Kaggle)
  https://www.kaggle.com/datasets/mochamadabdulazis/deteksi-berita-hoaks-indo-dataset
- Pembuat: Mochamad Abdul Azis
- Lisensi: Custom - Research and Education Only (non-komersial, tanpa redistribusi publik)
- Sumber berita: TurnBackHoax.id, Antaranews, Kompas, Detik.com

## Cara menyiapkan

1. Unduh dataset dari tautan Kaggle di atas.
2. Simpan file CSV sebagai data/raw/dataset.csv.
3. File harus memakai delimiter titik koma (;) dan memuat kolom sumber, url, judul, narasi, label, serta clean_text.

Proses cleaning dan preprocessing akan membuat turunan dataset di data/processed/. Folder tersebut juga tidak ikut di-commit.
