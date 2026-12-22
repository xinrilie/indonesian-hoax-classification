
import joblib
import pandas as pd

from pathlib import Path
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer


# =====================================================
# CONFIGURATION
# =====================================================

DATA_DIR = Path("data/processed/splits")
OUTPUT_DIR = Path("data/processed/tfidf")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TEXT_COLUMNS = {
    "full_text": "Full_Text",
    "preprocessed_text": "Preprocessed_Text"
}

TFIDF_CONFIG = {
    "ngram_range": (1, 2),
    "max_features": 50000,
    "min_df": 2,
    "sublinear_tf": True,
    "lowercase": True
}


# =====================================================
# LOAD DATA
# =====================================================

def load_data():

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "validation.csv")

    print("=" * 60)
    print("TF-IDF FEATURE EXTRACTION")
    print("=" * 60)

    print("Training documents:", len(train_df))
    print("Validation documents:", len(val_df))

    return train_df, val_df


# =====================================================
# VALIDATE DATA
# =====================================================

def validate_data(train_df, val_df):

    for column in TEXT_COLUMNS:

        for name, df in [
            ("Training", train_df),
            ("Validation", val_df)
        ]:

            if column not in df.columns:
                raise ValueError(
                    f"Kolom {column} tidak ditemukan di {name}."
                )

            if df[column].isna().any():
                raise ValueError(
                    f"Missing value ditemukan di {name}: {column}"
                )

            if df[column].astype(str).str.strip().eq("").any():
                raise ValueError(
                    f"Teks kosong ditemukan di {name}: {column}"
                )


# =====================================================
# TF-IDF PROCESS
# =====================================================

def process_tfidf(train_df, val_df, column, name):

    print("\n" + "=" * 60)
    print("PROCESSING:", name)
    print("=" * 60)

    X_train_text = train_df[column].astype(str)
    X_val_text = val_df[column].astype(str)

    vectorizer = TfidfVectorizer(**TFIDF_CONFIG)

    # Fit hanya menggunakan training
    X_train = vectorizer.fit_transform(X_train_text)

    # Validation hanya ditransformasikan
    X_val = vectorizer.transform(X_val_text)

    print("Training matrix shape:", X_train.shape)
    print("Validation matrix shape:", X_val.shape)

    print("Vocabulary size:", len(vectorizer.vocabulary_))
    print("Non-zero training features:", X_train.nnz)
    print("Non-zero validation features:", X_val.nnz)

    # Simpan sparse matrices
    save_npz(
        OUTPUT_DIR / f"X_train_{name}.npz",
        X_train
    )

    save_npz(
        OUTPUT_DIR / f"X_val_{name}.npz",
        X_val
    )

    # Simpan vectorizer
    joblib.dump(
        vectorizer,
        OUTPUT_DIR / f"vectorizer_{name}.joblib"
    )

    print("Saved successfully:", name)


# =====================================================
# MAIN
# =====================================================

def main():

    train_df, val_df = load_data()

    validate_data(train_df, val_df)

    for column, name in TEXT_COLUMNS.items():

        process_tfidf(
            train_df,
            val_df,
            column,
            name
        )

    print("\n" + "=" * 60)
    print("TF-IDF EXTRACTION COMPLETED")
    print("=" * 60)

    print("Output directory:", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
