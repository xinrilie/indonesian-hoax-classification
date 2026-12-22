
import re
import pandas as pd

from functools import lru_cache
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import (
    StopWordRemoverFactory
)

from src.config import (
    PROCESSED_DIR,
    CLEANED_DATA_PATH
)



stemmer = StemmerFactory().create_stemmer()

stopword_factory = StopWordRemoverFactory()

stopwords = set(stopword_factory.get_stop_words())

NEGATION_WORDS = {
    "tidak",
    "tak",
    "bukan",
    "belum",
    "jangan",
    "tanpa",
    "enggak",
    "nggak",
    "gak",
    "ga"
}

stopwords = stopwords - NEGATION_WORDS



def clean_text(text):
    """Normalize text for preprocessing."""

    if pd.isna(text):
        return ""

    text = str(text).lower()

    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text
    )

    text = re.sub(
        r"\S+@\S+\.\S+",
        " ",
        text
    )

    text = re.sub(
        r"<[^>]+>",
        " ",
        text
    )

    text = re.sub(
        r"[^\w\s]",
        " ",
        text
    )

    text = text.replace("_", " ")

    text = re.sub(r"\s+", " ", text).strip()

    return text



def tokenize_text(text):
    """Split text into individual tokens."""

    return re.findall(r"\b\w+\b", text)



def remove_stopwords(tokens):
    """Remove Indonesian stopwords while preserving negation."""

    return [
        token for token in tokens
        if token not in stopwords
    ]


def preprocess_text(text):
    """Execute complete preprocessing pipeline."""

    text = clean_text(text)

    tokens = tokenize_text(text)

    tokens = remove_stopwords(tokens)

    # Stem all remaining tokens in one call
    text = " ".join(tokens)

    return stemmer.stem(text)




from tqdm import tqdm


def process_dataset(df):

    if "full_text" not in df.columns:
        raise ValueError(
            "Kolom full_text tidak ditemukan."
        )

    df = df.copy()

    print("=" * 55)
    print("TEXT PREPROCESSING")
    print("=" * 55)
    print(f"Jumlah data: {len(df)}")

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results = []

    checkpoint_path = (
        PROCESSED_DIR / "preprocessing_checkpoint.csv"
    )

    for i, text in enumerate(
        tqdm(
            df["full_text"],
            total=len(df),
            desc="Preprocessing",
            unit="dokumen"
        )
    ):

        results.append(preprocess_text(text))

        # Save checkpoint every 500 documents
        if (i + 1) % 500 == 0:

            checkpoint = df.iloc[:i + 1].copy()
            checkpoint["preprocessed_text"] = results

            checkpoint.to_csv(
                checkpoint_path,
                index=False,
                encoding="utf-8-sig"
            )

    df["preprocessed_text"] = results

    empty_count = (
        df["preprocessed_text"]
        .fillna("")
        .str.strip()
        .eq("")
        .sum()
    )

    duplicate_count = (
        df["preprocessed_text"].duplicated().sum()
    )

    print("\nPREPROCESSING SUMMARY")
    print("=" * 55)
    print(f"Jumlah data: {len(df)}")
    print(f"Teks kosong: {empty_count}")
    print(f"Duplikasi: {duplicate_count}")

    return df




def save_processed_dataset(df):

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        PROCESSED_DIR / "preprocessed_dataset.csv"
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\nDataset tersimpan: {output_path}")



if __name__ == "__main__":

    if not CLEANED_DATA_PATH.exists():
        raise FileNotFoundError(
            "cleaned_dataset.csv tidak ditemukan. "
            "Jalankan data_cleaning.py terlebih dahulu."
        )

    df = pd.read_csv(CLEANED_DATA_PATH)

    processed_df = process_dataset(df)

    print("\nCONTOH HASIL PREPROCESSING")
    print("=" * 55)

    for i in range(min(5, len(processed_df))):

        print(f"\nData ke-{i + 1}")

        print("Full Text:")
        print(processed_df.iloc[i]["full_text"][:500])

        print("\nPreprocessed Text:")
        print(
            processed_df.iloc[i]["preprocessed_text"][:500]
        )

        print("-" * 55)

    save_processed_dataset(processed_df)