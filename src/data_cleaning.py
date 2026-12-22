
import pandas as pd

from src.config import (
    TEXT_COLUMNS,
    LABEL_COLUMN,
    LABEL_MAPPING,
    PROCESSED_DIR,
    CLEANED_DATA_PATH
)

from src.data_loader import load_dataset


def clean_dataset(df):
    """Clean dataset without removing duplicate text records."""

    print("\n" + "=" * 50)
    print("DATA CLEANING")
    print("=" * 50)

    initial_rows = len(df)

    # 1. Remove records without labels
    df = df.dropna(subset=[LABEL_COLUMN]).copy()

    # 2. Validate label values
    df[LABEL_COLUMN] = pd.to_numeric(
        df[LABEL_COLUMN],
        errors="raise"
    )

    valid_labels = set(LABEL_MAPPING.keys())

    invalid_labels = set(df[LABEL_COLUMN].unique()) - valid_labels

    if invalid_labels:
        raise ValueError(
            f"Label tidak valid ditemukan: {invalid_labels}"
        )

    df[LABEL_COLUMN] = df[LABEL_COLUMN].astype(int)

    # 3. Combine title and narrative
    for column in TEXT_COLUMNS:
        df[column] = df[column].fillna("").astype(str)

    df["full_text"] = (
        df["judul"].str.strip() + " " +
        df["narasi"].str.strip()
    ).str.strip()

    # 4. Remove records without any text
    df["full_text"] = df["full_text"].str.replace(
        r"\s+",
        " ",
        regex=True
    ).str.strip()

    df = df[df["full_text"] != ""].copy()

    # 5. Add readable label names
    df["label_name"] = df[LABEL_COLUMN].map(LABEL_MAPPING)

    # Reset index
    df = df.reset_index(drop=True)

    print(f"Baris awal       : {initial_rows}")
    print(f"Baris setelah    : {len(df)}")
    print(f"Baris dihapus    : {initial_rows - len(df)}")

    print("\nDistribusi label:")
    print(df["label_name"].value_counts())

    print("\nJumlah teks kosong:")
    print((df["full_text"] == "").sum())

    print("\nJumlah duplikasi full_text:")
    print(df["full_text"].duplicated().sum())

    return df


def save_cleaned_dataset(df):
    """Save cleaned dataset."""

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        CLEANED_DATA_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\nDataset tersimpan: {CLEANED_DATA_PATH}")


if __name__ == "__main__":
    raw_df = load_dataset()

    cleaned_df = clean_dataset(raw_df)

    save_cleaned_dataset(cleaned_df)
