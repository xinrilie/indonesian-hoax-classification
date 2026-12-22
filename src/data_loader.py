
import pandas as pd

from src.config import RAW_DATA_PATH


def load_dataset():
    """Load the original dataset."""

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {RAW_DATA_PATH}"
        )

    df = pd.read_csv(RAW_DATA_PATH, delimiter=';')

    print("=" * 50)
    print("DATASET LOADED")
    print("=" * 50)

    print(f"Jumlah baris : {df.shape[0]}")
    print(f"Jumlah kolom : {df.shape[1]}")
    print(f"Kolom        : {list(df.columns)}")

    return df


def inspect_basic(df):
    """Display basic dataset information."""

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nLabel Distribution:")
    print(df["label"].value_counts(dropna=False))

    print("\nDataset Information:")
    print(df.info())


if __name__ == "__main__":
    df = load_dataset()
    inspect_basic(df)
