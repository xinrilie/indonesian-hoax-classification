
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold


# =====================================================
# CONFIGURATION
# =====================================================

DATA_PATH = Path("data/processed/preprocessed_dataset.csv")
OUTPUT_DIR = Path("data/processed/splits")

RANDOM_STATE = 42
N_SPLITS = 10

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# UNION FIND
# =====================================================

class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a, b):
        root_a = self.find(a)
        root_b = self.find(b)

        if root_a == root_b:
            return

        if self.rank[root_a] < self.rank[root_b]:
            root_a, root_b = root_b, root_a

        self.parent[root_b] = root_a

        if self.rank[root_a] == self.rank[root_b]:
            self.rank[root_a] += 1


# =====================================================
# GROUP DUPLICATE TEXTS
# =====================================================

def create_duplicate_groups(df):

    uf = UnionFind(len(df))

    text_columns = [
        "clean_text",
        "full_text",
        "preprocessed_text"
    ]

    for column in text_columns:

        if column not in df.columns:
            raise ValueError(
                f"Kolom {column} tidak ditemukan."
            )

        # Normalisasi ringan untuk identitas teks
        values = (
            df[column]
            .fillna("")
            .astype(str)
            .str.strip()
        )

        first_seen = {}

        for index, value in enumerate(values):

            if not value:
                continue

            if value in first_seen:
                uf.union(index, first_seen[value])
            else:
                first_seen[value] = index

    groups = [
        uf.find(i)
        for i in range(len(df))
    ]

    return pd.Series(groups, index=df.index)


# =====================================================
# GROUP-AWARE SPLITTING
# =====================================================

def create_splits(df):

    df = df.reset_index(drop=True).copy()

    df["group_id"] = create_duplicate_groups(df)

    # Pastikan satu grup hanya memiliki satu label
    label_counts = (
        df.groupby("group_id")["label"]
        .nunique()
    )

    if (label_counts > 1).any():
        raise ValueError(
            "Ditemukan grup duplikasi dengan konflik label."
        )

    print("\nDUPLICATE GROUP INFORMATION")
    print("Jumlah dokumen:", len(df))
    print("Jumlah grup:", df["group_id"].nunique())
    print(
        "Dokumen dalam grup duplikat:",
        df["group_id"].duplicated(keep=False).sum()
    )

    # 10 fold: setiap fold kurang lebih 10%
    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    folds = list(
        splitter.split(
            df,
            y=df["label"],
            groups=df["group_id"]
        )
    )

    # Cari fold testing yang mendekati distribusi kelas
    # dan ukuran 10% dataset.
    target_size = len(df) / N_SPLITS
    best_fold = None
    best_score = float("inf")

    for fold_index, (_, test_idx) in enumerate(folds):

        candidate = df.iloc[test_idx]

        size_error = abs(
            len(candidate) - target_size
        ) / target_size

        distribution = candidate["label"].value_counts(
            normalize=True
        )

        overall = df["label"].value_counts(
            normalize=True
        )

        class_error = sum(
            abs(
                distribution.get(label, 0)
                - overall.get(label, 0)
            )
            for label in [0, 1]
        )

        score = size_error + class_error

        if score < best_score:
            best_score = score
            best_fold = fold_index

    test_idx = folds[best_fold][1]

    test_df = df.iloc[test_idx].copy()
    remaining_df = df.drop(test_idx).copy()

    # Bagi sisa data menjadi train 80% dan validation 10%
    # menggunakan 9 fold pada sisa data.
    second_splitter = StratifiedGroupKFold(
        n_splits=9,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    second_folds = list(
        second_splitter.split(
            remaining_df,
            y=remaining_df["label"],
            groups=remaining_df["group_id"]
        )
    )

    target_val_size = len(df) * 0.10
    best_fold = None
    best_score = float("inf")

    for fold_index, (_, val_idx) in enumerate(second_folds):

        candidate = remaining_df.iloc[val_idx]

        size_error = abs(
            len(candidate) - target_val_size
        ) / target_val_size

        distribution = candidate["label"].value_counts(
            normalize=True
        )

        overall = df["label"].value_counts(
            normalize=True
        )

        class_error = sum(
            abs(
                distribution.get(label, 0)
                - overall.get(label, 0)
            )
            for label in [0, 1]
        )

        score = size_error + class_error

        if score < best_score:
            best_score = score
            best_fold = fold_index

    val_idx = second_folds[best_fold][1]

    validation_df = remaining_df.iloc[val_idx].copy()
    train_df = remaining_df.drop(
        index=validation_df.index
    ).copy()

    return train_df, validation_df, test_df


# =====================================================
# VALIDATE SPLIT
# =====================================================

def validate_splits(train, validation, test):

    train_groups = set(train["group_id"])
    val_groups = set(validation["group_id"])
    test_groups = set(test["group_id"])

    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)

    print("\nSPLIT VALIDATION")

    for name, subset in [
        ("TRAIN", train),
        ("VALIDATION", validation),
        ("TEST", test)
    ]:

        print(f"\n{name}")
        print("Jumlah data:", len(subset))
        print(
            "Persentase:",
            round(len(subset) / (
                len(train) + len(validation) + len(test)
            ) * 100, 2),
            "%"
        )

        print(
            "Distribusi label:\n",
            subset["label"].value_counts()
        )

    print("\nGROUP LEAKAGE CHECK: PASSED")


# =====================================================
# MAIN
# =====================================================

def main():

    df = pd.read_csv(DATA_PATH)

    if df["label"].isna().any():
        raise ValueError("Masih terdapat label kosong.")

    if not set(df["label"].unique()).issubset({0, 1}):
        raise ValueError("Label harus berupa 0 dan 1.")

    train, validation, test = create_splits(df)

    validate_splits(train, validation, test)

    # group_id hanya diperlukan untuk proses split dan audit.
    # Kolom ini tetap disimpan untuk keperluan eksperimen.
    train.to_csv(
        OUTPUT_DIR / "train.csv",
        index=False,
        encoding="utf-8-sig"
    )

    validation.to_csv(
        OUTPUT_DIR / "validation.csv",
        index=False,
        encoding="utf-8-sig"
    )

    test.to_csv(
        OUTPUT_DIR / "test.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nSPLIT FILES SAVED")
    print(OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
