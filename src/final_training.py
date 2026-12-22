import time
import joblib
import pandas as pd

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from xgboost import XGBClassifier

# =====================================================
# CONFIGURATION
# =====================================================
DATA_DIR = Path("data/processed/splits")
MODEL_DIR = Path("models/final")
RESULT_DIR = Path("results")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEXT_COLUMN = "full_text"

MODEL_NAME = "XGBoost_Baseline_Full_Text_Final"
MODEL_PATH = MODEL_DIR / f"{MODEL_NAME}.joblib"
SUMMARY_PATH = RESULT_DIR / "final_training_summary.csv"

# =====================================================
# LOAD SPLITS
# =====================================================
train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")

print("=" * 70)
print("FINAL TRAINING - XGBOOST BASELINE FULL TEXT")
print("=" * 70)
print(f"Train rows      : {len(train_df):,}")
print(f"Validation rows : {len(val_df):,}")
print(f"Test rows      : {len(test_df):,} (reserved; not used for fitting)")

# =====================================================
# VALIDATE INPUTS AND SPLIT INTEGRITY
# =====================================================
required_columns = [TEXT_COLUMN, "label", "group_id"]
for split_name, split_df in {
    "train": train_df,
    "validation": val_df,
    "test": test_df,
}.items():
    missing_columns = [c for c in required_columns if c not in split_df.columns]
    if missing_columns:
        raise ValueError(f"Kolom wajib tidak ditemukan di {split_name}.csv: {missing_columns}")
    if split_df[required_columns].isna().any().any():
        raise ValueError(f"Missing value ditemukan pada kolom wajib di {split_name}.csv")
    if not set(split_df["label"].astype(int).unique()).issubset({0, 1}):
        raise ValueError(f"Label selain 0 dan 1 ditemukan di {split_name}.csv")

train_groups = set(train_df["group_id"])
val_groups = set(val_df["group_id"])
test_groups = set(test_df["group_id"])

if train_groups & val_groups:
    raise ValueError("Group leakage: train dan validation memiliki group_id overlap.")
if train_groups & test_groups:
    raise ValueError("Group leakage: train dan test memiliki group_id overlap.")
if val_groups & test_groups:
    raise ValueError("Group leakage: validation dan test memiliki group_id overlap.")

print("Group leakage check (train/validation/test): PASSED")

# =====================================================
# COMBINE TRAIN + VALIDATION (90%)
# =====================================================
final_train_df = pd.concat([train_df, val_df], ignore_index=True)
X_final = final_train_df[TEXT_COLUMN].astype(str)
y_final = final_train_df["label"].astype(int)

print(f"\nFinal training rows: {len(final_train_df):,}")
print("Final training label distribution:")
print(y_final.value_counts().sort_index().to_string())

# =====================================================
# BUILD PIPELINE - SAME TF-IDF AND BASELINE XGBOOST SETTINGS
# =====================================================
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        max_features=50000,
        min_df=2,
        sublinear_tf=True,
    )),
    ("classifier", XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=1.0,
        colsample_bytree=1.0,
        reg_lambda=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )),
])

# =====================================================
# FINAL TRAINING
# =====================================================
print("\nStarting final model fitting...")
start_time = time.perf_counter()
pipeline.fit(X_final, y_final)
training_time = time.perf_counter() - start_time

# Save complete fitted pipeline (TF-IDF + XGBoost)
joblib.dump(pipeline, MODEL_PATH)

# =====================================================
# SAVE TRAINING SUMMARY
# =====================================================
summary = pd.DataFrame([{
    "model_name": MODEL_NAME,
    "selected_configuration": "Baseline",
    "text_condition": "Full_Text",
    "text_column": TEXT_COLUMN,
    "training_rows": len(final_train_df),
    "training_label_0": int((y_final == 0).sum()),
    "training_label_1": int((y_final == 1).sum()),
    "test_rows_reserved": len(test_df),
    "tfidf_lowercase": True,
    "tfidf_ngram_range": "(1, 2)",
    "tfidf_max_features": 50000,
    "tfidf_min_df": 2,
    "tfidf_sublinear_tf": True,
    "xgb_n_estimators": 200,
    "xgb_max_depth": 6,
    "xgb_learning_rate": 0.1,
    "xgb_subsample": 1.0,
    "xgb_colsample_bytree": 1.0,
    "xgb_reg_lambda": 1.0,
    "xgb_objective": "binary:logistic",
    "xgb_eval_metric": "logloss",
    "xgb_tree_method": "hist",
    "random_state": RANDOM_STATE,
    "training_time_seconds": training_time,
    "model_path": str(MODEL_PATH),
}])
summary.to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")

print("\n" + "=" * 70)
print("FINAL TRAINING COMPLETED")
print("=" * 70)
print(f"Training time : {training_time:.2f} seconds")
print(f"Model saved  : {MODEL_PATH.resolve()}")
print(f"Summary saved: {SUMMARY_PATH.resolve()}")
print("Test set has NOT been used for training or model selection.")
