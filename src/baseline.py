
import time
import joblib
import pandas as pd

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from xgboost import XGBClassifier


# =====================================================
# CONFIGURATION
# =====================================================

DATA_DIR = Path("data/processed/splits")
MODEL_DIR = Path("models/baseline")
RESULT_DIR = Path("results")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

TEXT_COLUMNS = {
    "Full_Text": "full_text",
    "Preprocessed_Text": "preprocessed_text"
}


# =====================================================
# LOAD DATA
# =====================================================

train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")

print("=" * 60)
print("BASELINE EXPERIMENT")
print("=" * 60)

print("Training data:", len(train_df))
print("Validation data:", len(val_df))


# =====================================================
# VALIDATE INPUT
# =====================================================

required_columns = [
    "full_text",
    "preprocessed_text",
    "label"
]

for column in required_columns:
    if column not in train_df.columns:
        raise ValueError(
            f"Kolom {column} tidak ditemukan di train.csv"
        )

    if column not in val_df.columns:
        raise ValueError(
            f"Kolom {column} tidak ditemukan di validation.csv"
        )

if train_df[required_columns].isna().any().any():
    raise ValueError("Terdapat missing value pada training data.")

if val_df[required_columns].isna().any().any():
    raise ValueError("Terdapat missing value pada validation data.")


# =====================================================
# BASELINE MODEL CONFIGURATION
# =====================================================

models = {
    "MultinomialNB": MultinomialNB(
        alpha=1.0
    ),

    "RandomForest": RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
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
        n_jobs=-1
    )
}


# =====================================================
# TF-IDF CONFIGURATION
# =====================================================

def create_pipeline(classifier):

    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
                max_features=50000,
                min_df=2,
                sublinear_tf=True
            )
        ),
        (
            "classifier",
            classifier
        )
    ])


# =====================================================
# EXPERIMENT
# =====================================================

results = []

for text_name, text_column in TEXT_COLUMNS.items():

    X_train = train_df[text_column].astype(str)
    y_train = train_df["label"].astype(int)

    X_val = val_df[text_column].astype(str)
    y_val = val_df["label"].astype(int)

    for model_name, classifier in models.items():

        experiment_name = f"{model_name}_{text_name}"

        print("\n" + "=" * 60)
        print("EXPERIMENT:", experiment_name)
        print("=" * 60)

        pipeline = create_pipeline(classifier)

        # Training
        start_train = time.perf_counter()

        pipeline.fit(X_train, y_train)

        train_time = time.perf_counter() - start_train

        # Prediction
        start_inference = time.perf_counter()

        y_pred = pipeline.predict(X_val)

        inference_time = (
            time.perf_counter() - start_inference
        )

        # Evaluation
        accuracy = accuracy_score(y_val, y_pred)

        precision = precision_score(
            y_val,
            y_pred,
            pos_label=1,
            zero_division=0
        )

        recall = recall_score(
            y_val,
            y_pred,
            pos_label=1,
            zero_division=0
        )

        f1 = f1_score(
            y_val,
            y_pred,
            pos_label=1,
            zero_division=0
        )

        macro_f1 = f1_score(
            y_val,
            y_pred,
            average="macro",
            zero_division=0
        )

        cm = confusion_matrix(
            y_val,
            y_pred,
            labels=[0, 1]
        )

        print("Accuracy:", round(accuracy, 4))
        print("Precision Hoaks:", round(precision, 4))
        print("Recall Hoaks:", round(recall, 4))
        print("F1 Hoaks:", round(f1, 4))
        print("Macro F1:", round(macro_f1, 4))

        print("\nConfusion Matrix:")
        print(cm)

        print("\nTraining time:", round(train_time, 2), "seconds")
        print("Inference time:", round(inference_time, 2), "seconds")

        # Save pipeline
        model_path = MODEL_DIR / f"{experiment_name}.joblib"

        joblib.dump(pipeline, model_path)

        results.append({
            "model": model_name,
            "text_condition": text_name,
            "accuracy": accuracy,
            "precision_hoaks": precision,
            "recall_hoaks": recall,
            "f1_hoaks": f1,
            "macro_f1": macro_f1,
            "train_time_seconds": train_time,
            "inference_time_seconds": inference_time,
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1])
        })


# =====================================================
# SAVE RESULTS
# =====================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    RESULT_DIR / "baseline_results.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 60)
print("BASELINE EXPERIMENT COMPLETED")
print("=" * 60)

print(
    results_df[
        [
            "model",
            "text_condition",
            "accuracy",
            "f1_hoaks",
            "macro_f1",
            "train_time_seconds"
        ]
    ].to_string(index=False)
)

print("\nResults saved:", RESULT_DIR / "baseline_results.csv")
print("Models saved:", MODEL_DIR.resolve())
