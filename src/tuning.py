import time
import joblib
import pandas as pd

from pathlib import Path
from scipy.stats import randint, loguniform, uniform

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold, RandomizedSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,
    make_scorer
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


# =====================================================
# CONFIGURATION
# =====================================================
DATA_DIR = Path("data/processed/splits")
MODEL_DIR = Path("models/tuned")
RESULT_DIR = Path("results")
CHECKPOINT_DIR = RESULT_DIR / "tuning_checkpoints"

for directory in (MODEL_DIR, RESULT_DIR, CHECKPOINT_DIR):
    directory.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
CV_FOLDS = 5

TEXT_COLUMNS = {
    "Full_Text": "full_text",
    "Preprocessed_Text": "preprocessed_text"
}

N_ITER = {
    "MultinomialNB": 20,
    "RandomForest": 15,
    "XGBoost": 15
}

CHECKPOINT_FILE = CHECKPOINT_DIR / "tuning_checkpoint.csv"
FINAL_RESULTS_FILE = RESULT_DIR / "tuning_results.csv"


# =====================================================
# LOAD DATA
# =====================================================
train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")

print("=" * 70)
print("HYPERPARAMETER TUNING")
print("=" * 70)
print("Training data:", len(train_df))
print("Validation data:", len(val_df))


# =====================================================
# VALIDATE INPUTS
# =====================================================
required_columns = ["full_text", "preprocessed_text", "label", "group_id"]

for column in required_columns:
    if column not in train_df.columns:
        raise ValueError(f"Kolom {column} tidak ditemukan di train.csv")
    if column not in val_df.columns:
        raise ValueError(f"Kolom {column} tidak ditemukan di validation.csv")

if train_df[required_columns].isna().any().any():
    raise ValueError("Missing value ditemukan di train.csv")

if val_df[required_columns].isna().any().any():
    raise ValueError("Missing value ditemukan di validation.csv")

train_groups = set(train_df["group_id"])
val_groups = set(val_df["group_id"])
overlap_groups = train_groups.intersection(val_groups)

if overlap_groups:
    raise ValueError(f"GROUP LEAKAGE DETECTED: {len(overlap_groups)} grup overlap.")

print("Group leakage check: PASSED")


# =====================================================
# CV & SCORING
# =====================================================
cv = StratifiedGroupKFold(
    n_splits=CV_FOLDS,
    shuffle=True,
    random_state=RANDOM_STATE
)

f1_hoaks_scorer = make_scorer(f1_score, pos_label=1, zero_division=0)


# =====================================================
# PIPELINE
# =====================================================
def create_pipeline(classifier):
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            max_features=50000,
            min_df=2,
            sublinear_tf=True
        )),
        ("classifier", classifier)
    ])


# =====================================================
# MODELS
# =====================================================
def create_model(model_name):
    if model_name == "MultinomialNB":
        return MultinomialNB()

    if model_name == "RandomForest":
        return RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

    if model_name == "XGBoost":
        return XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=4
        )

    raise ValueError(f"Model tidak dikenal: {model_name}")


# =====================================================
# SEARCH SPACES
# =====================================================
SEARCH_SPACES = {
    "MultinomialNB": {
        "classifier__alpha": loguniform(1e-3, 10),
        "classifier__fit_prior": [True, False]
    },
    "RandomForest": {
        "classifier__n_estimators": randint(100, 501),
        "classifier__max_depth": [None, 10, 20, 30, 50],
        "classifier__min_samples_split": randint(2, 11),
        "classifier__min_samples_leaf": randint(1, 5),
        "classifier__max_features": ["sqrt", "log2", 0.3, 0.5]
    },
    "XGBoost": {
        "classifier__n_estimators": randint(100, 501),
        "classifier__max_depth": randint(3, 10),
        "classifier__learning_rate": loguniform(0.01, 0.3),
        "classifier__subsample": uniform(0.6, 0.4),
        "classifier__colsample_bytree": uniform(0.6, 0.4),
        "classifier__reg_lambda": loguniform(0.1, 10),
        "classifier__min_child_weight": randint(1, 10)
    }
}


# =====================================================
# EVALUATION
# =====================================================
def evaluate_model(model, X_val, y_val):
    y_pred = model.predict(X_val)
    cm = confusion_matrix(y_val, y_pred, labels=[0, 1])

    return {
        "accuracy": accuracy_score(y_val, y_pred),
        "precision_hoaks": precision_score(y_val, y_pred, pos_label=1, zero_division=0),
        "recall_hoaks": recall_score(y_val, y_pred, pos_label=1, zero_division=0),
        "f1_hoaks": f1_score(y_val, y_pred, pos_label=1, zero_division=0),
        "macro_f1": f1_score(y_val, y_pred, average="macro", zero_division=0),
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1])
    }


# =====================================================
# CHECKPOINT / RESUME HELPERS
# =====================================================
def load_checkpoint():
    if CHECKPOINT_FILE.exists():
        checkpoint_df = pd.read_csv(CHECKPOINT_FILE)
        print(f"Checkpoint ditemukan: {len(checkpoint_df)} eksperimen tercatat.")
        return checkpoint_df
    return pd.DataFrame()


def save_results(results_df):
    # Save checkpoint and final summary after each completed experiment.
    results_df.to_csv(CHECKPOINT_FILE, index=False, encoding="utf-8-sig")
    results_df.to_csv(FINAL_RESULTS_FILE, index=False, encoding="utf-8-sig")


def experiment_is_complete(experiment_name, checkpoint_df):
    model_path = MODEL_DIR / f"{experiment_name}.joblib"
    cv_results_path = CHECKPOINT_DIR / f"{experiment_name}_cv_results.csv"

    if checkpoint_df.empty:
        return False

    recorded = checkpoint_df[
        checkpoint_df["experiment_name"] == experiment_name
    ]

    return (
        not recorded.empty
        and model_path.exists()
        and cv_results_path.exists()
    )


# =====================================================
# RUN TUNING WITH RESUME
# =====================================================
results_df = load_checkpoint()

# Keep only rows whose model and CV-result files still exist.
if not results_df.empty:
    valid_rows = []
    for _, saved_row in results_df.iterrows():
        exp_name = saved_row["experiment_name"]
        model_file = MODEL_DIR / f"{exp_name}.joblib"
        cv_file = CHECKPOINT_DIR / f"{exp_name}_cv_results.csv"
        if model_file.exists() and cv_file.exists():
            valid_rows.append(saved_row)

    results_df = pd.DataFrame(valid_rows)
    save_results(results_df)

for text_name, text_column in TEXT_COLUMNS.items():
    X_train = train_df[text_column].astype(str)
    y_train = train_df["label"].astype(int)
    groups = train_df["group_id"]

    X_val = val_df[text_column].astype(str)
    y_val = val_df["label"].astype(int)

    for model_name in SEARCH_SPACES:
        experiment_name = f"{model_name}_{text_name}"

        if experiment_is_complete(experiment_name, results_df):
            print(f"\n[SKIP] Sudah selesai: {experiment_name}")
            continue

        print("\n" + "=" * 70)
        print("EXPERIMENT:", experiment_name)
        print("=" * 70)

        pipeline = create_pipeline(create_model(model_name))

        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=SEARCH_SPACES[model_name],
            n_iter=N_ITER[model_name],
            scoring=f1_hoaks_scorer,
            cv=cv,
            refit=True,
            random_state=RANDOM_STATE,
            n_jobs=1,
            verbose=2,
            return_train_score=True
        )

        start_tuning = time.perf_counter()
        search.fit(X_train, y_train, groups=groups)
        tuning_time = time.perf_counter() - start_tuning

        best_model = search.best_estimator_
        validation_metrics = evaluate_model(best_model, X_val, y_val)

        model_path = MODEL_DIR / f"{experiment_name}.joblib"
        cv_results_path = CHECKPOINT_DIR / f"{experiment_name}_cv_results.csv"

        joblib.dump(best_model, model_path)
        pd.DataFrame(search.cv_results_).to_csv(
            cv_results_path, index=False, encoding="utf-8-sig"
        )

        result = {
            "experiment_name": experiment_name,
            "model": model_name,
            "text_condition": text_name,
            "best_cv_f1_hoaks": search.best_score_,
            "best_params": str(search.best_params_),
            "tuning_time_seconds": tuning_time,
            **validation_metrics
        }

        results_df = pd.concat(
            [results_df, pd.DataFrame([result])],
            ignore_index=True
        )
        save_results(results_df)

        print("\nBEST PARAMETERS:")
        print(search.best_params_)
        print("Best CV F1 Hoaks:", round(search.best_score_, 6))
        print("\nVALIDATION RESULTS:")
        for metric, value in validation_metrics.items():
            print(f"{metric}: {value}")
        print("Tuning time:", round(tuning_time, 2), "seconds")
        print("Model saved:", model_path)
        print("Checkpoint updated:", CHECKPOINT_FILE)


# =====================================================
# FINAL SUMMARY
# =====================================================
print("\n" + "=" * 70)
print("TUNING PROCESS FINISHED / ALL COMPLETED EXPERIMENTS RECORDED")
print("=" * 70)

if not results_df.empty:
    display_columns = [
        "model", "text_condition", "best_cv_f1_hoaks",
        "f1_hoaks", "macro_f1", "tuning_time_seconds"
    ]
    print(results_df[display_columns].to_string(index=False))

print("\nResults:", FINAL_RESULTS_FILE)
print("Models:", MODEL_DIR.resolve())
print("CV result files:", CHECKPOINT_DIR.resolve())
print("Resume checkpoint:", CHECKPOINT_FILE)
