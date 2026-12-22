import time
import joblib
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
)

DATA_DIR = Path("data/processed/splits")
MODEL_PATH = Path("models/final/XGBoost_Baseline_Full_Text_Final.joblib")
RESULT_DIR = Path("results")

TEXT_COLUMN = "full_text"
LABEL_COLUMN = "label"
POSITIVE_LABEL = 1  # 1 = Hoaks

PREDICTIONS_PATH = RESULT_DIR / "final_test_predictions.csv"
METRICS_PATH = RESULT_DIR / "final_test_metrics.csv"
CONFUSION_MATRIX_PATH = RESULT_DIR / "final_test_confusion_matrix.csv"
REPORT_PATH = RESULT_DIR / "final_test_classification_report.txt"


def main():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("FINAL TESTING - XGBoost Baseline Full Text")
    print("=" * 65)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Final model not found: {MODEL_PATH}. "
            "Run final_training.py successfully first."
        )

    test_path = DATA_DIR / "test.csv"
    if not test_path.exists():
        raise FileNotFoundError(f"Test dataset not found: {test_path}")

    test_df = pd.read_csv(test_path)

    required_columns = [TEXT_COLUMN, LABEL_COLUMN]
    missing = [c for c in required_columns if c not in test_df.columns]
    if missing:
        raise ValueError(f"Missing required columns in test.csv: {missing}")
    if test_df[required_columns].isna().any().any():
        raise ValueError("Missing values found in full_text or label.")

    y_test = test_df[LABEL_COLUMN].astype(int)
    if not set(y_test.unique()).issubset({0, 1}):
        raise ValueError("Label must contain only 0 and 1.")

    X_test = test_df[TEXT_COLUMN].astype(str)

    print(f"Loading model: {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)

    print(f"Test samples: {len(test_df):,}")
    print("\nRunning predictions...")
    start = time.perf_counter()
    y_pred = model.predict(X_test)
    prediction_time = time.perf_counter() - start

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, pos_label=POSITIVE_LABEL, zero_division=0)
    recall = recall_score(y_test, y_pred, pos_label=POSITIVE_LABEL, zero_division=0)
    f1_hoaks = f1_score(y_test, y_pred, pos_label=POSITIVE_LABEL, zero_division=0)
    macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    predictions_df = pd.DataFrame({
        "actual_label": y_test.reset_index(drop=True),
        "predicted_label": pd.Series(y_pred).astype(int),
    })
    predictions_df["actual_class"] = predictions_df["actual_label"].map(
        {0: "Non-Hoaks", 1: "Hoaks"}
    )
    predictions_df["predicted_class"] = predictions_df["predicted_label"].map(
        {0: "Non-Hoaks", 1: "Hoaks"}
    )
    predictions_df.to_csv(PREDICTIONS_PATH, index=False)

    metrics_df = pd.DataFrame([{
        "model": "XGBoost Baseline Full Text",
        "test_samples": len(test_df),
        "accuracy": accuracy,
        "precision_hoaks": precision,
        "recall_hoaks": recall,
        "f1_hoaks": f1_hoaks,
        "macro_f1": macro_f1,
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
        "prediction_time_seconds": prediction_time,
    }])
    metrics_df.to_csv(METRICS_PATH, index=False)

    cm_df = pd.DataFrame(
        cm,
        index=["Actual Non-Hoaks", "Actual Hoaks"],
        columns=["Predicted Non-Hoaks", "Predicted Hoaks"],
    )
    cm_df.to_csv(CONFUSION_MATRIX_PATH)

    report = classification_report(
        y_test, y_pred, labels=[0, 1],
        target_names=["Non-Hoaks", "Hoaks"],
        digits=6, zero_division=0,
    )
    REPORT_PATH.write_text(report, encoding="utf-8")

    print("\n" + "=" * 65)
    print("FINAL TEST RESULTS")
    print("=" * 65)
    print(f"Accuracy          : {accuracy:.6f}")
    print(f"Precision (Hoaks) : {precision:.6f}")
    print(f"Recall (Hoaks)    : {recall:.6f}")
    print(f"F1-Score (Hoaks)  : {f1_hoaks:.6f}")
    print(f"Macro F1-Score    : {macro_f1:.6f}")

    print("\nConfusion Matrix")
    print("Rows = Actual class | Columns = Predicted class")
    print(cm_df.to_string())

    print("\nClassification Report")
    print(report)
    print(f"Prediction time   : {prediction_time:.4f} seconds")

    print("\nSaved files:")
    print(f"Predictions       : {PREDICTIONS_PATH.resolve()}")
    print(f"Metrics           : {METRICS_PATH.resolve()}")
    print(f"Confusion matrix  : {CONFUSION_MATRIX_PATH.resolve()}")
    print(f"Classification    : {REPORT_PATH.resolve()}")

    print("\nTest set was used only for final evaluation.")
    print("No training, tuning, or threshold adjustment was performed.")


if __name__ == "__main__":
    main()
