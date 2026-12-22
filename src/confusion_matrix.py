import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# =====================================================
# CONFIGURATION
# =====================================================

RESULT_DIR = Path("results")
OUTPUT_DIR = RESULT_DIR / "confusion_matrices"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = RESULT_DIR / "baseline_results.csv"

# =====================================================
# LOAD RESULTS
# =====================================================

df = pd.read_csv(CSV_PATH)

required_columns = [
    "model",
    "text_condition",
    "tn",
    "fp",
    "fn",
    "tp"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Kolom {column} tidak ditemukan dalam CSV.")

print("=" * 60)
print("BASELINE CONFUSION MATRIX")
print("=" * 60)

# =====================================================
# GENERATE CONFUSION MATRIX PLOTS
# =====================================================

for _, row in df.iterrows():

    model_name = row["model"]
    text_condition = row["text_condition"]

    # Confusion matrix
    cm = [
        [int(row["tn"]), int(row["fp"])],
        [int(row["fn"]), int(row["tp"])]
    ]

    print("\n" + "=" * 50)
    print(f"MODEL: {model_name}")
    print(f"TEXT: {text_condition}")
    print("=" * 50)

    print("                 Predicted")
    print("              Asli    Hoaks")
    print(f"Actual Asli   {cm[0][0]:6d}  {cm[0][1]:6d}")
    print(f"Actual Hoaks  {cm[1][0]:6d}  {cm[1][1]:6d}")

    # =================================================
    # PLOT
    # =================================================

    fig, ax = plt.subplots(figsize=(6, 5))

    image = ax.imshow(cm, interpolation="nearest")

    ax.set_title(
        f"Confusion Matrix\n"
        f"{model_name} - {text_condition}"
    )

    fig.colorbar(image, ax=ax)

    classes = ["Asli (0)", "Hoaks (1)"]

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(classes)
    ax.set_yticklabels(classes)

    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")

    # Display values
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                str(cm[i][j]),
                ha="center",
                va="center",
                fontsize=14,
                color="black"
            )

    plt.tight_layout()

    # File name
    filename = f"{model_name}_{text_condition}.png"

    output_path = OUTPUT_DIR / filename

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {output_path}")

# =====================================================
# COMPLETED
# =====================================================

print("\n" + "=" * 60)
print("CONFUSION MATRIX GENERATION COMPLETED")
print("=" * 60)

print("Output directory:", OUTPUT_DIR.resolve())