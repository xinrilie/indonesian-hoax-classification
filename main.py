"""Entry point for the Indonesian hoax classification experiment pipeline."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

STAGES = {
    "clean": ["src.data_cleaning"],
    "preprocess": ["src.preprocessing"],
    "split": ["src.data_split"],
    "tfidf": ["src.tfidf"],
    "baseline": ["src.baseline"],
    "confusion-matrix": ["src.confusion_matrix"],
    "tuning": ["src.tuning"],
    "final-train": ["src.final_training"],
    "final-test": ["src.final_testing"],
}

PIPELINE = [
    "clean",
    "preprocess",
    "split",
    "tfidf",
    "baseline",
    "confusion-matrix",
    "tuning",
    "final-train",
    "final-test",
]


def run_stage(stage):
    for module in STAGES[stage]:
        print(f"\n>>> {stage}: python -m {module}")
        subprocess.run(
            [sys.executable, "-m", module],
            cwd=ROOT,
            check=True,
        )


def main():
    parser = argparse.ArgumentParser(
        description="Run the hoax classification experiment pipeline."
    )
    parser.add_argument(
        "stage",
        choices=[*PIPELINE, "all"],
        help="Pipeline stage to run, or 'all' to run every stage in order.",
    )
    args = parser.parse_args()

    stages = PIPELINE if args.stage == "all" else [args.stage]
    for stage in stages:
        run_stage(stage)


if __name__ == "__main__":
    main()
