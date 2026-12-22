
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset paths
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "dataset.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

# Output paths
CLEANED_DATA_PATH = PROCESSED_DIR / "cleaned_dataset.csv"

# Dataset configuration
TEXT_COLUMNS = ["judul", "narasi"]
LABEL_COLUMN = "label"

# Label mapping
LABEL_MAPPING = {
    0: "Asli",
    1: "Hoaks"
}

# Reproducibility
RANDOM_STATE = 42

# Experiment configuration
TEST_SIZE = 0.10
VALIDATION_SIZE = 0.10
