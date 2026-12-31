"""Shared constants, class mappings, and configuration for Handwritten Character Recognition."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
SCREENSHOTS_DIR = REPORTS_DIR / "screenshots"

# Fixed random seed for reproducibility
SEED = 42

# Official dataset normalization statistics (computed from training sets;
# standard literature values verified during data preparation).
MNIST_MEAN = (0.1307,)
MNIST_STD = (0.3081,)

# EMNIST Balanced normalization statistics (computed after orientation fix;
# updated/confirmed dynamically in reports/dataset_stats.json).
EMNIST_MEAN = (0.1751,)
EMNIST_STD = (0.3332,)

# MNIST 10 classes
MNIST_CLASSES = [str(i) for i in range(10)]

# EMNIST Balanced 47 classes in official label order:
# 0-9 digits, 10-35 uppercase A-Z, 36-46 merged-free lowercase letters
EMNIST_BALANCED_CLASSES = [
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
    "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
    "U", "V", "W", "X", "Y", "Z",
    "a", "b", "d", "e", "f", "g", "h", "n", "q", "r", "t",
]

# CTC blank token index = 0, characters occupy 1..47
CRNN_BLANK_IDX = 0
CRNN_CLASSES = ["<BLANK>"] + EMNIST_BALANCED_CLASSES

MODEL_CONFIGS = {
    "mnist": {
        "name": "mnist",
        "display_name": "MNIST Digits CNN",
        "task": "digits",
        "num_classes": 10,
        "classes": MNIST_CLASSES,
        "mean": MNIST_MEAN[0],
        "std": MNIST_STD[0],
        "checkpoint": MODELS_DIR / "mnist_cnn.pt",
        "metrics_path": REPORTS_DIR / "mnist_metrics.json",
    },
    "emnist": {
        "name": "emnist",
        "display_name": "EMNIST Balanced CNN",
        "task": "characters",
        "num_classes": 47,
        "classes": EMNIST_BALANCED_CLASSES,
        "mean": EMNIST_MEAN[0],
        "std": EMNIST_STD[0],
        "checkpoint": MODELS_DIR / "emnist_cnn.pt",
        "metrics_path": REPORTS_DIR / "emnist_metrics.json",
    },
}

CRNN_CHECKPOINT = MODELS_DIR / "crnn_ctc.pt"
CRNN_METRICS_PATH = REPORTS_DIR / "crnn_metrics.json"
DATASET_STATS_PATH = REPORTS_DIR / "dataset_stats.json"

IMAGE_SIZE = 28
INNER_BOX_SIZE = 20
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
