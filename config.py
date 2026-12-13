"""
config.py - All the settings for the project in ONE place.

Change values here instead of editing the other scripts.
Every other file does `import config` and reads these values.
"""

import os

# ---------------------------------------------------------------------------
# Folders
# ---------------------------------------------------------------------------
# Folder where you put the real CICIoT2023 CSV files.
DATA_DIR = "data"

# Folder for the tiny SYNTHETIC sample (only used to check the UI loads).
# It is kept separate from DATA_DIR so fake data can never mix with real data.
SYNTHETIC_DATA_DIR = "data_synthetic"

# Where train.py / evaluate.py save their outputs (models, json, test set).
ARTIFACTS_DIR = "artifacts"                       # real CICIoT2023 results
SYNTHETIC_ARTIFACTS_DIR = "artifacts_synthetic"   # SYNTHETIC — UI TEST ONLY

# The banner text shown everywhere synthetic data is used.
SYNTHETIC_BANNER = "SYNTHETIC — UI TEST ONLY"

# ---------------------------------------------------------------------------
# Sampling (the full dataset is huge, so we only take part of it)
# ---------------------------------------------------------------------------
# Maximum number of rows kept per class (Benign + 7 attack categories).
ROWS_PER_CLASS = 20_000

# CSV files are read in chunks of this many rows (keeps RAM usage low).
CHUNK_SIZE = 200_000

# From one chunk we take at most this many rows per class, so that the
# sample is spread over many files instead of only the first one.
MAX_ROWS_PER_CLASS_PER_CHUNK = 2_000

# Read at most this many CSV files (None = read all of them).
# Set e.g. 20 if loading all files takes too long on your laptop.
MAX_FILES = None

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
RANDOM_SEED = 42          # fixed seed so results are repeatable
TEST_SIZE = 0.20          # 80 % train / 20 % test
VALIDATION_SIZE = 0.20    # part of the TRAIN set used to choose k (feature count)

# Feature selection: try these numbers of top features (+ "all features").
K_VALUES = [10, 15, 20]
# Pick the smallest k whose macro F1 is within this much of the all-features
# model (0.01 = 1 percentage point).
F1_TOLERANCE = 0.01

# Random Forest size. Smaller = lighter and faster, but maybe less accurate.
RF_N_ESTIMATORS = 100
RF_MAX_DEPTH = 20
# Decision Tree baseline depth.
DT_MAX_DEPTH = 20

# ---------------------------------------------------------------------------
# Rule engine calibration (see rules.py)
# ---------------------------------------------------------------------------
# A rule is only kept if, on the training data, at least this share of the
# flows it matches really belong to the rule's attack category.
MIN_RULE_PRECISION = 0.90
# A rule may match at most this share of BENIGN training flows (0.001 = 0.1 %).
MAX_RULE_BENIGN_RATE = 0.001
# Candidate thresholds = these percentiles of the BENIGN values of a feature.
RULE_PERCENTILES = [99.0, 99.5, 99.9, 100.0]

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
# How many flows to time one-by-one (single-flow latency, like a live IDS).
SINGLE_FLOW_TIMING_SAMPLES = 300

# The 8 classes, in a fixed order used by every chart and table.
CLASSES = ["Benign", "DDoS", "DoS", "Recon", "Web-based",
           "BruteForce", "Spoofing", "Mirai"]
BENIGN = "Benign"


def artifacts_dir(synthetic: bool) -> str:
    """Return the output folder for real or synthetic runs (creating it)."""
    folder = SYNTHETIC_ARTIFACTS_DIR if synthetic else ARTIFACTS_DIR
    os.makedirs(folder, exist_ok=True)
    return folder


def artifact_path(name: str, synthetic: bool) -> str:
    """Full path of one output file, e.g. artifact_path('model.joblib', False)."""
    return os.path.join(artifacts_dir(synthetic), name)
