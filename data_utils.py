"""
data_utils.py - Loading and preparing the CICIoT2023 CSV files.

What this file does:
  1. Finds the CSV files in ./data/ (or the synthetic folder for UI tests).
  2. Looks at the columns and finds the label column (we do NOT assume its name).
  3. Maps every fine-grained attack label (e.g. "DDoS-SYN_Flood") to one of
     8 classes: Benign + 7 attack categories.
  4. Takes a random, manageable sample per class (the full dataset is huge).
  5. Cleans the sample: removes rows with missing values and duplicate rows.
"""

import glob
import os

import numpy as np
import pandas as pd

import config

# Name of the column we add with the 8-class category.
CATEGORY_COL = "category"
# Name of the column that keeps the original fine-grained label.
ORIGINAL_LABEL_COL = "original_label"
# Name of the column that remembers which CSV file a row came from.
SOURCE_COL = "source_file"

# Web-based attacks in CICIoT2023 do not share one prefix, so we list them.
# (Compared in lower case with "-", "_" and spaces removed.)
WEB_LABELS = {"sqlinjection", "xss", "browserhijacking", "commandinjection",
              "backdoormalware", "uploadingattack"}


class NoDataError(Exception):
    """Raised when the data folder has no CSV files."""


def find_csv_files(synthetic: bool = False) -> list:
    """Return the sorted list of CSV files to read."""
    folder = config.SYNTHETIC_DATA_DIR if synthetic else config.DATA_DIR
    files = sorted(glob.glob(os.path.join(folder, "**", "*.csv"), recursive=True))
    if not files:
        raise NoDataError(
            f"No CSV files found in ./{folder}/.\n"
            "Please download the CICIoT2023 CSV files and put them in ./data/ "
            "then run `python train.py` again.\n"
            "(The project will not invent a dataset.)")
    if config.MAX_FILES is not None and not synthetic:
        files = files[:config.MAX_FILES]
    return files


def detect_label_column(columns) -> str:
    """Find the label column by looking at the column names.

    We try common names (label, class, ...) in any upper/lower case.
    If none is found we stop with a clear error that lists the columns.
    """
    common_names = ["label", "labels", "class", "attack", "attack_type", "category"]
    lower_to_real = {c.strip().lower(): c for c in columns}
    for name in common_names:
        if name in lower_to_real:
            return lower_to_real[name]
    raise ValueError(
        "Could not find the label column. Columns found:\n  "
        + ", ".join(map(str, columns))
        + "\nAdd its name to `common_names` in data_utils.detect_label_column().")


def map_label(label: str) -> str:
    """Map one original label (e.g. 'DDoS-SYN_Flood') to one of the 8 classes.

    The rules use the label PREFIXES found in CICIoT2023:
      BenignTraffic          -> Benign
      DDoS-...               -> DDoS        (checked before DoS!)
      DoS-...                -> DoS
      Recon-..., VulnerabilityScan -> Recon
      Mirai-...              -> Mirai
      ...Spoofing...         -> Spoofing    (MITM-ArpSpoofing, DNS_Spoofing)
      ...BruteForce...       -> BruteForce  (DictionaryBruteForce)
      SqlInjection, XSS, ... -> Web-based
    Returns None if the label is unknown (we never guess).
    """
    text = str(label).strip().lower()
    squashed = text.replace("-", "").replace("_", "").replace(" ", "")
    if text.startswith("benign"):
        return "Benign"
    if text.startswith("ddos"):
        return "DDoS"
    if text.startswith("dos"):
        return "DoS"
    if text.startswith("recon") or squashed.startswith("vulnerabilityscan"):
        return "Recon"
    if text.startswith("mirai"):
        return "Mirai"
    if "spoof" in text:
        return "Spoofing"
    if "bruteforce" in squashed:
        return "BruteForce"
    if squashed in WEB_LABELS:
        return "Web-based"
    return None


def build_mapping(unique_labels) -> dict:
    """Build {original_label: category} and stop if any label is unknown."""
    mapping = {str(lbl): map_label(lbl) for lbl in sorted(map(str, unique_labels))}
    unknown = [lbl for lbl, cat in mapping.items() if cat is None]
    if unknown:
        raise ValueError(
            "These labels could not be mapped to a category: " + ", ".join(unknown)
            + "\nPlease extend map_label() in data_utils.py.")
    return mapping


def load_sample(synthetic: bool = False, verbose: bool = True):
    """Read the CSV files and return a random sample per class.

    Returns: (dataframe, label_column, feature_columns, inspection_info)
    """
    files = find_csv_files(synthetic)
    rng = np.random.default_rng(config.RANDOM_SEED)

    # Collect a little more than needed, because cleaning removes some rows.
    target = int(config.ROWS_PER_CLASS * 1.1)
    per_chunk = config.MAX_ROWS_PER_CLASS_PER_CHUNK
    collected = {c: [] for c in config.CLASSES}   # category -> list of DataFrames
    counts = {c: 0 for c in config.CLASSES}       # rows collected so far
    label_counts_seen = {}                        # original label -> rows seen
    label_col = None
    columns = None

    if verbose:
        print(f"Found {len(files)} CSV file(s) in the data folder.")

    for file_no, path in enumerate(files, start=1):
        for chunk in pd.read_csv(path, chunksize=config.CHUNK_SIZE, low_memory=False):
            chunk.columns = [str(c).strip() for c in chunk.columns]
            if label_col is None:
                # First chunk: inspect the columns (we never assume names).
                label_col = detect_label_column(chunk.columns)
                columns = list(chunk.columns)
                if verbose:
                    print(f"\nColumns in {os.path.basename(path)} ({len(columns)}):")
                    print("  " + ", ".join(columns))
                    print(f"Label column detected: '{label_col}'\n")

            # Count the original labels we see (for the inspection report).
            for lbl, n in chunk[label_col].astype(str).value_counts().items():
                label_counts_seen[lbl] = label_counts_seen.get(lbl, 0) + int(n)

            chunk[ORIGINAL_LABEL_COL] = chunk[label_col].astype(str).str.strip()
            chunk[CATEGORY_COL] = chunk[ORIGINAL_LABEL_COL].map(map_label)
            chunk[SOURCE_COL] = os.path.basename(path)

            # Take a random sample of each class from this chunk.
            for cat, group in chunk.groupby(CATEGORY_COL):
                need = target - counts[cat]
                if need <= 0:
                    continue
                take = min(need, per_chunk, len(group))
                idx = rng.choice(len(group), size=take, replace=False)
                collected[cat].append(group.iloc[idx])
                counts[cat] += take

        if verbose:
            print(f"  [{file_no}/{len(files)}] {os.path.basename(path)} -> "
                  + ", ".join(f"{c}:{counts[c]}" for c in config.CLASSES))
        # Stop early once every class has enough rows.
        if all(counts[c] >= target for c in config.CLASSES):
            if verbose:
                print("Every class has enough rows - stopping early.")
            break

    # Check that every label we saw can be mapped (stops on unknown labels).
    mapping = build_mapping(label_counts_seen.keys())

    parts = [pd.concat(v) for v in collected.values() if v]
    df = pd.concat(parts, ignore_index=True)

    # Feature columns = every numeric column except the label.
    feature_cols = [c for c in columns
                    if c != label_col and pd.api.types.is_numeric_dtype(df[c])]
    df = df[feature_cols + [ORIGINAL_LABEL_COL, CATEGORY_COL, SOURCE_COL]]

    info = {
        "files_read": len(files),
        "columns": columns,
        "label_column": label_col,
        "feature_columns": feature_cols,
        "original_label_counts_seen": dict(sorted(label_counts_seen.items())),
        "mapping": mapping,
    }
    return df, label_col, feature_cols, info


def clean(df: pd.DataFrame, feature_cols: list, verbose: bool = True):
    """Drop rows with missing values (infinite counts as missing) and duplicates,
    then cap every class at config.ROWS_PER_CLASS rows.

    Returns: (clean dataframe, dict with row counts after each step)"""
    before = len(df)
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=feature_cols + [CATEGORY_COL])
    after_na = len(df)
    df = df.drop_duplicates(subset=feature_cols + [CATEGORY_COL])
    after_dup = len(df)

    # Cap each class at ROWS_PER_CLASS (random rows, fixed seed).
    keep = []
    for _, group in df.groupby(CATEGORY_COL):
        keep.append(group.sample(min(len(group), config.ROWS_PER_CLASS),
                                 random_state=config.RANDOM_SEED))
    df = pd.concat(keep).reset_index(drop=True)
    if verbose:
        print(f"\nCleaning: {before} rows -> {after_na} after dropping missing "
              f"-> {after_dup} after dropping duplicates -> {len(df)} after "
              f"capping at {config.ROWS_PER_CLASS} per class.")
    stats = {"rows_sampled": before, "after_dropping_missing": after_na,
             "after_dropping_duplicates": after_dup, "final_rows": len(df)}
    return df, stats
