"""
train.py - Stage 1 of the project workflow: prepare data and train the models.

Run:   python train.py               (real CICIoT2023 data in ./data/)
       python train.py --synthetic   (SYNTHETIC — UI TEST ONLY sample)

Steps:
  1. Load a sample of the CSV files, inspect columns and labels,
     map labels to 8 classes and save mapping.json.
  2. Clean: drop missing and duplicate rows.
  3. Stratified 80/20 train/test split (seed 42).
  4. Feature selection with Random Forest importance (k = 10, 15, 20, all).
     The k is chosen on a VALIDATION part of the training set, so the test
     set stays untouched until evaluate.py.
  5. Train the final Random Forest (main model) and a Decision Tree (baseline).
  6. Calibrate the rule thresholds on the training data (rules.py).
  7. Save model.joblib, dt_model.joblib, features.json, rules.json,
     mapping.json, test.csv and results.json into the artifacts folder.
"""

import argparse
import json
import os
import sys
import tempfile
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

import config
import data_utils
from data_utils import CATEGORY_COL, ORIGINAL_LABEL_COL, SOURCE_COL
from rules import calibrate_rules


def make_random_forest():
    """The Random Forest settings used everywhere (from config.py)."""
    return RandomForestClassifier(
        n_estimators=config.RF_N_ESTIMATORS, max_depth=config.RF_MAX_DEPTH,
        class_weight="balanced",            # handles class imbalance
        random_state=config.RANDOM_SEED, n_jobs=-1)


def model_size_kb(model) -> float:
    """Save the model to a temporary file and return its size in KB."""
    with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as tmp:
        path = tmp.name
    joblib.dump(model, path, compress=3)
    size = os.path.getsize(path) / 1024
    os.remove(path)
    return size


def avg_prediction_ms(model, X) -> float:
    """Average prediction time per flow in milliseconds (batch prediction)."""
    start = time.perf_counter()
    model.predict(X)
    return (time.perf_counter() - start) * 1000 / len(X)


def save_json(obj, name, synthetic):
    with open(config.artifact_path(name, synthetic), "w") as f:
        json.dump(obj, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true",
                        help="use the SYNTHETIC — UI TEST ONLY sample")
    args = parser.parse_args()
    synthetic = args.synthetic
    if synthetic:
        print("=" * 70 + f"\n  {config.SYNTHETIC_BANNER}: these results mean NOTHING.\n"
              + "=" * 70)

    # ------------------------------------------------------------ 1. load
    try:
        df, label_col, feature_cols, info = data_utils.load_sample(synthetic)
    except data_utils.NoDataError as e:
        print("\nSTOP:", e)
        sys.exit(1)

    print("\nUnique values of the label column (rows seen):")
    for lbl, n in info["original_label_counts_seen"].items():
        print(f"  {lbl:35s} {n:>10,d}")
    print("\nLabel -> category mapping:")
    for lbl, cat in info["mapping"].items():
        print(f"  {lbl:35s} -> {cat}")
    save_json(info["mapping"], "mapping.json", synthetic)
    save_json(info, "data_inspection.json", synthetic)

    # ----------------------------------------------------------- 2. clean
    df, clean_stats = data_utils.clean(df, feature_cols)
    class_counts = df[CATEGORY_COL].value_counts().reindex(config.CLASSES, fill_value=0)
    print("\nRows per class after cleaning:\n" + class_counts.to_string())
    if (class_counts[class_counts > 0] < 10).any():
        print("WARNING: some classes have fewer than 10 rows.")

    # ----------------------------------------------------------- 3. split
    train_df, test_df = train_test_split(
        df, test_size=config.TEST_SIZE, stratify=df[CATEGORY_COL],
        random_state=config.RANDOM_SEED)
    print(f"\nTrain rows: {len(train_df):,}   Test rows: {len(test_df):,}")

    # Validation part of the TRAINING set, used only to choose k.
    fit_df, val_df = train_test_split(
        train_df, test_size=config.VALIDATION_SIZE, stratify=train_df[CATEGORY_COL],
        random_state=config.RANDOM_SEED)

    # ------------------------------------------- 4. feature selection
    print("\nRanking features by Random Forest importance ...")
    ranker = make_random_forest().fit(fit_df[feature_cols], fit_df[CATEGORY_COL])
    importance = pd.Series(ranker.feature_importances_, index=feature_cols)
    ranking = importance.sort_values(ascending=False)
    print(ranking.head(20).to_string())

    k_list = [k for k in config.K_VALUES if k < len(feature_cols)] + [len(feature_cols)]
    selection = []
    for k in k_list:
        top = list(ranking.index[:k])
        model = make_random_forest().fit(fit_df[top], fit_df[CATEGORY_COL])
        model.set_params(n_jobs=1)          # time it like a small device would
        f1 = f1_score(val_df[CATEGORY_COL], model.predict(val_df[top]), average="macro")
        row = {"k": k, "label": "all" if k == len(feature_cols) else str(k),
               "macro_f1": float(f1), "model_size_kb": model_size_kb(model),
               "avg_prediction_ms_per_flow": avg_prediction_ms(model, val_df[top]),
               "features": top}
        selection.append(row)
        print(f"  k={row['label']:>4}: macro F1={f1:.4f}  size={row['model_size_kb']:.0f} KB"
              f"  time/flow={row['avg_prediction_ms_per_flow']:.4f} ms")

    f1_all = selection[-1]["macro_f1"]
    chosen = next(r for r in selection if r["macro_f1"] >= f1_all - config.F1_TOLERANCE)
    features = chosen["features"]
    print(f"\nChosen k = {chosen['k']} (smallest k within "
          f"{config.F1_TOLERANCE * 100:.0f} pp of all-features F1 {f1_all:.4f})")
    print("Selected features:", features)
    save_json({"selected_features": features, "k": chosen["k"],
               "importance_ranking": {f: float(v) for f, v in ranking.items()},
               "synthetic": synthetic}, "features.json", synthetic)

    # ------------------------------------------------ 5. final models
    print("\nTraining final Random Forest on the full training set ...")
    t0 = time.perf_counter()
    rf = make_random_forest().fit(train_df[features], train_df[CATEGORY_COL])
    rf_train_s = time.perf_counter() - t0
    rf.set_params(n_jobs=1)
    joblib.dump(rf, config.artifact_path("model.joblib", synthetic), compress=3)

    print("Training Decision Tree baseline ...")
    t0 = time.perf_counter()
    dt = DecisionTreeClassifier(max_depth=config.DT_MAX_DEPTH, class_weight="balanced",
                                random_state=config.RANDOM_SEED)
    dt.fit(train_df[features], train_df[CATEGORY_COL])
    dt_train_s = time.perf_counter() - t0
    joblib.dump(dt, config.artifact_path("dt_model.joblib", synthetic), compress=3)

    # ------------------------------------------------- 6. rule thresholds
    print("\nCalibrating rule thresholds on the TRAINING data:")
    rules = calibrate_rules(train_df, features)
    save_json(rules, "rules.json", synthetic)

    # ------------------------------------------------------ 7. save the rest
    test_out = test_df[features + [ORIGINAL_LABEL_COL, CATEGORY_COL, SOURCE_COL]].copy()
    test_out.insert(0, "flow_id", np.arange(len(test_out)))
    test_out.to_csv(config.artifact_path("test.csv", synthetic), index=False)

    results = {
        "synthetic": synthetic,
        "data_source": config.SYNTHETIC_BANNER if synthetic else "CICIoT2023",
        "files_read": info["files_read"],
        "label_column": label_col,
        "n_features_total": len(feature_cols),
        "cleaning": clean_stats,
        "class_counts_after_cleaning": {c: int(v) for c, v in class_counts.items()},
        "train_class_counts": train_df[CATEGORY_COL].value_counts()
                              .reindex(config.CLASSES, fill_value=0).astype(int).to_dict(),
        "test_class_counts": test_df[CATEGORY_COL].value_counts()
                             .reindex(config.CLASSES, fill_value=0).astype(int).to_dict(),
        "n_train": len(train_df), "n_validation_for_k": len(val_df), "n_test": len(test_df),
        "feature_selection": selection,
        "chosen_k": chosen["k"],
        "f1_tolerance": config.F1_TOLERANCE,
        "final_models": {
            "random_forest": {"file": "model.joblib", "train_seconds": rf_train_s,
                              "size_kb": os.path.getsize(config.artifact_path("model.joblib", synthetic)) / 1024,
                              "n_estimators": config.RF_N_ESTIMATORS, "max_depth": config.RF_MAX_DEPTH},
            "decision_tree": {"file": "dt_model.joblib", "train_seconds": dt_train_s,
                              "size_kb": os.path.getsize(config.artifact_path("dt_model.joblib", synthetic)) / 1024,
                              "max_depth": config.DT_MAX_DEPTH},
        },
    }
    save_json(results, "results.json", synthetic)
    print(f"\nDone. Files saved in ./{config.artifacts_dir(synthetic)}/")


if __name__ == "__main__":
    main()
