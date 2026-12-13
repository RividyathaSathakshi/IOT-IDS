"""
evaluate.py - Compare three versions of the IDS on the SAME test set.

Run:   python evaluate.py               (after python train.py)
       python evaluate.py --synthetic   (SYNTHETIC — UI TEST ONLY)

Versions:
  1. Signature-only : rule match = attack (rule's category), no match = Benign
  2. ML-only        : Random Forest on every flow
  3. Hybrid         : rules first, unmatched flows go to the Random Forest
  (+ Decision Tree baseline on every flow, for reference)

For every version we record: confusion matrix, per-class precision/recall,
macro F1, accuracy, false-positive rate, CPU time (total + per flow),
single-flow latency, and peak memory (psutil). Everything goes to
evaluation.json. The numbers are reported as they come out - if the hybrid
is not better, the page will show that.
"""

import argparse
import json
import sys
import threading
import time

import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

import config
from data_utils import CATEGORY_COL
from pipeline import HybridIDS


class PeakMemory:
    """Measures the highest memory (RSS) this process uses while a block runs.
    A small background thread checks the memory every 2 ms."""

    def __init__(self):
        self.process = psutil.Process()
        self.peak = 0
        self._running = False

    def __enter__(self):
        self.baseline = self.process.memory_info().rss
        self.peak = self.baseline
        self._running = True
        self._thread = threading.Thread(target=self._watch, daemon=True)
        self._thread.start()
        return self

    def _watch(self):
        while self._running:
            self.peak = max(self.peak, self.process.memory_info().rss)
            time.sleep(0.002)

    def __exit__(self, *exc):
        self._running = False
        self._thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)


def run_timed(predict_fn):
    """Run predict_fn() once; return (result, cpu_seconds, peak_MB, extra_MB)."""
    with PeakMemory() as mem:
        start = time.process_time()            # CPU time, not wall-clock time
        result = predict_fn()
        cpu = time.process_time() - start
    return result, cpu, mem.peak / 2**20, (mem.peak - mem.baseline) / 2**20


def single_flow_latency_ms(classify_one, rows) -> float:
    """Average wall-clock time to classify ONE flow at a time (like live use)."""
    start = time.perf_counter()
    for row in rows:
        classify_one(row)
    return (time.perf_counter() - start) * 1000 / len(rows)


def metrics(y_true, y_pred, labels) -> dict:
    """All the accuracy numbers for one version."""
    y_true = np.asarray(y_true, dtype=object)
    y_pred = np.asarray(y_pred, dtype=object)
    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0)
    benign = y_true == config.BENIGN
    attack = ~benign
    fpr = float((y_pred[benign] != config.BENIGN).mean()) if benign.any() else None
    detection = float((y_pred[attack] != config.BENIGN).mean()) if attack.any() else None
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro",
                                   zero_division=0)),
        "false_positive_rate": fpr,              # benign flows wrongly alerted
        "attack_detection_rate": detection,      # attacks flagged as any attack
        "per_class": {c: {"precision": float(p), "recall": float(r), "f1": float(f),
                          "support": int(s)}
                      for c, p, r, f, s in zip(labels, prec, rec, f1, support)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    synthetic = args.synthetic
    try:
        ids = HybridIDS(synthetic)
        test = pd.read_csv(config.artifact_path("test.csv", synthetic))
    except FileNotFoundError as e:
        print("STOP: run `python train.py` first.", e)
        sys.exit(1)
    if synthetic:
        print(f"*** {config.SYNTHETIC_BANNER}: these numbers mean NOTHING ***")

    feats = ids.features
    X = test[feats]
    y = test[CATEGORY_COL].to_numpy()
    labels = [c for c in config.CLASSES if c in set(y) | set(ids.classes)]
    n = len(test)
    dt = joblib.load(config.artifact_path("dt_model.joblib", synthetic))
    print(f"Test flows: {n:,}   Features: {len(feats)}   Enabled rules: {len(ids.rules.rules)}")

    # A sample of flows (as dicts) for the one-flow-at-a-time latency test.
    sample = X.sample(min(config.SINGLE_FLOW_TIMING_SAMPLES, n),
                      random_state=config.RANDOM_SEED)
    sample_rows = sample.to_dict("records")
    one_row = lambda r: pd.DataFrame([r], columns=feats)

    # Warm-up so the first timed call is not slowed by start-up work.
    ids.model.predict(X.iloc[:5]); dt.predict(X.iloc[:5]); ids.rules.check_batch(X.iloc[:5])

    # ----- each version: (batch predict function, one-flow function)
    def signature_only():
        matched, cat, _ = ids.rules.check_batch(X)
        return np.where(matched, cat, config.BENIGN)

    def signature_one(row):
        matched, cat, _ = ids.rules.check(row)
        return cat if matched else config.BENIGN

    hybrid_handled = {}

    def hybrid():
        pred, matched = ids.classify_batch(X)
        hybrid_handled["matched"] = matched
        return pred

    versions = {
        "Signature-only": (signature_only, signature_one),
        "ML-only (Random Forest)": (lambda: ids.model.predict(X),
                                    lambda r: ids.model.predict(one_row(r))),
        "Hybrid (Rules + RF)": (hybrid, ids.classify_flow),
        "Baseline: Decision Tree": (lambda: dt.predict(X),
                                    lambda r: dt.predict(one_row(r))),
    }

    evaluation = {"synthetic": synthetic,
                  "data_source": config.SYNTHETIC_BANNER if synthetic else "CICIoT2023 test set",
                  "n_test_flows": n, "labels": labels, "features": feats,
                  "single_flow_timing_samples": len(sample_rows), "versions": {}}

    for name, (batch_fn, one_fn) in versions.items():
        pred, cpu, peak_mb, extra_mb = run_timed(batch_fn)
        m = metrics(y, pred, labels)
        m.update({
            "total_cpu_seconds": cpu,
            "avg_cpu_ms_per_flow": cpu * 1000 / n,
            "single_flow_latency_ms": single_flow_latency_ms(one_fn, sample_rows),
            "peak_memory_mb": peak_mb,
            "extra_memory_mb_during_prediction": extra_mb,
        })
        evaluation["versions"][name] = m
        print(f"\n{name}\n  accuracy {m['accuracy']:.4f}  macro F1 {m['macro_f1']:.4f}  "
              f"FPR {m['false_positive_rate']}  CPU {cpu:.3f}s "
              f"({m['avg_cpu_ms_per_flow']:.4f} ms/flow)  one-flow "
              f"{m['single_flow_latency_ms']:.3f} ms  peak RAM {peak_mb:.0f} MB")

    # ----- how much work did the rules do inside the hybrid?
    matched = hybrid_handled["matched"]
    _, rule_cat, rule_name = ids.rules.check_batch(X)
    per_rule = {}
    for rname in [r.name for r in ids.rules.rules]:
        hit = rule_name == rname
        per_rule[rname] = {"flows_matched": int(hit.sum()),
                           "correct_category": int((y[hit] == rule_cat[hit]).sum())}
    evaluation["hybrid_rule_share"] = {
        "flows_handled_by_rules": int(matched.sum()),
        "flows_sent_to_ml": int((~matched).sum()),
        "share_handled_by_rules": float(matched.mean()),
        "rule_precision_on_test": float((y[matched] == rule_cat[matched]).mean())
                                  if matched.any() else None,
        "per_rule": per_rule,
    }
    print(f"\nHybrid: rules handled {matched.mean():.1%} of flows; "
          f"the rest went to the Random Forest.")

    with open(config.artifact_path("evaluation.json", synthetic), "w") as f:
        json.dump(evaluation, f, indent=2)
    print(f"Saved ./{config.artifacts_dir(synthetic)}/evaluation.json")


if __name__ == "__main__":
    main()
