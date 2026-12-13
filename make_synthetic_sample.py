"""
make_synthetic_sample.py - SYNTHETIC — UI TEST ONLY

Creates a TINY, RANDOM, FAKE dataset so you can check that the scripts and the
website start without errors BEFORE you have downloaded CICIoT2023.

  * It is written to ./data_synthetic/ (NOT ./data/), so it never mixes with
    real data.
  * train.py / evaluate.py only use it with --synthetic, and then save into
    ./artifacts_synthetic/. The website shows a "SYNTHETIC — UI TEST ONLY"
    banner on every page when it uses these files.
  * The numbers it produces mean NOTHING. Never show them as results.

Run:  python make_synthetic_sample.py
"""

import os

import numpy as np
import pandas as pd

import config

ROWS_PER_LABEL = 150
rng = np.random.default_rng(0)

# A few column names in the style of CICIoT2023 so the code paths get tested.
COLUMNS = ["flow_duration", "Header_Length", "Protocol Type", "Rate", "Srate",
           "syn_flag_number", "rst_flag_number", "ack_flag_number", "syn_count",
           "rst_count", "ICMP", "UDP", "TCP", "Tot size", "AVG", "Max", "IAT",
           "Magnitue", "Variance", "Number", "Std", "Min"]

# Fake labels with the same naming style as CICIoT2023 (prefix-based).
LABELS = ["BenignTraffic", "DDoS-SYN_Flood", "DDoS-ICMP_Flood", "DoS-UDP_Flood",
          "Recon-PortScan", "SqlInjection", "XSS", "DictionaryBruteForce",
          "MITM-ArpSpoofing", "DNS_Spoofing", "Mirai-greeth_flood"]


def fake_rows(label: str, n: int) -> pd.DataFrame:
    """Random numbers with a small, made-up shift per label."""
    shift = (sum(map(ord, label)) % 7) / 3.0   # repeatable made-up shift
    data = rng.normal(loc=shift, scale=1.0, size=(n, len(COLUMNS))).clip(0)
    df = pd.DataFrame(data, columns=COLUMNS)
    # Make a few made-up patterns so the rule engine has something to find.
    if label == "DDoS-SYN_Flood":
        df["syn_flag_number"] += 8
    if label == "DDoS-ICMP_Flood":
        df["Rate"] += 10
    if label == "Recon-PortScan":
        df["rst_count"] += 8
    if label.startswith("Mirai"):
        df["Tot size"] += 9
    df["label"] = label
    return df


def main():
    os.makedirs(config.SYNTHETIC_DATA_DIR, exist_ok=True)
    df = pd.concat([fake_rows(lbl, ROWS_PER_LABEL) for lbl in LABELS], ignore_index=True)
    path = os.path.join(config.SYNTHETIC_DATA_DIR, "SYNTHETIC_UI_TEST_ONLY.csv")
    df.to_csv(path, index=False)
    print(f"{config.SYNTHETIC_BANNER}: wrote {len(df)} fake rows to {path}")


if __name__ == "__main__":
    main()
