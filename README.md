# A Lightweight Hybrid Intrusion Detection System for IoT Networks

A two-stage IDS with a demo website, built on the **CICIoT2023** dataset.

1. **Stage 1, rule engine (signatures):** every traffic flow is first checked against a few simple
   threshold rules. A match gives a **Signature alert**.
2. **Stage 2, Random Forest:** flows that match no rule go to a Random Forest classifier
   (8 classes: Benign, DDoS, DoS, Recon, Web-based, BruteForce, Spoofing, Mirai).
   If it predicts an attack, it raises an **ML alert** with the category and confidence. If it predicts
   benign, the flow is logged as normal and no alert is raised.

Every number on the website is read from files that `train.py` and `evaluate.py` produce, or is
computed live by the real pipeline. No numbers are written into the code.

## Files

| File | What it does |
|---|---|
| `config.py` | All settings in one place: folders, rows per class (20,000), seed 42, k values, model size, rule limits. |
| `data_utils.py` | Finds the CSVs in `./data/`, detects the label column, maps labels to 8 classes, samples per class, drops missing and duplicate rows. |
| `rules.py` | The rule engine. Thresholds are chosen from the **training** data. Each rule returns `(matched, category, rule_name)`. |
| `pipeline.py` | `HybridIDS`: rules first, then the Random Forest. Used by both `evaluate.py` and the website. |
| `train.py` | Load, clean and split the data, select features, train the Random Forest and Decision Tree, calibrate the rules, save everything. |
| `evaluate.py` | Tests signature-only, ML-only and hybrid (plus the Decision Tree) on the same test set and saves `evaluation.json`. |
| `app.py` | The Streamlit website (5 pages). |
| `.streamlit/config.toml` | Dark navy and teal theme with large fonts. |
| `make_synthetic_sample.py` | A tiny **fake** dataset, used only to check that the UI loads (labelled "SYNTHETIC — UI TEST ONLY"). |
| `live_capture.py` | **EXPERIMENTAL** Scapy capture for a Raspberry Pi (see below). |

The scripts write their outputs to `./artifacts/`: `mapping.json`, `data_inspection.json`,
`features.json`, `rules.json`, `model.joblib`, `dt_model.joblib`, `test.csv`, `results.json` and
`evaluation.json`.

## Setup and run order

```bash
pip install -r requirements.txt
# put the CICIoT2023 CSV files in ./data/
python train.py
python evaluate.py
streamlit run app.py          # http://localhost:8501
```

If `./data/` has no CSV files, `train.py` stops and asks you to add them. It never invents data.
If loading all files is too slow, set `MAX_FILES = 20` in `config.py`.

**Checking the UI without the dataset:** run `python make_synthetic_sample.py`, then
`python train.py --synthetic`, then `python evaluate.py --synthetic`, then `streamlit run app.py`.
These use separate folders (`data_synthetic/`, `artifacts_synthetic/`), and every page then shows a
red **SYNTHETIC — UI TEST ONLY** banner. Those numbers mean nothing.

## Deploying the website (Streamlit Community Cloud, free)

The website needs the trained files in `artifacts/`, but the dataset is far too large for GitHub.
So you train on your laptop and commit only the small output files:

1. Run `python train.py` and `python evaluate.py` locally on the real data.
2. Commit the outputs. The `-f` flag is needed because `artifacts/` is git-ignored:
   `git add -f artifacts/ && git commit -m "Add trained artifacts" && git push`.
   GitHub refuses files over 100 MB. If `artifacts/model.joblib` is bigger than that, lower
   `RF_N_ESTIMATORS` or `RF_MAX_DEPTH` in `config.py` and retrain.
3. Go to https://share.streamlit.io, sign in with GitHub, and click **Create app**. Choose repo
   `RividyathaSathakshi/IOT-IDS`, branch `main`, main file `app.py`. The repo is private, so allow
   Streamlit to access private repos when it asks.
4. Streamlit gives you a link like `https://<your-app-name>.streamlit.app`. That is your deployment link.

If you deploy without step 2, the site loads but only shows "No trained model found".

## How the important choices work

- **Labels:** the label column is found by name, its unique values are printed, and labels are mapped
  by prefix (`DDoS-` to DDoS, `DoS-` to DoS, `Recon-` and VulnerabilityScan to Recon, `Mirai-` to
  Mirai, `…Spoofing` to Spoofing, `…BruteForce` to BruteForce, SqlInjection / XSS /
  BrowserHijacking / CommandInjection / Backdoor_Malware / Uploading_Attack to Web-based).
  An unknown label stops the script.
- **Feature selection:** features are ranked by Random Forest importance. Models are trained with the
  top 10, 15, 20 and all features, and the smallest k within 1 percentage point of "all" (macro F1) is
  chosen. k is chosen on a validation split taken from the training set, so the test set is only used
  in `evaluate.py`.
- **Rules:** each threshold is a high percentile of benign **training** values. A rule is kept only if
  at least 90 % of the training flows it matches are its category and it matches at most 0.1 % of
  benign flows. Otherwise it is disabled, and the website says why.
- **Be honest in your report:** the test set is sampled per class, so it has far more attacks than
  real traffic. Some CICIoT2023 features (such as `IAT`) can inflate scores. If the hybrid isn't
  better than ML-only, the Comparison page will show that.

## EXPERIMENTAL: `live_capture.py`

This script computes **approximations** of the CICIoT2023 features from windows of 100 packets. It is
not part of the evaluated system. Validate it first: run
`python live_capture.py --pcap file.pcap --compare --true-class Benign` on CICIoT2023 PCAP files and
check that our feature medians match the dataset's. Only then try
`sudo python live_capture.py --iface wlan0`. It needs `pip install scapy`.

## 2-minute demo script

| Time | Page | What to do and say |
|---|---|---|
| 0:00–0:20 | Overview | "IoT devices are too small for heavy security software. We check each flow in two stages: fast rules, then a Random Forest." Point at the diagram. |
| 0:20–0:45 | Training results | Show the class counts. Explain the feature table: "the smallest model within 1 point of using all features". Point out that every rule threshold comes from training data. |
| 0:45–1:15 | Comparison | "Same unseen test set for all three versions." Read macro F1, the false-positive rate, and the share of flows the rules handled. Say honestly which version won. |
| 1:15–1:45 | Live demo | Press **Start**, raise the speed, press **Inject attack burst**. Point at the feed (Rule vs ML), the counters, and CPU/RAM. |
| 1:45–2:00 | Try one flow | Pick a class and press **Pick a random test flow**. Show which stage caught it and whether it was right. |
