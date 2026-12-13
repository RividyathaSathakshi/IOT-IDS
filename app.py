"""
app.py - The demo website (Streamlit).

Run:   streamlit run app.py

Pages (choose them in the left sidebar):
  1. Overview          - what the project is and how the pipeline works
  2. Training results  - dataset counts, feature selection, chosen features, rules
  3. Comparison        - signature-only vs ML-only vs hybrid on the same test set
  4. Live demo         - replays real test flows through the real hybrid pipeline
  5. Try one flow      - step-by-step view of how ONE flow is handled

IMPORTANT: this file never contains result numbers. Every number on screen is
read from the files that train.py and evaluate.py write (results.json,
evaluation.json, rules.json, features.json, test.csv) or is computed live
by the real pipeline (pipeline.HybridIDS).
"""

import json
import os
import re
import time
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import psutil
import streamlit as st

import config
from data_utils import CATEGORY_COL, ORIGINAL_LABEL_COL, SOURCE_COL
from pipeline import HybridIDS
from rules import describe_rule

st.set_page_config(page_title="Hybrid IoT IDS", page_icon="🛡️", layout="wide")

# ---------------------------------------------------------------------------
# Look and feel: colours (checked for colour-blind safety on the navy
# background) and a little CSS for big, projector-friendly text.
# ---------------------------------------------------------------------------
NAVY, CARD, TEAL, TEXT, MUTED = "#0b1730", "#13284d", "#2dd4bf", "#e8f1ff", "#9fb3d1"
VERSION_COLORS = {                      # one fixed colour per IDS version
    "Signature-only": "#d95926",        # orange
    "ML-only (Random Forest)": "#3987e5",  # blue
    "Hybrid (Rules + RF)": "#199e70",   # aqua / teal
    "Baseline: Decision Tree": "#c98500",  # yellow
}
STAGE_COLORS = {"Rule alerts": "#d95926", "ML alerts": "#3987e5"}
MAIN3 = ["Signature-only", "ML-only (Random Forest)", "Hybrid (Rules + RF)"]

st.markdown(f"""
<style>
  h1 {{ font-size: 2.6rem !important; color: {TEAL}; }}
  h2 {{ font-size: 2.0rem !important; }}
  h3 {{ font-size: 1.5rem !important; }}
  .big-caption {{ font-size: 1.1rem; color: {MUTED}; margin-top: -0.4rem; }}
  .card {{ background: {CARD}; border-radius: 12px; padding: 1rem 1.2rem;
           border-left: 6px solid {TEAL}; height: 100%; }}
  .card h4 {{ margin: 0 0 .4rem 0; color: {TEXT}; font-size: 1.3rem; }}
  .synthetic {{ background: #7f1d1d; color: #fff; font-weight: 800;
                font-size: 1.4rem; text-align: center; padding: .6rem;
                border-radius: 10px; margin-bottom: 1rem; letter-spacing: .05em; }}
  .real-tag {{ background: {CARD}; color: {TEAL}; font-weight: 700;
               padding: .4rem .8rem; border-radius: 8px; display: inline-block; }}
  [data-testid="stMetricValue"] {{ font-size: 2.2rem; }}
</style>
""", unsafe_allow_html=True)


def caption(text: str):
    """The one plain-English sentence under each chart."""
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)   # **bold** -> <b>bold</b>
    st.markdown(f"<div class='big-caption'>ℹ️ {text}</div>", unsafe_allow_html=True)


def style(fig, height=420):
    """Same look for every plotly chart: navy background, large fonts."""
    fig.update_layout(template="plotly_dark", height=height,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(size=17, color=TEXT),
                      margin=dict(l=10, r=10, t=60, b=10),
                      legend=dict(orientation="h", yanchor="top", y=-0.12, x=0))
    fig.update_xaxes(gridcolor="#1f3a66", zerolinecolor="#1f3a66")
    fig.update_yaxes(gridcolor="#1f3a66", zerolinecolor="#1f3a66")
    fig.update_traces(cliponaxis=False, selector=dict(type="bar"))  # labels not cut off
    return fig


# ---------------------------------------------------------------------------
# Loading the files made by train.py / evaluate.py
# ---------------------------------------------------------------------------
def choose_source():
    """Use the REAL artifacts if they exist, otherwise the synthetic ones."""
    for synthetic in (False, True):
        folder = config.SYNTHETIC_ARTIFACTS_DIR if synthetic else config.ARTIFACTS_DIR
        if os.path.exists(os.path.join(folder, "model.joblib")):
            return synthetic
    return None


def read_json(name, synthetic):
    path = os.path.join(config.SYNTHETIC_ARTIFACTS_DIR if synthetic
                        else config.ARTIFACTS_DIR, name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


@st.cache_resource
def load_ids(synthetic):
    """The REAL hybrid pipeline (same class that evaluate.py measured)."""
    return HybridIDS(synthetic)


@st.cache_data
def load_test(synthetic):
    folder = config.SYNTHETIC_ARTIFACTS_DIR if synthetic else config.ARTIFACTS_DIR
    return pd.read_csv(os.path.join(folder, "test.csv"))


SYNTHETIC = choose_source()
if SYNTHETIC is None:
    st.title("🛡️ Lightweight Hybrid IDS for IoT Networks")
    st.error("No trained model found. Put the CICIoT2023 CSV files in ./data/ and run:\n\n"
             "`python train.py`  →  `python evaluate.py`  →  `streamlit run app.py`")
    st.stop()

RESULTS = read_json("results.json", SYNTHETIC)
EVAL = read_json("evaluation.json", SYNTHETIC)
FEATURES = read_json("features.json", SYNTHETIC)
RULES = read_json("rules.json", SYNTHETIC)
MAPPING = read_json("mapping.json", SYNTHETIC)
DATA_NAME = config.SYNTHETIC_BANNER if SYNTHETIC else "CICIoT2023"


def source_banner():
    """Big red banner on every page when synthetic files are used."""
    if SYNTHETIC:
        st.markdown(f"<div class='synthetic'>⚠️ {config.SYNTHETIC_BANNER} ⚠️ — "
                    "fake random data, the numbers below mean NOTHING. Add the real "
                    "CICIoT2023 CSVs to ./data/ and re-run train.py + evaluate.py.</div>",
                    unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
st.sidebar.markdown(f"## 🛡️ Hybrid IoT IDS")
PAGE = st.sidebar.radio("Go to page", ["1. Overview", "2. Training results",
                                       "3. Comparison", "4. Live demo (replay)",
                                       "5. Try one flow"])
st.sidebar.markdown("---")
if SYNTHETIC:
    st.sidebar.error(f"Data: {config.SYNTHETIC_BANNER}")
else:
    st.sidebar.success("Data: real CICIoT2023 sample")


# ===========================================================================
# PAGE 1 - Overview
# ===========================================================================
def page_overview():
    source_banner()
    st.title("A Lightweight Hybrid Intrusion Detection System for IoT Networks")
    st.markdown(
        "IoT devices (cameras, sensors, smart plugs) are easy targets for attacks, "
        "but they are too small to run heavy security software. Our system checks "
        "every **network flow** (a short summary of the packets between two devices) "
        "in **two stages**. First, a few **simple rules** catch obvious attacks "
        "instantly, like a security guard who recognises known troublemakers. "
        "Flows that no rule catches go to a **Random Forest** machine-learning model, "
        f"trained on the {'synthetic test sample' if SYNTHETIC else 'CICIoT2023 dataset'}, "
        "which recognises less obvious attacks. This keeps the system light and fast "
        "while still catching many kinds of attacks.")

    st.subheader("How a flow travels through the system")
    st.graphviz_chart(f"""
    digraph G {{
      rankdir=LR; bgcolor="transparent";
      node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=18,
            fillcolor="{CARD}", color="{TEAL}", fontcolor="{TEXT}", penwidth=2];
      edge [color="{TEAL}", fontcolor="{TEXT}", fontname="Helvetica", fontsize=15, penwidth=2];
      cap [label="📡 Capture\\n(traffic flow)"];
      rules [label="📜 Stage 1\\nRule engine"];
      ml [label="🌲 Stage 2\\nRandom Forest"];
      sig [label="🚨 Signature alert", fillcolor="#5a2a14"];
      mla [label="🚨 ML alert\\n+ category + confidence", fillcolor="#173a66"];
      ok  [label="✅ Normal\\n(logged, no alert)", fillcolor="#123d33"];
      cap -> rules;
      rules -> sig [label="rule matched"];
      rules -> ml  [label="no rule matched"];
      ml -> mla [label="attack"];
      ml -> ok  [label="benign"];
    }}""")

    st.subheader("The three possible outcomes")
    c1, c2, c3 = st.columns(3)
    c1.markdown("<div class='card'><h4>🚨 Signature alert</h4>A rule matched. "
                "We report the rule's attack category and the rule's name. "
                "Very fast, easy to explain.</div>", unsafe_allow_html=True)
    c2.markdown("<div class='card'><h4>🚨 ML alert</h4>No rule matched, but the "
                "Random Forest says it is an attack. We report the predicted category "
                "and how confident the model is.</div>", unsafe_allow_html=True)
    c3.markdown("<div class='card'><h4>✅ Normal</h4>No rule matched and the Random "
                "Forest says it is benign. The flow is logged, no alert is raised."
                "</div>", unsafe_allow_html=True)

    st.subheader("The 8 classes")
    st.markdown("**Benign** + 7 attack categories: DDoS, DoS, Recon, Web-based, "
                "BruteForce, Spoofing, Mirai. The original dataset labels were grouped "
                "into these using their name prefixes (see *Training results*).")


# ===========================================================================
# PAGE 2 - Training results
# ===========================================================================
def page_training():
    source_banner()
    st.title("Training results")
    if RESULTS is None:
        st.error("results.json not found - run `python train.py`.")
        return
    st.markdown(f"<span class='real-tag'>Data: {DATA_NAME} · {RESULTS['files_read']} "
                f"CSV file(s) read · {RESULTS['n_features_total']} numeric features · "
                f"label column '{RESULTS['label_column']}'</span>", unsafe_allow_html=True)

    # ---- class counts
    st.subheader("Dataset: flows per class (after sampling and cleaning)")
    counts = pd.Series(RESULTS["class_counts_after_cleaning"]).reindex(config.CLASSES)
    fig = go.Figure(go.Bar(x=counts.index, y=counts.values, marker_color=TEAL,
                           text=counts.values, textposition="outside",
                           hovertemplate="%{x}: %{y:,} flows<extra></extra>"))
    st.plotly_chart(style(fig, 400), width="stretch")
    caption("Each bar shows how many flows of that class we kept for training and "
            f"testing (at most {config.ROWS_PER_CLASS:,} per class, so big classes "
            "do not drown out small ones).")
    cl = RESULTS["cleaning"]
    st.markdown(f"Cleaning: **{cl['rows_sampled']:,}** sampled rows → "
                f"**{cl['after_dropping_missing']:,}** after removing missing values → "
                f"**{cl['after_dropping_duplicates']:,}** after removing duplicates → "
                f"**{cl['final_rows']:,}** final rows. Split 80/20: "
                f"**{RESULTS['n_train']:,}** training flows, **{RESULTS['n_test']:,}** test flows.")
    with st.expander("Show the label → category mapping (mapping.json)"):
        st.dataframe(pd.DataFrame(list(MAPPING.items()), columns=["Original label", "Category"]),
                     width="stretch", hide_index=True)

    # ---- feature selection
    st.subheader("Feature selection: how many features do we need?")
    sel = pd.DataFrame(RESULTS["feature_selection"])
    table = pd.DataFrame({
        "Top-k features": sel["label"],
        "Macro F1 (validation)": sel["macro_f1"].round(4),
        "Model size (KB)": sel["model_size_kb"].round(0).astype(int),
        "Avg prediction time per flow (ms)": sel["avg_prediction_ms_per_flow"].round(4),
        "Chosen": np.where(sel["k"] == RESULTS["chosen_k"], "✅", ""),
    })
    st.dataframe(table, width="stretch", hide_index=True)
    caption(f"We tried the top 10, 15, 20 and all features and picked the SMALLEST "
            f"number whose macro F1 is within {RESULTS['f1_tolerance'] * 100:.0f} "
            "percentage point of using all features. F1 was measured on a validation "
            "part of the training set, so the test set stayed unseen.")

    fig = go.Figure(go.Bar(x=sel["label"], y=sel["macro_f1"], marker_color=TEAL,
                           text=sel["macro_f1"].round(3), textposition="outside",
                           hovertemplate="k=%{x}: macro F1 %{y:.4f}<extra></extra>"))
    fig.update_layout(title="Macro F1 for each number of features")
    fig.update_xaxes(title="number of top features (k)", type="category")
    st.plotly_chart(style(fig, 360), width="stretch")
    caption("Taller bars mean better detection across all 8 classes; if the bars are "
            "almost equal, the smaller model is just as good and lighter.")

    # ---- chosen features
    st.subheader(f"The {len(FEATURES['selected_features'])} chosen features (features.json)")
    imp = pd.Series(FEATURES["importance_ranking"])[FEATURES["selected_features"]]
    fig = go.Figure(go.Bar(x=imp.values[::-1], y=imp.index[::-1], orientation="h",
                           marker_color=TEAL,
                           hovertemplate="%{y}: importance %{x:.4f}<extra></extra>"))
    fig.update_xaxes(title="Random Forest importance")
    st.plotly_chart(style(fig, 60 + 32 * len(imp)), width="stretch")
    caption("Longer bars are features the Random Forest relied on more to tell "
            "attacks apart; both training and the demo read this list from features.json.")

    # ---- rules
    st.subheader("Stage 1: the rule engine (rules.json)")
    st.markdown("Thresholds were chosen from the **training data only**: each one is "
                "a high percentile of what normal (benign) traffic shows, and a rule is "
                f"kept only if ≥ {config.MIN_RULE_PRECISION:.0%} of the training flows it "
                f"matches are its category and it matches ≤ {config.MAX_RULE_BENIGN_RATE:.1%} "
                "of benign flows.")
    for r in RULES:
        status = "✅" if r["enabled"] else "⛔"
        with st.container(border=True):
            st.markdown(f"**{status} {r['name']} → {r['category']}**  \n{r['idea']}  \n"
                        f"`{describe_rule(r)}`")
            if r["enabled"]:
                s = r["train_stats"]
                st.markdown(f"On training data: catches **{s['coverage']:.1%}** of "
                            f"{r['category']} flows, precision **{s['precision']:.1%}**, "
                            f"matches **{s['benign_match_rate']:.2%}** of benign flows "
                            f"(feature chosen by: {r['chosen_by']}).")


# ===========================================================================
# PAGE 3 - Comparison
# ===========================================================================
def page_comparison():
    source_banner()
    st.title("Signature-only vs ML-only vs Hybrid")
    if EVAL is None:
        st.error("evaluation.json not found - run `python evaluate.py`.")
        return
    V = EVAL["versions"]
    labels = EVAL["labels"]
    st.markdown(f"<span class='real-tag'>All versions tested on the same "
                f"{EVAL['n_test_flows']:,} test flows ({EVAL['data_source']})</span>",
                unsafe_allow_html=True)

    # ---- metrics table
    st.subheader("Key numbers")
    rows = []
    for name, m in V.items():
        rows.append({"Version": name,
                     "Accuracy": m["accuracy"], "Macro F1": m["macro_f1"],
                     "False-positive rate": m["false_positive_rate"],
                     "Attack detection rate": m["attack_detection_rate"],
                     "CPU time total (s)": m["total_cpu_seconds"],
                     "CPU ms / flow (batch)": m["avg_cpu_ms_per_flow"],
                     "Latency ms / flow (one at a time)": m["single_flow_latency_ms"],
                     "Peak RAM (MB)": m["peak_memory_mb"]})
    df = pd.DataFrame(rows)
    st.dataframe(df.style.format({
        "Accuracy": "{:.4f}", "Macro F1": "{:.4f}", "False-positive rate": "{:.4f}",
        "Attack detection rate": "{:.4f}", "CPU time total (s)": "{:.3f}",
        "CPU ms / flow (batch)": "{:.4f}", "Latency ms / flow (one at a time)": "{:.3f}",
        "Peak RAM (MB)": "{:.0f}"}), width="stretch", hide_index=True)
    share = EVAL["hybrid_rule_share"]
    rp = share["rule_precision_on_test"]
    st.markdown(f"In the hybrid, the **rules handled {share['share_handled_by_rules']:.1%}** "
                f"of flows ({share['flows_handled_by_rules']:,}); the other "
                f"{share['flows_sent_to_ml']:,} went to the Random Forest. "
                + (f"Rule decisions had the correct category **{rp:.1%}** of the time."
                   if rp is not None else ""))
    best = max(MAIN3, key=lambda n: V[n]["macro_f1"])
    caption(f"Macro F1 treats all 8 classes equally (1.0 = perfect). On this test set "
            f"the highest macro F1 among the three main versions is **{best}**. "
            "False-positive rate = share of normal flows that were wrongly alerted. "
            "The Decision Tree row is an extra baseline.")

    # ---- confusion matrices
    st.subheader("Confusion matrices")
    cols = st.columns(3)
    for col, name in zip(cols, MAIN3):
        cm = np.array(V[name]["confusion_matrix"], dtype=float)
        row_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100
        fig = go.Figure(go.Heatmap(
            z=row_pct, x=labels, y=labels, zmin=0, zmax=100,
            colorscale=[[0, NAVY], [1, TEAL]], showscale=False,
            text=cm.astype(int), texttemplate="%{text}", textfont=dict(size=12),
            hovertemplate="true %{y} → predicted %{x}<br>%{text} flows "
                          "(%{z:.1f}% of true %{y})<extra></extra>"))
        fig.update_layout(title=name)
        fig.update_xaxes(title="predicted", tickangle=45)
        fig.update_yaxes(title="true class", autorange="reversed")
        col.plotly_chart(style(fig, 480), width="stretch")
    caption("Each row is the real class and each column is what the system said; a "
            "bright diagonal means correct answers, and bright cells off the diagonal "
            "show which classes get confused (numbers are flow counts).")

    # ---- per-class bars
    st.subheader("Per-class results")
    metric = st.radio("Show", ["recall", "precision", "f1"], horizontal=True,
                      format_func=lambda s: {"recall": "Recall (attacks caught)",
                                             "precision": "Precision (alerts that were right)",
                                             "f1": "F1"}[s])
    fig = go.Figure()
    for name in MAIN3:
        pc = V[name]["per_class"]
        fig.add_bar(name=name, x=labels, y=[pc[c][metric] for c in labels],
                    marker_color=VERSION_COLORS[name],
                    hovertemplate=name + "<br>%{x}: %{y:.3f}<extra></extra>")
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08)
    fig.update_yaxes(range=[0, 1.05], title=metric)
    st.plotly_chart(style(fig, 440), width="stretch")
    caption(f"For every class, the three bars show the {metric} of each version, so "
            "you can see which classes the rules alone miss and where the ML helps.")

    # ---- latency
    st.subheader("Speed")
    c1, c2 = st.columns(2)
    for col, key, title, sentence in [
        (c1, "avg_cpu_ms_per_flow", "CPU time per flow, batch (ms)",
         "Average CPU time per flow when the whole test set is processed at once; lower is lighter."),
        (c2, "single_flow_latency_ms", "Latency per flow, one at a time (ms)",
         f"Average time to answer for one single flow (measured on "
         f"{EVAL['single_flow_timing_samples']} flows), like a live IDS would; lower is faster.")]:
        names = list(V.keys())
        fig = go.Figure(go.Bar(x=names, y=[V[n][key] for n in names],
                               marker_color=[VERSION_COLORS[n] for n in names],
                               text=[f"{V[n][key]:.4f}" for n in names],
                               textposition="outside",
                               hovertemplate="%{x}: %{y:.4f} ms<extra></extra>"))
        fig.update_layout(title=title)
        col.plotly_chart(style(fig, 420), width="stretch")
        with col:
            caption(sentence)


# ===========================================================================
# PAGE 4 - Live demo (replay)
# ===========================================================================
BURST_SIZE = 40      # flows in one "Inject attack burst"
FEED_LEN = 15        # rows shown in the alert feed
HISTORY_LEN = 120    # points kept in the live charts


def reset_live(test):
    """Fresh replay state: a shuffled order of the test flows."""
    rng = np.random.default_rng()
    st.session_state.live = {
        "order": rng.permutation(len(test)).tolist(), "pos": 0, "burst": [],
        "running": False, "checked": 0, "rule": 0, "ml": 0, "normal": 0,
        "correct": 0, "feed": [], "history": [],
    }


def process_flows(ids, test, n):
    """Send the next n flows through the REAL hybrid pipeline."""
    s = st.session_state.live
    tick = {"rule": 0, "ml": 0}
    for _ in range(n):
        if s["burst"]:
            idx, src = s["burst"].pop(0), "burst"
        elif s["pos"] < len(s["order"]):
            idx, src = s["order"][s["pos"]], "replay"
            s["pos"] += 1
        else:
            s["running"] = False           # reached the end of the test set
            break
        row = test.iloc[idx]
        result = ids.classify_flow(row)     # <-- the actual system decision
        s["checked"] += 1
        s["correct"] += int(result["category"] == row[CATEGORY_COL])
        if result["outcome"] == "Normal (no alert)":
            s["normal"] += 1
            continue
        kind = "Rule" if result["stage"] == "Rule" else "ML"
        s["rule" if kind == "Rule" else "ml"] += 1
        tick["rule" if kind == "Rule" else "ml"] += 1
        s["feed"].insert(0, {
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Source": f"flow #{int(row['flow_id'])}"
                      + (" 💥" if src == "burst" else ""),
            "Category": result["category"],
            "Caught by": kind,
            "Rule / confidence": result["rule"] if kind == "Rule"
                                 else f"{result['confidence']:.0%}",
            "True label": row[ORIGINAL_LABEL_COL],
            "Correct?": "✅" if result["category"] == row[CATEGORY_COL] else "❌",
        })
    del s["feed"][FEED_LEN * 4:]
    proc = st.session_state.proc
    s["history"].append({"t": datetime.now().strftime("%H:%M:%S"),
                         "Rule alerts": tick["rule"], "ML alerts": tick["ml"],
                         "cpu": proc.cpu_percent(None),
                         "ram": proc.memory_info().rss / 2**20})
    del s["history"][:-HISTORY_LEN]


def page_live():
    source_banner()
    if SYNTHETIC:
        st.title(f"Live demo — replaying {config.SYNTHETIC_BANNER} flows")
    else:
        st.title("Live demo — Replaying real CICIoT2023 test traffic")
    ids, test = load_ids(SYNTHETIC), load_test(SYNTHETIC)
    if "proc" not in st.session_state:
        st.session_state.proc = psutil.Process()
        st.session_state.proc.cpu_percent(None)   # first call starts the measurement
    if "live" not in st.session_state:
        reset_live(test)
    s = st.session_state.live

    st.markdown(f"Each flow from the held-out test set ({len(test):,} flows, never seen "
                "in training) goes through the **real hybrid pipeline** "
                "(rules → Random Forest), exactly as in evaluate.py. Note: the test set was "
                "sampled per class, so attacks are far more common here than in a real network.")

    c1, c2, c3, c4, c5 = st.columns([3, 1, 1, 1, 2])
    c1.slider("Speed (flows per second)", 1, 50, 5, key="speed")
    if c2.button("▶ Start", width="stretch", type="primary"):
        s["running"] = True
    if c3.button("⏸ Pause", width="stretch"):
        s["running"] = False
    if c4.button("⟲ Reset", width="stretch"):
        reset_live(test)
        s = st.session_state.live
    if c5.button("💥 Inject attack burst", width="stretch"):
        attacks = np.flatnonzero(test[CATEGORY_COL].to_numpy() != config.BENIGN)
        if len(attacks):
            pick = np.random.default_rng().choice(attacks, min(BURST_SIZE, len(attacks)),
                                                  replace=False)
            s["burst"].extend(pick.tolist())
            s["running"] = True

    live_panel(ids, test)


@st.fragment(run_every=1.0)
def live_panel(ids, test):
    """Re-runs every second: process `speed` flows, then redraw the panel."""
    s = st.session_state.live
    if s["running"]:
        process_flows(ids, test, st.session_state.speed)

    status = "🟢 running" if s["running"] else "⏸ paused"
    st.markdown(f"**Status:** {status} · position {s['pos']:,} / {len(s['order']):,}")

    m = st.columns(4)
    m[0].metric("Flows checked", f"{s['checked']:,}")
    m[1].metric("🚨 Rule alerts", f"{s['rule']:,}")
    m[2].metric("🚨 ML alerts", f"{s['ml']:,}")
    m[3].metric("✅ Normal", f"{s['normal']:,}")
    m = st.columns(4)
    m[0].metric("Correct so far", f"{s['correct'] / s['checked']:.1%}" if s["checked"] else "—")
    proc = st.session_state.proc
    m[1].metric("App CPU (psutil)", f"{s['history'][-1]['cpu']:.0f}%" if s["history"] else "—")
    m[2].metric("App RAM (psutil)", f"{proc.memory_info().rss / 2**20:.0f} MB")
    m[3].metric("Burst flows queued", f"{len(s['burst'])}")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Live alert feed")
        if s["feed"]:
            st.dataframe(pd.DataFrame(s["feed"][:FEED_LEN]), width="stretch",
                         hide_index=True)
        else:
            st.info("No alerts yet — press ▶ Start.")
    with right:
        hist = pd.DataFrame(s["history"])
        fig = go.Figure()
        if len(hist):
            for key in ["Rule alerts", "ML alerts"]:
                fig.add_scatter(x=hist["t"], y=hist[key], name=key, mode="lines",
                                line=dict(color=STAGE_COLORS[key], width=2))
        fig.update_layout(title="Alerts per second")
        fig.update_yaxes(rangemode="tozero")
        st.plotly_chart(style(fig, 300), width="stretch")
        caption("Each line shows how many alerts each stage raised in every second of the replay.")
        fig = go.Figure()
        if len(hist):
            fig.add_scatter(x=hist["t"], y=hist["cpu"], name="App CPU %", mode="lines",
                            line=dict(color=TEAL, width=2))
        fig.update_layout(title="This app's CPU usage (%)")
        fig.update_yaxes(rangemode="tozero")
        st.plotly_chart(style(fig, 240), width="stretch")
        caption("CPU used by this website process itself (measured with psutil), "
                "including drawing the page — the IDS alone uses less.")


# ===========================================================================
# PAGE 5 - Try one flow
# ===========================================================================
def page_one_flow():
    source_banner()
    st.title("Try one flow")
    ids, test = load_ids(SYNTHETIC), load_test(SYNTHETIC)

    c1, c2 = st.columns([2, 1])
    choice = c1.selectbox("Pick a flow whose TRUE class is", ["Any class"] + config.CLASSES)
    if c2.button("🎲 Pick a random test flow", width="stretch", type="primary") \
            or "one_flow" not in st.session_state:
        pool = test if choice == "Any class" else test[test[CATEGORY_COL] == choice]
        if len(pool) == 0:
            st.warning(f"No {choice} flows in the test set.")
            return
        st.session_state.one_flow = int(pool.sample(1).index[0])
    row = test.loc[st.session_state.one_flow]

    st.markdown(f"<span class='real-tag'>Test flow #{int(row['flow_id'])} · "
                f"from {row[SOURCE_COL]} · true label: {row[ORIGINAL_LABEL_COL]} "
                f"({row[CATEGORY_COL]})</span>", unsafe_allow_html=True)
    with st.expander("Feature values of this flow", expanded=True):
        vals = pd.DataFrame({"Feature": ids.features,
                             "Value": [float(row[f]) for f in ids.features]})
        st.dataframe(vals, width="stretch", hide_index=True)

    start = time.perf_counter()
    result = ids.classify_flow(row)                  # the real pipeline
    took_ms = (time.perf_counter() - start) * 1000

    st.subheader("Step 1 — Rule engine")
    checks = pd.DataFrame(ids.rules.check_all(row))
    if len(checks):
        checks["matched"] = checks["matched"].map({True: "✅ MATCH", False: "—"})
        st.dataframe(checks.rename(columns={"rule": "Rule", "feature": "Feature",
                                            "value": "Value of this flow",
                                            "condition": "Alert if", "matched": "Result",
                                            "category": "Category"}),
                     width="stretch", hide_index=True)
    else:
        st.info("No rules are enabled.")

    if result["stage"] == "Rule":
        st.success(f"🚨 **Signature alert** from rule **{result['rule']}** → "
                   f"**{result['category']}**. The Random Forest is not needed (first "
                   "matching rule wins).")
    else:
        st.markdown("No rule matched → the flow goes to Stage 2.")
        st.subheader("Step 2 — Random Forest")
        probs = pd.Series(result["probabilities"]).reindex(
            [c for c in config.CLASSES if c in result["probabilities"]])
        fig = go.Figure(go.Bar(
            x=probs.index, y=probs.values,
            marker_color=[TEAL if c == result["category"] else "#3b5b8c" for c in probs.index],
            text=[f"{p:.0%}" for p in probs.values], textposition="outside",
            hovertemplate="%{x}: %{y:.3f}<extra></extra>"))
        fig.update_yaxes(range=[0, 1.1], title="probability")
        st.plotly_chart(style(fig, 380), width="stretch")
        caption("The model's probability for each class; the highlighted bar is its answer.")
        if result["outcome"] == "ML alert":
            st.warning(f"🚨 **ML alert**: **{result['category']}** with "
                       f"{result['confidence']:.1%} confidence.")
        else:
            st.info(f"✅ **Normal** (benign, {result['confidence']:.1%} confidence) — "
                    "logged, no alert.")

    st.subheader("Verdict")
    correct = result["category"] == row[CATEGORY_COL]
    (st.success if correct else st.error)(
        f"System said **{result['category']}** (by {result['stage']}), true class is "
        f"**{row[CATEGORY_COL]}** → {'✅ correct' if correct else '❌ wrong'}. "
        f"Decision took {took_ms:.2f} ms.")


{"1. Overview": page_overview, "2. Training results": page_training,
 "3. Comparison": page_comparison, "4. Live demo (replay)": page_live,
 "5. Try one flow": page_one_flow}[PAGE]()
