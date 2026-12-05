"""AI-Based Network Intrusion Detection & Cyberattack Classification System
Streamlit dashboard.

Run with:   streamlit run app/dashboard.py
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# If the user clicks "Run" on dashboard.py directly instead of `streamlit run`,
# automatically relaunch it with Streamlit using the project's virtual environment.
if __name__ == "__main__":
    import os
    import subprocess
    if os.environ.get("NIDS_STREAMLIT_LAUNCHED") != "1":
        try:
            from streamlit.runtime.scriptrunner import get_script_run_ctx
            in_streamlit = get_script_run_ctx() is not None
        except Exception:
            in_streamlit = False
        if not in_streamlit:
            venv_py = ROOT / ".venv" / "Scripts" / "python.exe"
            py = str(venv_py) if venv_py.exists() else sys.executable
            env = os.environ.copy()
            env["NIDS_STREAMLIT_LAUNCHED"] = "1"
            subprocess.run([py, "-m", "streamlit", "run", str(Path(__file__).resolve())], cwd=str(ROOT), env=env)
            sys.exit(0)

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(ROOT))

from src import config as C  # noqa: E402
from src.data_loader import map_label  # noqa: E402
from src.predictor import IDSPredictor  # noqa: E402

st.set_page_config(page_title="NIDS - Cyberattack Detection", page_icon="🛡️", layout="wide")

CATEGORY_COLORS = {
    "Normal": "#22c55e", "DrDoS_DNS": "#ef4444", "DrDoS_LDAP": "#f97316",
    "DrDoS_MSSQL": "#eab308", "DrDoS_NetBIOS": "#a855f7", "DrDoS_NTP": "#ec4899",
    "DrDoS_SNMP": "#06b6d4", "DrDoS_SSDP": "#14b8a6", "DrDoS_UDP": "#3b82f6",
    "Syn": "#b91c1c", "TFTP": "#8b5cf6", "UDP-lag": "#f59e0b", "Attack": "#ef4444",
}
SEVERITY_COLORS = {"Critical": "#b91c1c", "High": "#ea580c", "Medium": "#ca8a04", "None": "#16a34a"}
SEVERITY_ORDER = ["Critical", "High", "Medium"]

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem;}
      div[data-testid="stMetric"] {background: rgba(59,130,246,0.07); border: 1px solid rgba(59,130,246,0.25);
                                   padding: 12px 16px; border-radius: 12px;}
      .alert-box {padding: 10px 14px; border-radius: 10px; margin-bottom: 8px; color: white; font-size: 0.92rem;}
      .hero {padding: 18px 22px; border-radius: 14px;
             background: linear-gradient(120deg, #0f172a 0%, #1e3a8a 60%, #0e7490 100%); color: #f8fafc;}
      .hero h1 {color: #f8fafc; margin: 0 0 4px 0; font-size: 1.9rem;}
      .hero p {margin: 0; color: #cbd5e1;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Cached loaders
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading trained models ...")
def load_predictor() -> IDSPredictor:
    return IDSPredictor()


@st.cache_data
def load_metrics() -> dict:
    with open(C.METRICS_FILE) as fh:
        return json.load(fh)


@st.cache_data
def load_holdout() -> pd.DataFrame:
    return pd.read_parquet(C.PROCESSED_DIR / "holdout_sample.parquet")


@st.cache_data
def read_upload(data: bytes, name: str) -> pd.DataFrame:
    import io
    if name.endswith(".parquet"):
        return pd.read_parquet(io.BytesIO(data))
    return pd.read_csv(io.BytesIO(data), low_memory=False, encoding="latin-1")


def models_ready() -> bool:
    return C.METADATA_FILE.exists() and C.METRICS_FILE.exists()


def severity_badge(sev: str) -> str:
    return f"<span style='background:{SEVERITY_COLORS.get(sev, '#64748b')};color:white;padding:2px 8px;border-radius:8px;font-size:0.8rem'>{sev}</span>"


def run_analysis(df: pd.DataFrame, source: str, binary_model: str, multi_model: str):
    pred = load_predictor()
    t0 = time.perf_counter()
    res = pred.predict(df, binary_model, multi_model)
    elapsed = time.perf_counter() - t0
    truth = pred.true_labels(df)
    st.session_state["analysis"] = {
        "raw": df.reset_index(drop=True), "results": res, "truth": truth, "source": source,
        "binary_model": binary_model, "multi_model": multi_model, "elapsed": elapsed,
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
PAGES = [
    "🏠 Home Dashboard",
    "📤 Upload & Detect",
    "📊 Traffic Analysis",
    "🔍 Single Flow Prediction",
    "📡 Live Monitor (simulation)",
    "📈 Model Comparison",
    "🧮 Confusion Matrices",
    "🚨 Security Alerts",
    "ℹ️ About the Project",
]
with st.sidebar:
    st.markdown("## 🛡️ NIDS")
    st.caption("AI-Based Network Intrusion Detection & Cyberattack Classification")
    page = st.radio("Navigation", PAGES, label_visibility="collapsed")
    st.divider()
    if models_ready():
        meta = load_predictor().meta
        st.caption("**Active models**")
        st.write(f"Binary: `{meta['best_models']['binary']}`")
        st.write(f"Multiclass: `{meta['best_models']['multiclass']}`")
        a = st.session_state.get("analysis")
        if a is not None:
            n_att = int((a["results"]["Prediction"] == "Attack").sum())
            st.caption("**Last analysis**")
            st.write(f"{len(a['results']):,} flows · 🚨 {n_att:,} attacks")
    st.divider()
    st.caption("Dataset: CIC-DDoS2019 · Models: Decision Tree, Random Forest, SVM, XGBoost")

if not models_ready():
    st.error("No trained models found. Run `python train.py` first, then reload this page.")
    st.stop()

predictor = load_predictor()
meta = predictor.meta
metrics = load_metrics()
results = metrics["results"]
best = metrics["best_models"]


# ----------------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------------
def page_home():
    st.markdown(
        """<div class='hero'><h1>🛡️ Network Intrusion / Cyberattack Detection System</h1>
        <p>Machine-learning based detection of malicious network flows — binary (Normal vs Attack)
        and multiclass (attack category) classification trained on the CIC-DDoS2019 dataset.</p></div>""",
        unsafe_allow_html=True,
    )
    st.write("")
    bb, bm = results["binary"][best["binary"]], results["multiclass"][best["multiclass"]]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Flows in dataset (clean)", f"{meta['clean_stats']['rows_clean']:,}")
    c2.metric("Attack categories", len(meta["class_names"]) - 1)
    c3.metric("Detection rate (recall)", f"{bb['recall']:.2%}", help=f"Best binary model: {best['binary']}")
    c4.metric("False alarm rate", f"{bb['false_positive_rate']:.3%}")
    c5.metric("Multiclass macro-F1", f"{bm['f1']:.3f}", help=f"Best multiclass model: {best['multiclass']}")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Traffic composition (CIC-DDoS2019, after cleaning)")
        counts = pd.Series(meta["full_category_counts"]).sort_values(ascending=False)
        fig = px.bar(x=counts.index, y=counts.values, color=counts.index, log_y=True,
                     color_discrete_map=CATEGORY_COLORS, text=[f"{v:,}" for v in counts.values],
                     labels={"x": "Category", "y": "Flows (log scale)"})
        fig.update_layout(showlegend=False, height=380, margin=dict(t=10, b=10))
        st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader("Best models")
        tbl = pd.DataFrame([
            {"Task": "Binary", "Model": best["binary"], "Accuracy": bb["accuracy"],
             "Precision": bb["precision"], "Recall": bb["recall"], "F1": bb["f1"]},
            {"Task": "Multiclass", "Model": best["multiclass"], "Accuracy": bm["accuracy"],
             "Precision": bm["precision"], "Recall": bm["recall"], "F1": bm["f1"]},
        ])
        st.dataframe(tbl.style.format({c: "{:.4f}" for c in ["Accuracy", "Precision", "Recall", "F1"]}),
                     hide_index=True, width="stretch")
        st.caption("Multiclass precision / recall / F1 are macro-averaged across all categories.")
        st.subheader("Attack types detected")
        for cat in meta["class_names"]:
            if cat != C.NORMAL_LABEL:
                st.markdown(f"{severity_badge(C.SEVERITY[cat])} **{cat}** — {C.ATTACK_DESCRIPTIONS[cat]}",
                            unsafe_allow_html=True)

    a = st.session_state.get("analysis")
    st.divider()
    st.subheader("Latest traffic analysis")
    if a is None:
        st.info("No traffic analysed yet. Go to **📤 Upload & Detect** to upload a CSV or use the demo file.")
    else:
        r = a["results"]
        n, n_att = len(r), int((r["Prediction"] == "Attack").sum())
        top = r.loc[r["Prediction"] == "Attack", "Attack Category"].value_counts()
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total traffic records", f"{n:,}")
        k2.metric("Normal records", f"{n - n_att:,}")
        k3.metric("Suspicious records", f"{n_att:,}", f"{n_att / max(n, 1):.1%}", delta_color="inverse")
        k4.metric("Most detected attack", top.index[0] if len(top) else "—")


def page_upload():
    st.title("📤 Upload network traffic & detect attacks")
    st.write("Upload a CSV of network flows in **CIC-DDoS2019 / CICFlowMeter format** (same feature columns). "
             "If the file contains a `Label` column, the dashboard also measures detection accuracy.")
    c1, c2 = st.columns(2)
    names = meta["models_trained"]
    bmodel = c1.selectbox("Binary model (Normal vs Attack)", names, index=names.index(best["binary"]))
    mmodel = c2.selectbox("Multiclass model (attack category)", names, index=names.index(best["multiclass"]))

    up = st.file_uploader("Traffic file (.csv or .parquet)", type=["csv", "parquet"])
    d1, d2, _ = st.columns([1, 1, 2])
    demo_l = d1.button("▶ Use demo file (labelled)")
    demo_u = d2.button("▶ Use demo file (unlabelled)")

    df, source = None, None
    if up is not None:
        df, source = read_upload(up.getvalue(), up.name), up.name
    elif demo_l:
        df, source = pd.read_csv(C.SAMPLE_DIR / "sample_traffic_labeled.csv"), "sample_traffic_labeled.csv"
    elif demo_u:
        df, source = pd.read_csv(C.SAMPLE_DIR / "sample_traffic_unlabeled.csv"), "sample_traffic_unlabeled.csv"

    if df is not None:
        missing = predictor.missing_features(df)
        if missing:
            st.error(f"The file is missing {len(missing)} required feature column(s): {', '.join(missing[:15])}"
                     + (" ..." if len(missing) > 15 else ""))
            return
        with st.spinner(f"Analysing {len(df):,} flows ..."):
            run_analysis(df, source, bmodel, mmodel)

    a = st.session_state.get("analysis")
    if a is None:
        return
    r, truth = a["results"], a["truth"]
    n, n_att = len(r), int((r["Prediction"] == "Attack").sum())
    st.success(f"Analysed **{n:,}** flows from `{a['source']}` in {a['elapsed']:.2f}s "
               f"using {a['binary_model']} + {a['multi_model']}.")
    top = r.loc[r["Prediction"] == "Attack", "Attack Category"].value_counts()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total traffic records", f"{n:,}")
    k2.metric("Normal records", f"{n - n_att:,}")
    k3.metric("Suspicious records", f"{n_att:,}", f"{n_att / max(n, 1):.1%}", delta_color="inverse")
    k4.metric("Most detected attack", top.index[0] if len(top) else "—")

    g1, g2 = st.columns(2)
    with g1:
        fig = px.pie(r, names="Prediction", hole=0.5, color="Prediction",
                     color_discrete_map={"Normal": "#22c55e", "Attack": "#ef4444"},
                     title="Normal vs Attack")
        st.plotly_chart(fig, width="stretch")
    with g2:
        cats = r["Attack Category"].value_counts()
        fig = px.bar(x=cats.index, y=cats.values, color=cats.index, color_discrete_map=CATEGORY_COLORS,
                     title="Predicted category", labels={"x": "", "y": "Flows"}, text=cats.values)
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, width="stretch")

    if truth is not None:
        from sklearn.metrics import accuracy_score, f1_score, recall_score
        y_bin = (truth != C.NORMAL_LABEL).astype(int)
        p_bin = (r["Prediction"] == "Attack").astype(int)
        st.subheader("Accuracy against the file's ground-truth labels")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Binary accuracy", f"{accuracy_score(y_bin, p_bin):.4f}")
        m2.metric("Attack detection rate", f"{recall_score(y_bin, p_bin, zero_division=0):.4f}")
        m3.metric("Category accuracy", f"{accuracy_score(truth, r['Attack Category']):.4f}")
        m4.metric("Category macro-F1", f"{f1_score(truth, r['Attack Category'], average='macro', zero_division=0):.4f}")
        ct = pd.crosstab(truth.rename("Actual"), r["Attack Category"].rename("Predicted"))
        st.plotly_chart(px.imshow(ct, text_auto=True, color_continuous_scale="Blues", aspect="auto",
                                  title="Actual vs predicted category"), width="stretch")

    st.subheader("Per-flow results")
    show = pd.concat([r, a["raw"][[c for c in ["Flow Duration", "Flow Packets/s", "Packet Length Mean",
                                                "Subflow Fwd Bytes"] if c in a["raw"].columns]]], axis=1)
    if truth is not None:
        show.insert(0, "True Category", truth.values)
    only_att = st.checkbox("Show only suspicious flows")
    if only_att:
        show = show[show["Prediction"] == "Attack"]
    st.dataframe(show.head(5000), width="stretch", height=360)
    st.download_button("⬇ Download results (CSV)", pd.concat([a["raw"], r], axis=1).to_csv(index=False),
                       file_name="nids_predictions.csv", mime="text/csv")


def page_traffic():
    st.title("📊 Traffic analysis")
    a = st.session_state.get("analysis")
    if a is None:
        st.info("Showing the built-in held-out sample. Upload your own traffic in **📤 Upload & Detect**.")
        raw = load_holdout().head(5000)
        res = predictor.predict(raw)
    else:
        raw, res = a["raw"], a["results"]
    df = pd.concat([raw.reset_index(drop=True), res], axis=1)
    df.columns = [str(c).strip() for c in df.columns]

    num_cols = [c for c in predictor.features if c in df.columns]
    c1, c2 = st.columns(2)
    feat = c1.selectbox("Feature", num_cols, index=num_cols.index("Flow Duration") if "Flow Duration" in num_cols else 0)
    log = c2.checkbox("Log scale", value=True)
    plot_df = df[[feat, "Attack Category"]].copy()
    if log:
        plot_df[feat] = np.log1p(plot_df[feat].clip(lower=0))
    fig = px.box(plot_df, x="Attack Category", y=feat, color="Attack Category",
                 color_discrete_map=CATEGORY_COLORS, points=False,
                 title=f"{'log(1+' + feat + ')' if log else feat} by predicted category")
    st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        x = st.selectbox("X axis", num_cols, index=num_cols.index("Flow Duration") if "Flow Duration" in num_cols else 0, key="x")
    with c2:
        y = st.selectbox("Y axis", num_cols, index=min(1, len(num_cols) - 1), key="y")
    sc = df.sample(min(len(df), 4000), random_state=0)
    fig = px.scatter(sc, x=x, y=y, color="Attack Category", color_discrete_map=CATEGORY_COLORS,
                     log_x=True, log_y=True, opacity=0.6, title="Flow feature space")
    st.plotly_chart(fig, width="stretch")

    if "Destination Port" in df.columns:
        st.subheader("Most targeted destination ports (suspicious flows)")
        ports = df.loc[df["Prediction"] == "Attack", "Destination Port"].astype(int).value_counts().head(15)
        if len(ports):
            st.plotly_chart(px.bar(x=ports.index.astype(str), y=ports.values, labels={"x": "Port", "y": "Flows"},
                                   color_discrete_sequence=["#ef4444"]), width="stretch")
    st.subheader("Records")
    st.dataframe(df.head(2000), width="stretch", height=300)


def page_single():
    st.title("🔍 Single flow prediction")
    st.write("Pick a real flow from the held-out test set (never seen in training), optionally edit its key "
             "features and compare what each of the four algorithms predicts.")
    hold = load_holdout()
    true_cat = hold[C.LABEL_COL].map(map_label)
    cats = ["Any"] + sorted(true_cat.unique())
    c1, c2 = st.columns([1, 1])
    cat = c1.selectbox("True category of the sample", cats)
    pool = hold if cat == "Any" else hold[true_cat == cat]
    if c2.button("🎲 Random flow") or "single_idx" not in st.session_state or st.session_state.get("single_cat") != cat:
        st.session_state["single_idx"] = int(pool.sample(1).index[0])
        st.session_state["single_cat"] = cat
    row = hold.loc[[st.session_state["single_idx"]]].copy()
    st.caption(f"Original label: **{row[C.LABEL_COL].iloc[0]}**")

    imp = metrics["feature_importance"]["multiclass"].get(best["multiclass"]) or \
        next(iter(metrics["feature_importance"]["multiclass"].values()))
    top_feats = [f for f in list(imp)[:8] if f in row.columns]
    st.subheader("Key features (editable)")
    cols = st.columns(4)
    for i, f in enumerate(top_feats):
        row[f] = cols[i % 4].number_input(f, value=float(row[f].iloc[0]), format="%.2f", key=f"f_{f}_{st.session_state['single_idx']}")

    rows = []
    for name in meta["models_trained"]:
        out = predictor.predict(row, name, name).iloc[0]
        rows.append({"Model": name, "Prediction": out["Prediction"],
                     "Attack Probability": out["Attack Probability"],
                     "Attack Category": out["Attack Category"],
                     "Category Confidence": out["Category Confidence"]})
    out_df = pd.DataFrame(rows)
    final = predictor.predict(row).iloc[0]
    color = "#ef4444" if final["Prediction"] == "Attack" else "#22c55e"
    st.markdown(
        f"<div class='alert-box' style='background:{color}'><b>Best-model verdict:</b> "
        f"{final['Prediction']} — {final['Attack Category']} (attack probability {final['Attack Probability']:.2%}, "
        f"severity {final['Severity']})</div>", unsafe_allow_html=True)
    st.dataframe(out_df.style.format({"Attack Probability": "{:.2%}", "Category Confidence": "{:.2%}"}),
                 hide_index=True, width="stretch")

    proba = predictor.model("multiclass").predict_proba(predictor.prepare(row))[0]
    fig = px.bar(x=meta["class_names"], y=proba, color=meta["class_names"], color_discrete_map=CATEGORY_COLORS,
                 labels={"x": "Category", "y": "Probability"},
                 title=f"Category probabilities ({best['multiclass']})")
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, width="stretch")
    with st.expander("All feature values of this flow"):
        st.dataframe(row.T.rename(columns={row.index[0]: "value"}).astype(str), width="stretch")


def page_live():
    st.title("📡 Live monitor (simulation)")
    st.info("This page **replays held-out CIC-DDoS2019 flows** through the trained model to simulate a "
            "monitoring console. It is not capturing live packets — real-time capture would require a flow "
            "extractor such as CICFlowMeter feeding this model (see *Future work*).")
    hold = load_holdout()
    c1, c2, c3 = st.columns(3)
    n_batches = c1.slider("Batches", 5, 60, 20)
    batch = c2.slider("Flows per batch", 10, 500, 100, step=10)
    delay = c3.slider("Delay between batches (s)", 0.0, 2.0, 0.4, step=0.1)
    if not st.button("▶ Start monitoring", type="primary"):
        return
    k = st.columns(4)
    ph_total, ph_norm, ph_att, ph_rate = (c.empty() for c in k)
    ph_chart, ph_alerts = st.empty(), st.empty()
    history, alerts, total, attacks = [], [], 0, 0
    stream = hold.sample(min(len(hold), n_batches * batch), random_state=int(time.time()) % 10_000)
    for i in range(n_batches):
        chunk = stream.iloc[i * batch:(i + 1) * batch]
        if chunk.empty:
            break
        res = predictor.predict(chunk)
        total += len(res)
        att = res[res["Prediction"] == "Attack"]
        attacks += len(att)
        counts = res["Attack Category"].value_counts().to_dict()
        history.append({"batch": i + 1, **counts})
        now = datetime.now().strftime("%H:%M:%S")
        for (_, rr), (_, raw) in zip(att.iterrows(), chunk.iloc[att.index.to_numpy()].iterrows()):
            alerts.insert(0, {"Time": now, "Category": rr["Attack Category"], "Severity": rr["Severity"],
                              "Probability": rr["Attack Probability"],
                              "Flow Pkts/s": round(float(raw.get("Flow Packets/s", 0)), 1)})
        ph_total.metric("Flows inspected", f"{total:,}")
        ph_norm.metric("Normal", f"{total - attacks:,}")
        ph_att.metric("Attacks", f"{attacks:,}")
        ph_rate.metric("Attack ratio", f"{attacks / total:.1%}")
        hdf = pd.DataFrame(history).fillna(0).melt(id_vars="batch", var_name="Category", value_name="Flows")
        fig = px.area(hdf, x="batch", y="Flows", color="Category", color_discrete_map=CATEGORY_COLORS,
                      title="Flows per batch by predicted category")
        fig.update_layout(height=340, margin=dict(t=40, b=10))
        ph_chart.plotly_chart(fig, width="stretch", key=f"live_{i}")
        ph_alerts.dataframe(pd.DataFrame(alerts[:200]), width="stretch", height=280)
        time.sleep(delay)
    st.session_state.setdefault("live_alerts", [])
    st.session_state["live_alerts"] = alerts[:1000] + st.session_state["live_alerts"]
    st.success(f"Monitoring finished — {attacks:,} suspicious flows out of {total:,}. "
               "Alerts were added to **🚨 Security Alerts**.")


def page_compare():
    st.title("📈 Model comparison")
    task = st.radio("Task", ["binary", "multiclass"], horizontal=True,
                    format_func=lambda t: "Binary (Normal vs Attack)" if t == "binary" else "Multiclass (attack category)")
    res = results[task]
    rows = []
    for name, m in res.items():
        rows.append({"Model": name, "Accuracy": m["accuracy"], "Precision": m["precision"], "Recall": m["recall"],
                     "F1-score": m["f1"], "Train time (s)": m["train_time_sec"],
                     "Predict time (s)": m["predict_time_sec"], "Train rows": m["train_rows"],
                     "Best": "🏆" if name == best[task] else ""})
    tdf = pd.DataFrame(rows)
    st.dataframe(tdf.style.format({c: "{:.4f}" for c in ["Accuracy", "Precision", "Recall", "F1-score"]})
                 .highlight_max(subset=["Accuracy", "Precision", "Recall", "F1-score"], color="#bbf7d0"),
                 hide_index=True, width="stretch")
    if task == "multiclass":
        st.caption("Precision, recall and F1 are **macro-averaged** — every attack category counts equally, "
                   "so rare attacks (Botnet, Infiltration, WebAttack) strongly influence the score.")
    st.caption(f"Best model selected by F1-score (tie-break: recall): **{best[task]}**. "
               "SVM is trained on a stratified 30k-row subsample because RBF-SVM training scales quadratically.")
    melt = tdf.melt(id_vars="Model", value_vars=["Accuracy", "Precision", "Recall", "F1-score"],
                    var_name="Metric", value_name="Score")
    fig = px.bar(melt, x="Metric", y="Score", color="Model", barmode="group", text_auto=".4f",
                 color_discrete_sequence=px.colors.qualitative.Bold)
    fig.update_yaxes(range=[max(0, melt["Score"].min() - 0.05), 1.0])
    st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        for name, m in res.items():
            vals = [m["accuracy"], m["precision"], m["recall"], m["f1"], m["accuracy"]]
            fig.add_trace(go.Scatterpolar(r=vals, theta=["Accuracy", "Precision", "Recall", "F1", "Accuracy"],
                                          name=name, fill="toself", opacity=0.5))
        fig.update_layout(title="Radar view", polar=dict(radialaxis=dict(range=[max(0, melt['Score'].min() - 0.05), 1])))
        st.plotly_chart(fig, width="stretch")
    with c2:
        fig = px.bar(tdf, x="Model", y="Train time (s)", color="Model", log_y=True, title="Training time (log)",
                     color_discrete_sequence=px.colors.qualitative.Bold, text_auto=".1f")
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, width="stretch")

    if task == "multiclass":
        st.subheader("Per-category F1-score")
        rows = []
        for name, m in res.items():
            for cls in meta["class_names"]:
                rows.append({"Model": name, "Category": cls, "F1": m["classification_report"][cls]["f1-score"]})
        fig = px.bar(pd.DataFrame(rows), x="Category", y="F1", color="Model", barmode="group",
                     color_discrete_sequence=px.colors.qualitative.Bold)
        st.plotly_chart(fig, width="stretch")
    else:
        roc = C.FIGURES_DIR / "roc_binary.png"
        if roc.exists():
            st.subheader("ROC curves")
            st.image(str(roc), width=620)

    st.subheader("Feature importance")
    imps = metrics["feature_importance"][task]
    if imps:
        mname = st.selectbox("Model", list(imps), index=list(imps).index(best[task]) if best[task] in imps else 0)
        s = pd.Series(imps[mname]).sort_values().tail(20)
        fig = px.bar(x=s.values, y=s.index, orientation="h", labels={"x": "Importance", "y": ""},
                     color=s.values, color_continuous_scale="Reds", height=560)
        st.plotly_chart(fig, width="stretch")


def page_cm():
    st.title("🧮 Confusion matrices")
    c1, c2, c3 = st.columns(3)
    task = c1.selectbox("Task", ["binary", "multiclass"])
    model = c2.selectbox("Model", list(results[task]), index=list(results[task]).index(best[task]))
    norm = c3.checkbox("Normalise by actual class (row %)", value=True)
    m = results[task][model]
    names = ["Normal", "Attack"] if task == "binary" else meta["class_names"]
    cm = np.array(m["confusion_matrix"], dtype=float)
    z = cm / cm.sum(axis=1, keepdims=True) if norm else cm
    text = [[f"{z[i, j]:.2%}<br>({int(cm[i, j]):,})" if norm else f"{int(cm[i, j]):,}" for j in range(len(names))]
            for i in range(len(names))]
    fig = go.Figure(go.Heatmap(z=z, x=names, y=names, text=text, texttemplate="%{text}", colorscale="Blues"))
    fig.update_layout(xaxis_title="Predicted", yaxis_title="Actual", yaxis_autorange="reversed",
                      height=520 if task == "multiclass" else 420, title=f"{model} — {task}")
    st.plotly_chart(fig, width="stretch")
    if task == "binary":
        tn, fp, fn, tp = cm.ravel().astype(int)
        k = st.columns(4)
        k[0].metric("True Negatives (normal ✔)", f"{tn:,}")
        k[1].metric("False Positives (false alarms)", f"{fp:,}")
        k[2].metric("False Negatives (missed attacks)", f"{fn:,}")
        k[3].metric("True Positives (attacks caught)", f"{tp:,}")
    st.subheader("Classification report")
    rep = pd.DataFrame(m["classification_report"]).T
    st.dataframe(rep.style.format({"precision": "{:.4f}", "recall": "{:.4f}", "f1-score": "{:.4f}",
                                   "support": "{:,.0f}"}), width="stretch")


def page_alerts():
    st.title("🚨 Security alerts")
    a = st.session_state.get("analysis")
    frames = []
    if a is not None:
        r = a["results"]
        att = r[r["Prediction"] == "Attack"].copy()
        raw = a["raw"].loc[att.index]
        att["Flow #"] = att.index
        att["Flow Pkts/s"] = raw["Flow Packets/s"].round(1).values if "Flow Packets/s" in raw.columns else 0.0
        att["Source"] = a["source"]
        att["Time"] = a["time"]
        frames.append(att[["Time", "Source", "Flow #", "Attack Category", "Severity", "Attack Probability", "Flow Pkts/s"]]
                      .rename(columns={"Attack Category": "Category", "Attack Probability": "Probability"}))
    if st.session_state.get("live_alerts"):
        live = pd.DataFrame(st.session_state["live_alerts"])
        live["Source"], live["Flow #"] = "live monitor", np.nan
        frames.append(live)
    if not frames or sum(len(f) for f in frames) == 0:
        st.success("No alerts — analyse traffic in **📤 Upload & Detect** or run the **📡 Live Monitor**.")
        return
    al = pd.concat(frames, ignore_index=True)
    al["sev_rank"] = al["Severity"].map({s: i for i, s in enumerate(SEVERITY_ORDER)}).fillna(9)

    k = st.columns(4)
    k[0].metric("Total alerts", f"{len(al):,}")
    for col, sev in zip(k[1:], SEVERITY_ORDER):
        col.metric(f"{sev}", f"{int((al['Severity'] == sev).sum()):,}")

    c1, c2, c3 = st.columns(3)
    sev_f = c1.multiselect("Severity", SEVERITY_ORDER, default=SEVERITY_ORDER)
    cat_f = c2.multiselect("Category", sorted(al["Category"].unique()), default=sorted(al["Category"].unique()))
    min_p = c3.slider("Min. attack probability", 0.0, 1.0, 0.5, 0.05)
    flt = al[al["Severity"].isin(sev_f) & al["Category"].isin(cat_f) & (al["Probability"] >= min_p)] \
        .sort_values(["sev_rank", "Probability"], ascending=[True, False])

    g1, g2 = st.columns(2)
    with g1:
        vc = flt["Category"].value_counts()
        st.plotly_chart(px.pie(names=vc.index, values=vc.values, hole=0.45, color=vc.index,
                               color_discrete_map=CATEGORY_COLORS, title="Alerts by category"), width="stretch")
    with g2:
        vs = flt["Severity"].value_counts().reindex(SEVERITY_ORDER).fillna(0)
        st.plotly_chart(px.bar(x=vs.index, y=vs.values, color=vs.index, color_discrete_map=SEVERITY_COLORS,
                               labels={"x": "Severity", "y": "Alerts"}, title="Alerts by severity"), width="stretch")

    st.subheader("Top alerts")
    for _, row in flt.head(8).iterrows():
        st.markdown(
            f"<div class='alert-box' style='background:{SEVERITY_COLORS.get(row['Severity'], '#334155')}'>"
            f"⚠️ <b>{row['Severity']}</b> · <b>{row['Category']}</b> detected · probability {row['Probability']:.1%} · "
            f"flow rate {row.get('Flow Pkts/s', 0)} pkt/s · {row['Source']} @ {row['Time']}<br><small>{C.ATTACK_DESCRIPTIONS.get(row['Category'], '')}</small></div>",
            unsafe_allow_html=True)
    st.subheader("All alerts")
    st.dataframe(flt.drop(columns="sev_rank"), width="stretch", height=360)
    st.download_button("⬇ Export alerts (CSV)", flt.drop(columns="sev_rank").to_csv(index=False),
                       "nids_alerts.csv", "text/csv")
    if st.button("🗑 Clear live-monitor alerts"):
        st.session_state["live_alerts"] = []
        st.rerun()


def page_about():
    st.title("ℹ️ About the project")
    st.markdown(f"""
### AI-Based Network Intrusion Detection and Cyberattack Classification System

**Goal.** Analyse network-traffic flows and decide whether each one is *normal* or a *cyberattack*, identify the
attack category, compare four ML algorithms scientifically and integrate the best model into a working
dashboard that raises security alerts.

| Item | Details |
|---|---|
| Dataset | {meta['dataset']} — {meta['clean_stats']['rows_raw']:,} raw flows, {meta['feature_info']['n_original_features']} flow features |
| Cleaning | removed {meta['clean_stats']['rows_with_inf_or_nan']:,} rows with inf/NaN and {meta['clean_stats']['duplicate_rows']:,} duplicates |
| Features | {meta['feature_info']['n_selected_features']} selected (dropped {len(meta['feature_info']['constant_features'])} constant + {len(meta['feature_info']['correlated_features'])} highly-correlated) |
| Split | stratified 80 / 20 → {meta['train_rows']:,} train / {meta['test_rows']:,} test flows |
| Algorithms | Decision Tree · Random Forest · SVM (RBF) · XGBoost |
| Tasks | Binary (Normal vs Attack) + Multiclass ({', '.join(meta['class_names'])}) |
| Metrics | Accuracy, Precision, Recall, F1-score, Confusion matrix, ROC-AUC |
| Stack | Python, Pandas, NumPy, Matplotlib/Seaborn, Scikit-learn, XGBoost, Streamlit, Plotly, Joblib |

**Workflow:** Dataset collection → Preprocessing → EDA → Model training → Evaluation → Best model selection → Web dashboard.

**Limitations.** Performance on a different real-world network may be lower than on CIC-DDoS2019; brand-new
(zero-day) attacks are hard to detect; similar reflection/amplification floods can overlap in flow statistics;
false alarms are possible; models need periodic re-training. The live monitor replays recorded flows — real-time
capture would need a flow extractor (e.g. CICFlowMeter) in front of the model.
""")
    cats = pd.DataFrame({"Category": list(C.ATTACK_DESCRIPTIONS), "Severity": [C.SEVERITY[k] for k in C.ATTACK_DESCRIPTIONS],
                         "Description": list(C.ATTACK_DESCRIPTIONS.values())})
    st.dataframe(cats, hide_index=True, width="stretch")
    figs = sorted(C.FIGURES_DIR.glob("eda_*.png"))
    if figs:
        st.subheader("Exploratory data analysis")
        cols = st.columns(2)
        for i, f in enumerate(figs):
            cols[i % 2].image(str(f), caption=f.stem.replace("eda_", "").replace("_", " ").title())


{
    PAGES[0]: page_home, PAGES[1]: page_upload, PAGES[2]: page_traffic, PAGES[3]: page_single,
    PAGES[4]: page_live, PAGES[5]: page_compare, PAGES[6]: page_cm, PAGES[7]: page_alerts, PAGES[8]: page_about,
}[page]()
