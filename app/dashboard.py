"""AegisFlow — AI-Based Network Intrusion & Cyberattack Detection Console.

Run with:   streamlit run app/dashboard.py
"""
from __future__ import annotations

import io
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Clicking "Run" on dashboard.py launches the primary AegisFlow web application
# (http://127.0.0.1:8000). To explicitly run the legacy Streamlit view instead,
# use: `streamlit run app/dashboard.py`.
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
            subprocess.run([py, str(ROOT / "web" / "server.py")], cwd=str(ROOT))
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

st.set_page_config(
    page_title="AegisFlow · Network Intrusion Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# NetShield Palette (Soft Mint-White Canvas + Deep Forest Emerald #0E7A5F)
# ----------------------------------------------------------------------------
CATEGORY_COLORS = {
    "Normal": "#0E7A5F", "DrDoS_DNS": "#DC2626", "DrDoS_LDAP": "#EA580C",
    "DrDoS_MSSQL": "#D97706", "DrDoS_NetBIOS": "#7C3AED", "DrDoS_NTP": "#DB2777",
    "DrDoS_SNMP": "#0891B2", "DrDoS_SSDP": "#0D9488", "DrDoS_UDP": "#2563EB",
    "Syn": "#B91C1C", "TFTP": "#4F46E5", "UDP-lag": "#CA8A04", "Attack": "#DC2626",
}
SEVERITY_COLORS = {"Critical": "#DC2626", "High": "#EA580C", "Medium": "#D97706", "None": "#0E7A5F"}
SEVERITY_ORDER = ["Critical", "High", "Medium"]

STEPS = [
    {"id": 1, "short": "Overview", "title": "System Overview"},
    {"id": 2, "short": "Ingest", "title": "Traffic Ingestion"},
    {"id": 3, "short": "Analyze", "title": "Threat Detection"},
    {"id": 4, "short": "Alerts", "title": "Incident Triage"},
    {"id": 5, "short": "Benchmarks", "title": "Model Evaluation"},
    {"id": 6, "short": "Live Lab", "title": "Simulation & Lab"},
]


def shield_svg(size: int = 30, radius: int = 8) -> str:
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg">'
        f'<rect width="40" height="40" rx="{radius}" fill="#0E7A5F"/>'
        f'<path d="M20 8.5L29.5 12.6V19.6C29.5 25.8 25.4 30.8 20 32.5C14.6 30.8 10.5 25.8 10.5 19.6V12.6L20 8.5Z" '
        f'stroke="#FFFFFF" stroke-width="2.2" stroke-linejoin="round"/>'
        f'<path d="M16.2 20.2L18.8 22.8L24.2 17.2" stroke="#FFFFFF" stroke-width="2.2" '
        f'stroke-linecap="round" stroke-linejoin="round"/>'
        f'</svg>'
    )


st.html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

html, body, [class*="css"] {
  font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}
code, .mono { font-family: 'JetBrains Mono', monospace; }

/* Subtle mint-white SaaS background */
.stApp {
  background: linear-gradient(180deg, #F6FBF9 0%, #EBF6F2 100%);
}

/* Hide Streamlit default toolbar / deploy button / footer */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
[data-testid="stToolbar"] { display: none !important; }
header[data-testid="stHeader"] { background: transparent; height: 0.5rem; }

.block-container {
  padding-top: 1.2rem;
  padding-bottom: 3rem;
  max-width: 1340px;
}

/* Clean White Sidebar with Emerald Accents */
section[data-testid="stSidebar"] {
  background-color: #FFFFFF !important;
  border-right: 1px solid #DCEBE5;
}
section[data-testid="stSidebar"] .stButton > button {
  background-color: #F6FBF9;
  color: #1F2937;
  border: 1px solid #DCEBE5;
  border-radius: 10px;
  font-weight: 500;
  text-align: left;
}
section[data-testid="stSidebar"] .stButton > button:hover {
  background-color: #E6F4EF;
  border-color: #0E7A5F;
  color: #0E7A5F;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
  background-color: #0E7A5F !important;
  border-color: #0E7A5F !important;
  color: #FFFFFF !important;
  font-weight: 600;
}

/* Landing Navbar */
.landing-nav {
  display: flex; align-items: center; justify-content: space-between;
  padding: 14px 26px; border-radius: 14px; margin-bottom: 24px;
  background: #FFFFFF; border: 1px solid #DCEBE5;
  box-shadow: 0 2px 10px rgba(14, 122, 95, 0.05);
}
.brand-row { display: flex; align-items: center; gap: 10px; }
.brand-name { font-size: 1.15rem; font-weight: 800; color: #111827; letter-spacing: -0.02em; }
.brand-accent { color: #0E7A5F; }
.nav-pill {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 6px 14px; border-radius: 999px; font-size: 0.78rem; font-weight: 600;
  background: #E6F4EF; color: #0E7A5F; border: 1px solid #B7E1D3;
}
.nav-dot { width: 7px; height: 7px; border-radius: 50%; background: #0E7A5F; display: inline-block; }

/* Centered Get Started Hero */
.hero-center {
  text-align: center; padding: 64px 20px 28px 20px; max-width: 760px; margin: 0 auto;
}
.hero-icon-wrap {
  display: inline-flex; align-items: center; justify-content: center;
  margin-bottom: 18px;
  filter: drop-shadow(0 10px 20px rgba(14, 122, 95, 0.22));
}
.hero-wordmark {
  font-size: 3.6rem; font-weight: 800; color: #111827;
  letter-spacing: -0.04em; line-height: 1.08; margin: 0 0 14px 0;
}
.hero-wordmark span { color: #0E7A5F; }
.hero-sub {
  font-size: 1.12rem; color: #4B5563; line-height: 1.6;
  max-width: 540px; margin: 0 auto 28px auto; font-weight: 400;
}
.hero-features {
  display: flex; flex-wrap: wrap; justify-content: center; gap: 28px;
  margin-top: 34px; padding-top: 24px; border-top: 1px solid #D5E8E1;
  color: #4B5563; font-size: 0.88rem; font-weight: 500;
}
.hero-feat-item {
  display: inline-flex; align-items: center; gap: 8px;
}
.hero-feat-dot {
  width: 8px; height: 8px; border-radius: 50%; background: #0E7A5F; opacity: 0.75;
}

/* Top Console Bar */
.topbar {
  display: flex; align-items: center; justify-content: space-between;
  padding: 14px 22px; border-radius: 14px; margin-bottom: 18px;
  background: #FFFFFF; border: 1px solid #DCEBE5;
  box-shadow: 0 2px 8px rgba(14, 122, 95, 0.04);
}
.topbar-title { font-size: 1.05rem; font-weight: 700; color: #111827; letter-spacing: -0.01em; }
.topbar-sub { font-size: 0.78rem; color: #6B7280; }

/* Connected Procedural Stepper */
.stepper-wrap {
  display: grid; grid-template-columns: repeat(6, 1fr); gap: 10px;
  padding: 10px; border-radius: 14px; margin-bottom: 22px;
  background: #FFFFFF; border: 1px solid #DCEBE5;
  box-shadow: 0 1px 4px rgba(14, 122, 95, 0.04);
}
.step-node {
  display: flex; align-items: center; gap: 10px;
  padding: 10px 12px; border-radius: 10px;
  background: #F6FBF9; border: 1px solid #E2EFEA;
}
.step-node.active {
  background: #E6F4EF; border-color: #0E7A5F;
}
.step-node.done {
  background: #ECFDF5; border-color: #10B981;
}
.step-circle {
  width: 26px; height: 26px; border-radius: 50%; flex-shrink: 0;
  display: flex; align-items: center; justify-content: center;
  font-size: 0.78rem; font-weight: 700;
  background: #DCEBE5; color: #374151;
}
.step-node.active .step-circle { background: #0E7A5F; color: #FFFFFF; }
.step-node.done .step-circle { background: #059669; color: #FFFFFF; }
.step-text-top { font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.05em; color: #6B7280; }
.step-node.active .step-text-top { color: #0E7A5F; font-weight: 700; }
.step-node.done .step-text-top { color: #059669; font-weight: 700; }
.step-text-main { font-size: 0.84rem; font-weight: 600; color: #111827; white-space: nowrap; }

/* KPI Grid */
.kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 20px; }
.kpi-card {
  background: #FFFFFF; border: 1px solid #DCEBE5; border-radius: 14px;
  padding: 18px 20px; box-shadow: 0 2px 6px rgba(14, 122, 95, 0.04);
}
.kpi-label { font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.06em; color: #6B7280; font-weight: 600; }
.kpi-value {
  font-size: 1.75rem; font-weight: 800; color: #111827; margin: 6px 0 4px 0;
  font-variant-numeric: tabular-nums; letter-spacing: -0.02em;
}
.kpi-sub { font-size: 0.8rem; color: #6B7280; }
.kpi-sub.good { color: #0E7A5F; font-weight: 600; }
.kpi-sub.bad { color: #DC2626; font-weight: 600; }

/* Page Headers & Verdicts */
.page-header { margin-bottom: 18px; }
.page-kicker { font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.08em; color: #0E7A5F; font-weight: 700; }
.page-title { font-size: 1.68rem; font-weight: 800; color: #111827; margin: 2px 0 6px 0; letter-spacing: -0.025em; }
.page-desc { font-size: 0.94rem; color: #4B5563; margin: 0; max-width: 820px; line-height: 1.55; }

.verdict-danger {
  padding: 16px 20px; border-radius: 12px; margin-bottom: 18px;
  background: #FEF2F2; border: 1px solid #FECACA; border-left: 4px solid #DC2626; color: #7F1D1D;
}
.verdict-safe {
  padding: 16px 20px; border-radius: 12px; margin-bottom: 18px;
  background: #E6F4EF; border: 1px solid #A7F3D0; border-left: 4px solid #0E7A5F; color: #064E3B;
}
.alert-row {
  padding: 13px 16px; border-radius: 12px; margin-bottom: 8px;
  background: #FFFFFF; border: 1px solid #DCEBE5; border-left: 4px solid #DC2626;
  color: #111827; font-size: 0.88rem; box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
}
.pill {
  display: inline-block; padding: 2px 9px; border-radius: 6px;
  font-size: 0.71rem; font-weight: 700; color: #FFFFFF; letter-spacing: 0.03em;
  text-transform: uppercase; margin-right: 8px;
}
.step-footer { margin-top: 24px; padding-top: 16px; border-top: 1px solid #D5E8E1; }

/* Primary Emerald Buttons (matching reference CTA style) */
button[kind="primary"] {
  background-color: #0E7A5F !important;
  border-color: #0E7A5F !important;
  color: #FFFFFF !important;
  border-radius: 10px !important;
  font-weight: 700 !important;
  letter-spacing: 0.01em;
  box-shadow: 0 4px 12px rgba(14, 122, 95, 0.22);
}
button[kind="primary"]:hover {
  background-color: #0B624C !important;
  border-color: #0B624C !important;
}
button[kind="secondary"] {
  border-radius: 10px !important;
  border-color: #CFE3DC !important;
}
</style>
""")


# ----------------------------------------------------------------------------
# Cached loaders & helpers
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Initializing AegisFlow detection engine ...")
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
    if name.endswith(".parquet"):
        return pd.read_parquet(io.BytesIO(data))
    return pd.read_csv(io.BytesIO(data), low_memory=False, encoding="latin-1")


def style_fig(fig: go.Figure, height: int = 370) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FCFA",
        font=dict(family="Plus Jakarta Sans, sans-serif", color="#374151", size=12),
        title_font=dict(size=14, color="#111827"),
        height=height,
        margin=dict(t=44, b=24, l=20, r=20),
    )
    return fig


def sev_pill(sev: str) -> str:
    return f"<span class='pill' style='background:{SEVERITY_COLORS.get(sev, '#6B7280')}'>{sev}</span>"


def render_kpis(items: list[tuple[str, str, str, str]]):
    cards = "".join(
        f"<div class='kpi-card'>"
        f"<div class='kpi-label'>{lbl}</div>"
        f"<div class='kpi-value'>{val}</div>"
        f"<div class='kpi-sub {tone}'>{sub}</div>"
        f"</div>"
        for lbl, val, sub, tone in items
    )
    st.html(f"<div class='kpi-grid'>{cards}</div>")


def render_page_header(kicker: str, title: str, desc: str):
    st.html(
        f"<div class='page-header'>"
        f"<div class='page-kicker'>{kicker}</div>"
        f"<div class='page-title'>{title}</div>"
        f"<p class='page-desc'>{desc}</p>"
        f"</div>"
    )


def go_step(step_id: int):
    st.session_state["step"] = step_id
    st.rerun()


def mark_done(step_id: int):
    st.session_state.setdefault("completed_steps", set()).add(step_id)


def render_stepper(current: int):
    done = st.session_state.get("completed_steps", set())
    nodes = []
    for s in STEPS:
        is_cur = s["id"] == current
        is_done = s["id"] in done and not is_cur
        cls = "active" if is_cur else ("done" if is_done else "")
        circle = "✓" if is_done else str(s["id"])
        status_txt = "Completed" if is_done else ("Active" if is_cur else f"Step {s['id']}")
        nodes.append(
            f"<div class='step-node {cls}'>"
            f"<div class='step-circle'>{circle}</div>"
            f"<div><div class='step-text-top'>{status_txt}</div>"
            f"<div class='step-text-main'>{s['short']}</div></div>"
            f"</div>"
        )
    st.html(f"<div class='stepper-wrap'>{''.join(nodes)}</div>")


def render_nav_footer(prev_step: int | None = None, next_step: int | None = None,
                      next_label: str | None = None, next_disabled: bool = False):
    st.html("<div class='step-footer'></div>")
    c1, _, c3 = st.columns([1.3, 2.4, 1.7])
    if prev_step is not None:
        prev_txt = "Home" if prev_step == 0 else STEPS[prev_step - 1]["short"]
        if c1.button(f"← Back to {prev_txt}", width="stretch", key=f"prev_{prev_step}"):
            go_step(prev_step)
    if next_step is not None:
        label = next_label or f"Continue to {STEPS[next_step - 1]['short']} →"
        if c3.button(label, type="primary", disabled=next_disabled, width="stretch", key=f"next_{next_step}"):
            if st.session_state["step"] >= 1:
                mark_done(st.session_state["step"])
            go_step(next_step)


def execute_detection(df: pd.DataFrame, source: str, binary_model: str, multi_model: str):
    pred = load_predictor()
    bar = st.progress(15, text="Validating flow schema & scaling features ...")
    t0 = time.perf_counter()
    bar.progress(55, text=f"Scoring {len(df):,} flows with {binary_model} & {multi_model} ...")
    res = pred.predict(df, binary_model, multi_model)
    elapsed = time.perf_counter() - t0
    truth = pred.true_labels(df)
    bar.progress(100, text="Analysis complete.")
    time.sleep(0.12)
    bar.empty()
    st.session_state["analysis"] = {
        "raw": df.reset_index(drop=True),
        "results": res,
        "truth": truth,
        "source": source,
        "binary_model": binary_model,
        "multi_model": multi_model,
        "elapsed": elapsed,
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    mark_done(2)
    mark_done(3)


# ----------------------------------------------------------------------------
# Initialize Session & Load Models
# ----------------------------------------------------------------------------
st.session_state.setdefault("step", 0)  # 0 = Get Started Landing Page
st.session_state.setdefault("completed_steps", set())

if not (C.METADATA_FILE.exists() and C.METRICS_FILE.exists()):
    st.error("Trained models not found. Run `python train.py` first, then reload.")
    st.stop()

predictor = load_predictor()
meta = predictor.meta
metrics = load_metrics()
results = metrics["results"]
best = metrics["best_models"]


# ----------------------------------------------------------------------------
# Step 0: Clean "Get Started" Landing Page (ScamShield-inspired)
# ----------------------------------------------------------------------------
def render_landing_page():
    st.html("<style>section[data-testid='stSidebar']{display:none;}</style>")

    st.html(
        f"<div class='landing-nav'>"
        f"<div class='brand-row'>{shield_svg(30, 8)}"
        f"<div class='brand-name'>Aegis<span class='brand-accent'>Flow</span></div></div>"
        f"<div class='nav-pill'><span class='nav-dot'></span> CIC-DDoS2019 · {best['binary']} Engine Ready</div>"
        f"</div>"
    )

    st.html(
        f"<div class='hero-center'>"
        f"<div class='hero-icon-wrap'>{shield_svg(60, 16)}</div>"
        f"<h1 class='hero-wordmark'>Aegis<span>Flow</span></h1>"
        f"<p class='hero-sub'>Detect network intrusions, DDoS reflection floods, and suspicious "
        f"traffic flows in seconds using benchmarked machine learning.</p>"
        f"</div>"
    )

    _, mid, _ = st.columns([1.45, 1.1, 1.45])
    with mid:
        if st.button("GET STARTED  →", type="primary", width="stretch", key="get_started_btn"):
            go_step(1)

    st.html(
        "<div class='hero-center' style='padding-top:6px;'>"
        "<div class='hero-features'>"
        "<div class='hero-feat-item'><span class='hero-feat-dot'></span>CSV Flow Upload</div>"
        "<div class='hero-feat-item'><span class='hero-feat-dot'></span>12-Class DDoS Detection</div>"
        "<div class='hero-feat-item'><span class='hero-feat-dot'></span>4 Benchmarked ML Models</div>"
        "<div class='hero-feat-item'><span class='hero-feat-dot'></span>Live SOC Stream Replay</div>"
        "</div></div>"
    )


if st.session_state["step"] == 0:
    render_landing_page()
    st.stop()


# ----------------------------------------------------------------------------
# Sidebar Navigation (Stages 1-6)
# ----------------------------------------------------------------------------
with st.sidebar:
    st.html(
        f"<div class='brand-row' style='margin-bottom:14px;'>"
        f"{shield_svg(32, 9)}"
        f"<div>"
        f"<div class='brand-name'>Aegis<span class='brand-accent'>Flow</span></div>"
        f"<div style='font-size:0.7rem;color:#6B7280;letter-spacing:0.05em;'>THREAT CONSOLE</div>"
        f"</div></div>"
    )

    done_count = len(st.session_state["completed_steps"])
    st.progress(done_count / len(STEPS), text=f"Progress: {done_count} / {len(STEPS)} stages")
    st.divider()

    st.caption("WORKFLOW STAGES")
    for s in STEPS:
        is_cur = st.session_state["step"] == s["id"]
        is_done = s["id"] in st.session_state["completed_steps"]
        prefix = "● " if is_cur else ("✓ " if is_done else f"{s['id']}. ")
        if st.button(
            f"{prefix}{s['title']}",
            width="stretch",
            type="primary" if is_cur else "secondary",
            key=f"side_{s['id']}",
        ):
            go_step(s["id"])

    st.divider()
    st.caption("ENGINE TELEMETRY")
    st.html(
        f"<div style='font-size:0.8rem;color:#4B5563;line-height:1.8;'>"
        f"Dataset: <b style='color:#111827;'>CIC-DDoS2019</b><br>"
        f"Binary: <code style='color:#0E7A5F;'>{best['binary']}</code><br>"
        f"Multiclass: <code style='color:#0E7A5F;'>{best['multiclass']}</code>"
        f"</div>"
    )

    if "analysis" in st.session_state:
        a = st.session_state["analysis"]
        n_att = int((a["results"]["Prediction"] == "Attack").sum())
        st.divider()
        st.caption("ACTIVE SCAN")
        st.html(
            f"<div style='font-size:0.8rem;color:#4B5563;line-height:1.65;'>"
            f"Source: <code style='color:#111827;'>{a['source']}</code><br>"
            f"Flows: <b style='color:#111827;'>{len(a['results']):,}</b> · "
            f"Threats: <b style='color:#DC2626;'>{n_att:,}</b>"
            f"</div>"
        )

    st.write("")
    if st.button("← Welcome Page", width="stretch", key="home_btn"):
        go_step(0)


# ----------------------------------------------------------------------------
# Top Console Bar + Procedural Stepper
# ----------------------------------------------------------------------------
st.html(
    f"<div class='topbar'>"
    f"<div class='brand-row'>{shield_svg(32, 9)}"
    f"<div><div class='topbar-title'>Aegis<span class='brand-accent'>Flow</span> Intrusion Detection Console</div>"
    f"<div class='topbar-sub'>CIC-DDoS2019 · Binary &amp; 12-Class Threat Classification Engine</div></div></div>"
    f"<div class='nav-pill'><span class='nav-dot'></span> ENGINE READY · {best['binary'].upper()}</div>"
    f"</div>"
)
render_stepper(st.session_state["step"])


# ----------------------------------------------------------------------------
# Step 1: System Overview
# ----------------------------------------------------------------------------
def step_1_overview():
    render_page_header(
        "Stage 01 · Security Posture",
        "System Overview",
        "Review active detection models, dataset coverage, and guided workflow stages before ingesting network flow telemetry.",
    )
    bb, bm = results["binary"][best["binary"]], results["multiclass"][best["multiclass"]]
    render_kpis([
        ("Training Corpus", f"{meta['clean_stats']['rows_clean']:,}", "Unique deduplicated flows", ""),
        ("Threat Taxonomy", f"{len(meta['class_names']) - 1} Vectors", "11 DDoS classes + Benign", ""),
        ("Detection Recall", f"{bb['recall']:.2%}", f"Binary {best['binary']} · AUC {bb['roc_auc']:.5f}", "good"),
        ("False Alarm Rate", f"{bb['false_positive_rate']:.3%}", f"12-class macro-F1 {bm['f1']:.2%}", "good"),
    ])

    left, right = st.columns([3, 2], gap="large")
    with left:
        with st.container(border=True):
            st.subheader("Training Corpus Distribution")
            counts = pd.Series(meta["full_category_counts"]).sort_values(ascending=False)
            fig = px.bar(
                x=counts.index, y=counts.values, color=counts.index,
                color_discrete_map=CATEGORY_COLORS, text=[f"{v:,}" for v in counts.values],
                labels={"x": "", "y": "Unique Flows"},
            )
            fig.update_layout(showlegend=False)
            fig.update_traces(textposition="outside")
            st.plotly_chart(style_fig(fig, 370), width="stretch")

    with right:
        with st.container(border=True):
            st.subheader("Operational Workflow")
            st.html(
                "<div style='font-size:0.88rem;line-height:1.95;color:#374151;'>"
                "<b>01 · Overview</b> — Verify active engine &amp; corpus coverage.<br>"
                "<b>02 · Traffic Ingestion</b> — Upload flow telemetry or select a test batch.<br>"
                "<b>03 · Threat Detection</b> — Score flows &amp; inspect feature distributions.<br>"
                "<b>04 · Incident Triage</b> — Filter Critical/High/Medium alerts &amp; export.<br>"
                "<b>05 · Model Evaluation</b> — Audit Decision Tree, RF, SVM &amp; XGBoost.<br>"
                "<b>06 · Simulation &amp; Lab</b> — Probe single flows &amp; replay live streams."
                "</div>"
            )
        with st.expander("View Detectable Threat Vectors (11 DDoS Classes)"):
            for cat in meta["class_names"]:
                if cat != C.NORMAL_LABEL:
                    st.html(
                        f"<div style='margin-bottom:6px;font-size:0.85rem;'>"
                        f"{sev_pill(C.SEVERITY[cat])}<b>{cat}</b> — "
                        f"<span style='color:#4B5563'>{C.ATTACK_DESCRIPTIONS[cat]}</span></div>"
                    )

    render_nav_footer(prev_step=0, next_step=2, next_label="Begin Workflow · Ingest Traffic →")


# ----------------------------------------------------------------------------
# Step 2: Traffic Ingestion
# ----------------------------------------------------------------------------
def step_2_load():
    render_page_header(
        "Stage 02 · Data Ingestion",
        "Load Network Flow Telemetry",
        "Upload a CIC-DDoS2019 / CICFlowMeter CSV or Parquet export, or select a curated held-out test batch to run threat classification.",
    )

    col_up, col_demo = st.columns([1.25, 1], gap="large")
    with col_up:
        with st.container(border=True):
            st.subheader("Upload Telemetry File")
            up = st.file_uploader(
                "Select .csv or .parquet file",
                type=["csv", "parquet"],
                help="If a `Label` column is present, ground-truth verification metrics will be computed automatically.",
            )
            if up is not None:
                st.session_state["loaded_df"] = read_upload(up.getvalue(), up.name)
                st.session_state["loaded_source"] = up.name

    with col_demo:
        with st.container(border=True):
            st.subheader("Curated Held-Out Test Batches")
            st.caption("Unseen network flows reserved from the test split for validation:")
            if st.button("Balanced 12-Class Batch (1,200 flows · Labeled)", width="stretch"):
                p = ROOT / "test_network_flows_cicddos2019.csv"
                src_path = p if p.exists() else (C.SAMPLE_DIR / "sample_traffic_labeled.csv")
                st.session_state["loaded_df"] = pd.read_csv(src_path)
                st.session_state["loaded_source"] = src_path.name
            if st.button("Full Validation Batch (4,238 flows · Labeled)", width="stretch"):
                st.session_state["loaded_df"] = pd.read_csv(C.SAMPLE_DIR / "sample_traffic_labeled.csv")
                st.session_state["loaded_source"] = "sample_traffic_labeled.csv"
            if st.button("Production Simulation Batch (4,238 flows · Unlabeled)", width="stretch"):
                st.session_state["loaded_df"] = pd.read_csv(C.SAMPLE_DIR / "sample_traffic_unlabeled.csv")
                st.session_state["loaded_source"] = "sample_traffic_unlabeled.csv"

    with st.expander("Engine Configuration (Optional — defaults to best XGBoost models)", expanded=False):
        names = meta["models_trained"]
        m1, m2 = st.columns(2)
        st.session_state["sel_bmodel"] = m1.selectbox(
            "Binary Classifier (Normal vs Attack)", names, index=names.index(best["binary"])
        )
        st.session_state["sel_mmodel"] = m2.selectbox(
            "Multiclass Classifier (12 Categories)", names, index=names.index(best["multiclass"])
        )

    bmodel = st.session_state.get("sel_bmodel", best["binary"])
    mmodel = st.session_state.get("sel_mmodel", best["multiclass"])
    df = st.session_state.get("loaded_df")
    source = st.session_state.get("loaded_source")

    ready = False
    if df is not None:
        st.divider()
        missing = predictor.missing_features(df)
        if missing:
            st.error(f"Schema mismatch: missing {len(missing)} required feature(s): {', '.join(missing[:12])}")
        else:
            ready = True
            has_label = predictor.true_labels(df) is not None
            st.success(
                f"Schema verified — {len(df):,} flows loaded from `{source}` · "
                f"{len(predictor.features)} features matched · "
                f"{'Ground-truth labels detected' if has_label else 'Unlabeled telemetry mode'}"
            )
            st.dataframe(df.head(8), width="stretch", height=230)
            st.write("")
            _, mid, _ = st.columns([1, 1.8, 1])
            if mid.button("Run Threat Detection & Proceed to Analysis →", type="primary", width="stretch"):
                execute_detection(df, source, bmodel, mmodel)
                go_step(3)
    else:
        st.info("Upload a telemetry CSV or select one of the held-out test batches above to unlock Stage 03.")

    render_nav_footer(
        prev_step=1, next_step=3, next_label="Proceed to Threat Analysis →",
        next_disabled=("analysis" not in st.session_state and not ready),
    )


# ----------------------------------------------------------------------------
# Step 3: Threat Detection & Feature Analysis
# ----------------------------------------------------------------------------
def step_3_detect():
    a = st.session_state.get("analysis")
    if a is None:
        if "loaded_df" in st.session_state:
            execute_detection(
                st.session_state["loaded_df"],
                st.session_state["loaded_source"],
                st.session_state.get("sel_bmodel", best["binary"]),
                st.session_state.get("sel_mmodel", best["multiclass"]),
            )
            a = st.session_state["analysis"]
        else:
            render_page_header("Stage 03 · Threat Detection", "No Active Scan", "Ingest a traffic file in Stage 02 first.")
            c1, c2 = st.columns(2)
            if c1.button("← Return to Stage 02: Ingest Traffic", type="primary"):
                go_step(2)
            if c2.button("Run Quick Scan on Balanced Test Batch"):
                p = ROOT / "test_network_flows_cicddos2019.csv"
                src_path = p if p.exists() else (C.SAMPLE_DIR / "sample_traffic_labeled.csv")
                execute_detection(pd.read_csv(src_path), src_path.name, best["binary"], best["multiclass"])
                st.rerun()
            return

    r, truth = a["results"], a["truth"]
    n, n_att = len(r), int((r["Prediction"] == "Attack").sum())
    top_counts = r.loc[r["Prediction"] == "Attack", "Attack Category"].value_counts()
    top_attack = top_counts.index[0] if len(top_counts) else "None"

    if n_att > 0:
        st.html(
            f"<div class='verdict-danger'>"
            f"<div style='font-size:1.1rem;font-weight:700;margin-bottom:4px;'>"
            f"THREAT ACTIVITY DETECTED — {n_att:,} Malicious Flows ({n_att / max(n,1):.1%})</div>"
            f"<div style='font-size:0.86rem;'>Source: <b>{a['source']}</b> · Processed {n:,} flows in {a['elapsed']:.2f}s · "
            f"Models: <b>{a['binary_model']}</b> / <b>{a['multi_model']}</b> · Dominant vector: <b>{top_attack}</b></div>"
            f"</div>"
        )
    else:
        st.html(
            f"<div class='verdict-safe'>"
            f"<div style='font-size:1.1rem;font-weight:700;margin-bottom:4px;'>"
            f"TRAFFIC CLEAN — All {n:,} Flows Classified as Benign</div>"
            f"<div style='font-size:0.86rem;'>Source: <b>{a['source']}</b> · Processed in {a['elapsed']:.2f}s.</div>"
            f"</div>"
        )

    render_kpis([
        ("Total Flows", f"{n:,}", f"Scanned in {a['elapsed']:.2f}s", ""),
        ("Benign Traffic", f"{n - n_att:,}", f"{(n - n_att)/max(n,1):.1%} of total", "good"),
        ("Malicious Flows", f"{n_att:,}", f"{n_att/max(n,1):.1%} flagged", "bad" if n_att else "good"),
        ("Dominant Threat", top_attack, "Highest frequency attack", "bad" if n_att else ""),
    ])

    tab1, tab2, tab3 = st.tabs(["Detection Overview", "Feature Telemetry Explorer", "Flow Records & Export"])

    with tab1:
        g1, g2 = st.columns([1, 1.5])
        with g1:
            with st.container(border=True):
                fig = px.pie(r, names="Prediction", hole=0.58, color="Prediction",
                             color_discrete_map={"Normal": "#0E7A5F", "Attack": "#DC2626"},
                             title="Benign vs Malicious Split")
                st.plotly_chart(style_fig(fig, 350), width="stretch")
        with g2:
            with st.container(border=True):
                cats = r["Attack Category"].value_counts()
                fig = px.bar(x=cats.index, y=cats.values, color=cats.index,
                             color_discrete_map=CATEGORY_COLORS, text=cats.values,
                             title="Predicted Category Distribution", labels={"x": "", "y": "Flows"})
                fig.update_layout(showlegend=False)
                st.plotly_chart(style_fig(fig, 350), width="stretch")

        if truth is not None:
            from sklearn.metrics import accuracy_score, f1_score, recall_score
            st.subheader("Ground-Truth Verification")
            y_bin = (truth != C.NORMAL_LABEL).astype(int)
            p_bin = (r["Prediction"] == "Attack").astype(int)
            render_kpis([
                ("Binary Accuracy", f"{accuracy_score(y_bin, p_bin):.2%}", "Normal vs Attack", "good"),
                ("Attack Recall", f"{recall_score(y_bin, p_bin, zero_division=0):.2%}", "True positive rate", "good"),
                ("12-Class Accuracy", f"{accuracy_score(truth, r['Attack Category']):.2%}", "Exact vector match", ""),
                ("12-Class Macro-F1", f"{f1_score(truth, r['Attack Category'], average='macro', zero_division=0):.2%}", "Balanced across classes", ""),
            ])
            with st.container(border=True):
                ct = pd.crosstab(truth.rename("Actual"), r["Attack Category"].rename("Predicted"))
                fig = px.imshow(ct, text_auto=True, color_continuous_scale="Teal", aspect="auto",
                                title="Actual vs Predicted Category Matrix")
                st.plotly_chart(style_fig(fig, 440), width="stretch")

    with tab2:
        df_full = pd.concat([a["raw"].reset_index(drop=True), r], axis=1)
        df_full.columns = [str(c).strip() for c in df_full.columns]
        num_cols = [c for c in predictor.features if c in df_full.columns]
        c1, c2 = st.columns([2, 1])
        feat = c1.selectbox("Select Flow Feature", num_cols,
                            index=num_cols.index("Flow Duration") if "Flow Duration" in num_cols else 0)
        log = c2.checkbox("Apply log(1 + x) scaling", value=True)
        plot_df = df_full[[feat, "Attack Category"]].copy()
        if log:
            plot_df[feat] = np.log1p(plot_df[feat].clip(lower=0))
        with st.container(border=True):
            fig = px.box(plot_df, x="Attack Category", y=feat, color="Attack Category",
                         color_discrete_map=CATEGORY_COLORS, points=False,
                         title=f"{'log(1 + ' + feat + ')' if log else feat} by Predicted Category")
            st.plotly_chart(style_fig(fig, 380), width="stretch")

        s1, s2 = st.columns(2)
        x_f = s1.selectbox("X-Axis Feature", num_cols, index=0)
        y_f = s2.selectbox("Y-Axis Feature", num_cols, index=min(2, len(num_cols) - 1))
        sc = df_full.sample(min(len(df_full), 3000), random_state=0)
        with st.container(border=True):
            fig = px.scatter(sc, x=x_f, y=y_f, color="Attack Category", color_discrete_map=CATEGORY_COLORS,
                             opacity=0.65, title=f"Feature Correlation Space: {x_f} vs {y_f}")
            st.plotly_chart(style_fig(fig, 380), width="stretch")

    with tab3:
        show = pd.concat([r, a["raw"][[c for c in ["Flow Duration", "Flow Packets/s", "Packet Length Mean",
                                                    "Subflow Fwd Bytes"] if c in a["raw"].columns]]], axis=1)
        if truth is not None:
            show.insert(0, "True Category", truth.values)
        only_att = st.checkbox("Filter to malicious flows only", value=False)
        if only_att:
            show = show[show["Prediction"] == "Attack"]
        st.dataframe(show.head(5000), width="stretch", height=380)
        st.download_button(
            "Export Annotated Predictions (CSV)",
            pd.concat([a["raw"], r], axis=1).to_csv(index=False),
            file_name="aegisflow_predictions.csv",
            mime="text/csv",
        )

    render_nav_footer(prev_step=2, next_step=4, next_label="Proceed to Incident Triage →")


# ----------------------------------------------------------------------------
# Step 4: Incident Triage & Security Alerts
# ----------------------------------------------------------------------------
def step_4_alerts():
    render_page_header(
        "Stage 04 · Incident Triage",
        "Prioritized Security Alerts",
        "Filter and investigate detected threats ranked by severity level and model confidence.",
    )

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
        live["Source"], live["Flow #"] = "live-stream", np.nan
        frames.append(live)

    if not frames or sum(len(f) for f in frames) == 0:
        st.success("No active security alerts. Ingest traffic in Stage 02 or run the Live Stream in Stage 06.")
        render_nav_footer(prev_step=3, next_step=5, next_label="Proceed to Model Benchmarks →")
        return

    al = pd.concat(frames, ignore_index=True)
    al["sev_rank"] = al["Severity"].map({s: i for i, s in enumerate(SEVERITY_ORDER)}).fillna(9)

    render_kpis([
        ("Total Incidents", f"{len(al):,}", "All flagged flows", ""),
        ("Critical Severity", f"{int((al['Severity'] == 'Critical').sum()):,}", "Immediate mitigation", "bad"),
        ("High Severity", f"{int((al['Severity'] == 'High').sum()):,}", "Priority investigation", "bad"),
        ("Medium Severity", f"{int((al['Severity'] == 'Medium').sum()):,}", "Monitor & rate-limit", ""),
    ])

    c1, c2, c3 = st.columns(3)
    sev_f = c1.multiselect("Severity Level", SEVERITY_ORDER, default=SEVERITY_ORDER)
    cat_f = c2.multiselect("Attack Vector", sorted(al["Category"].unique()), default=sorted(al["Category"].unique()))
    min_p = c3.slider("Minimum Confidence Threshold", 0.0, 1.0, 0.5, 0.05)

    flt = al[al["Severity"].isin(sev_f) & al["Category"].isin(cat_f) & (al["Probability"] >= min_p)] \
        .sort_values(["sev_rank", "Probability"], ascending=[True, False])

    g1, g2 = st.columns(2)
    with g1:
        with st.container(border=True):
            vc = flt["Category"].value_counts()
            fig = px.pie(names=vc.index, values=vc.values, hole=0.54, color=vc.index,
                         color_discrete_map=CATEGORY_COLORS, title="Incidents by Attack Vector")
            st.plotly_chart(style_fig(fig, 340), width="stretch")
    with g2:
        with st.container(border=True):
            vs = flt["Severity"].value_counts().reindex(SEVERITY_ORDER).fillna(0)
            fig = px.bar(x=vs.index, y=vs.values, color=vs.index, color_discrete_map=SEVERITY_COLORS,
                         labels={"x": "", "y": "Incidents"}, title="Incidents by Severity", text=vs.values.astype(int))
            fig.update_layout(showlegend=False)
            st.plotly_chart(style_fig(fig, 340), width="stretch")

    st.subheader("Priority Incident Queue")
    for _, row in flt.head(6).iterrows():
        border = SEVERITY_COLORS.get(row["Severity"], "#DC2626")
        st.html(
            f"<div class='alert-row' style='border-left-color:{border}'>"
            f"{sev_pill(row['Severity'])}<b>{row['Category']}</b> &nbsp;·&nbsp; "
            f"Confidence <b>{row['Probability']:.1%}</b> &nbsp;·&nbsp; "
            f"Flow Rate <code>{row.get('Flow Pkts/s', 0)} pkt/s</code> &nbsp;·&nbsp; "
            f"<span style='color:#6B7280'>{row['Source']} @ {row['Time']}</span><br>"
            f"<span style='color:#4B5563;font-size:0.83rem'>{C.ATTACK_DESCRIPTIONS.get(row['Category'], '')}</span></div>"
        )

    with st.expander(f"Full Incident Log ({len(flt):,} records)"):
        st.dataframe(flt.drop(columns="sev_rank"), width="stretch", height=320)
        st.download_button("Export Incident Log (CSV)", flt.drop(columns="sev_rank").to_csv(index=False),
                           "aegisflow_incidents.csv", "text/csv")

    render_nav_footer(prev_step=3, next_step=5, next_label="Proceed to Model Benchmarks →")


# ----------------------------------------------------------------------------
# Step 5: Model Evaluation & Diagnostics
# ----------------------------------------------------------------------------
def step_5_evaluation():
    render_page_header(
        "Stage 05 · Model Governance",
        "Algorithm Benchmarks & Diagnostics",
        "Scientific comparison of Decision Tree, Random Forest, SVM (RBF), and XGBoost on identical CIC-DDoS2019 splits (167,468 train / 41,867 test).",
    )

    tab_cmp, tab_cm, tab_imp = st.tabs(["Benchmark Comparison", "Confusion Matrices", "Feature Importance & ROC"])

    with tab_cmp:
        task = st.radio(
            "Evaluation Task", ["binary", "multiclass"], horizontal=True,
            format_func=lambda t: "Binary Classification (Normal vs Attack)" if t == "binary" else "Multiclass Classification (12 Categories)",
        )
        res = results[task]
        rows = [{
            "Algorithm": name, "Accuracy": m["accuracy"], "Precision": m["precision"],
            "Recall": m["recall"], "F1-Score": m["f1"],
            "Train Time (s)": m["train_time_sec"], "Inference (s)": m["predict_time_sec"],
            "Status": "Active Best" if name == best[task] else "Benchmarked",
        } for name, m in res.items()]
        tdf = pd.DataFrame(rows)
        st.dataframe(
            tdf.style.format({c: "{:.4f}" for c in ["Accuracy", "Precision", "Recall", "F1-Score"]})
               .highlight_max(subset=["Accuracy", "Precision", "Recall", "F1-Score"], color="#D1FAE5"),
            hide_index=True, width="stretch",
        )
        melt = tdf.melt(id_vars="Algorithm", value_vars=["Accuracy", "Precision", "Recall", "F1-Score"],
                        var_name="Metric", value_name="Score")
        with st.container(border=True):
            fig = px.bar(melt, x="Metric", y="Score", color="Algorithm", barmode="group", text_auto=".3f",
                         color_discrete_sequence=["#0E7A5F", "#0D9488", "#D97706", "#2563EB"],
                         title="Side-by-Side Metric Comparison")
            fig.update_yaxes(range=[max(0, melt["Score"].min() - 0.06), 1.02])
            st.plotly_chart(style_fig(fig, 390), width="stretch")

        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):
                fig = go.Figure()
                for name, m in res.items():
                    vals = [m["accuracy"], m["precision"], m["recall"], m["f1"], m["accuracy"]]
                    fig.add_trace(go.Scatterpolar(r=vals, theta=["Accuracy", "Precision", "Recall", "F1", "Accuracy"],
                                                  name=name, fill="toself", opacity=0.35))
                fig.update_layout(title="Metric Profile Radar",
                                  polar=dict(radialaxis=dict(range=[max(0, melt["Score"].min() - 0.06), 1])))
                st.plotly_chart(style_fig(fig, 360), width="stretch")
        with c2:
            with st.container(border=True):
                fig = px.bar(tdf, x="Algorithm", y="Train Time (s)", color="Algorithm", log_y=True, text_auto=".1f",
                             title="Training Latency (seconds, log scale)",
                             color_discrete_sequence=["#0E7A5F", "#0D9488", "#D97706", "#2563EB"])
                fig.update_layout(showlegend=False)
                st.plotly_chart(style_fig(fig, 360), width="stretch")

    with tab_cm:
        c1, c2, c3 = st.columns(3)
        cm_task = c1.selectbox("Task", ["binary", "multiclass"], key="cm_task")
        cm_model = c2.selectbox("Algorithm", list(results[cm_task]), index=list(results[cm_task]).index(best[cm_task]))
        norm = c3.checkbox("Normalize by true class (%)", value=True)
        m = results[cm_task][cm_model]
        names = ["Normal", "Attack"] if cm_task == "binary" else meta["class_names"]
        cm = np.array(m["confusion_matrix"], dtype=float)
        z = cm / cm.sum(axis=1, keepdims=True) if norm else cm
        text = [[f"{z[i, j]:.1%}<br>({int(cm[i, j]):,})" if norm else f"{int(cm[i, j]):,}"
                 for j in range(len(names))] for i in range(len(names))]
        with st.container(border=True):
            fig = go.Figure(go.Heatmap(z=z, x=names, y=names, text=text, texttemplate="%{text}", colorscale="Teal"))
            fig.update_layout(xaxis_title="Predicted", yaxis_title="Actual", yaxis_autorange="reversed",
                              title=f"{cm_model} — {cm_task.capitalize()} Confusion Matrix")
            st.plotly_chart(style_fig(fig, 540 if cm_task == "multiclass" else 400), width="stretch")
        with st.expander("Detailed Per-Class Classification Report"):
            rep = pd.DataFrame(m["classification_report"]).T
            st.dataframe(rep.style.format({"precision": "{:.4f}", "recall": "{:.4f}", "f1-score": "{:.4f}",
                                           "support": "{:,.0f}"}), width="stretch")

    with tab_imp:
        imps = metrics["feature_importance"]["multiclass"]
        if imps:
            mname = st.selectbox("Select Model", list(imps),
                                 index=list(imps).index(best["multiclass"]) if best["multiclass"] in imps else 0)
            s = pd.Series(imps[mname]).sort_values()
            with st.container(border=True):
                fig = px.bar(x=s.values, y=s.index, orientation="h", color=s.values,
                             color_continuous_scale="Teal", labels={"x": "Relative Importance", "y": ""},
                             title=f"Top Predictive Flow Features — {mname}")
                st.plotly_chart(style_fig(fig, 440), width="stretch")
        roc = C.FIGURES_DIR / "roc_binary.png"
        if roc.exists():
            st.subheader("Binary Receiver Operating Characteristic (ROC)")
            st.image(str(roc), width=620)

    render_nav_footer(prev_step=4, next_step=6, next_label="Proceed to Simulation & Lab →")


# ----------------------------------------------------------------------------
# Step 6: Simulation & Testing Lab
# ----------------------------------------------------------------------------
def step_6_lab():
    render_page_header(
        "Stage 06 · Interactive Sandbox",
        "Single-Flow Inspector & Live Stream Replay",
        "Probe individual network flows across all four algorithms, simulate a real-time SOC stream, or inspect EDA artifacts.",
    )

    t_single, t_live, t_eda = st.tabs(["Single-Flow Inspector", "Live Stream Simulation", "EDA & Methodology"])

    with t_single:
        hold = load_holdout()
        true_cat = hold[C.LABEL_COL].map(map_label)
        cats = ["Any"] + sorted(true_cat.unique())
        c1, c2 = st.columns([2, 1])
        cat = c1.selectbox("Sample Flow Category", cats)
        pool = hold if cat == "Any" else hold[true_cat == cat]
        if c2.button("Sample Random Flow", width="stretch") or "single_idx" not in st.session_state or st.session_state.get("single_cat") != cat:
            st.session_state["single_idx"] = int(pool.sample(1).index[0])
            st.session_state["single_cat"] = cat
        row = hold.loc[[st.session_state["single_idx"]]].copy()
        st.caption(f"Ground-Truth Label: `{row[C.LABEL_COL].iloc[0]}`")

        imp = metrics["feature_importance"]["multiclass"].get(best["multiclass"]) or \
            next(iter(metrics["feature_importance"]["multiclass"].values()))
        top_feats = [f for f in list(imp)[:8] if f in row.columns]
        cols = st.columns(4)
        for i, f in enumerate(top_feats):
            row[f] = cols[i % 4].number_input(f, value=float(row[f].iloc[0]), format="%.2f",
                                              key=f"lab_{f}_{st.session_state['single_idx']}")

        final = predictor.predict(row).iloc[0]
        cls = "verdict-danger" if final["Prediction"] == "Attack" else "verdict-safe"
        st.html(
            f"<div class='{cls}'><b>Primary Engine Verdict ({best['binary']}):</b> {final['Prediction']} — "
            f"<b>{final['Attack Category']}</b> · Probability <b>{final['Attack Probability']:.2%}</b> · "
            f"Severity <b>{final['Severity']}</b></div>"
        )
        rows = []
        for name in meta["models_trained"]:
            out = predictor.predict(row, name, name).iloc[0]
            rows.append({"Algorithm": name, "Verdict": out["Prediction"],
                         "Attack Probability": out["Attack Probability"],
                         "Predicted Vector": out["Attack Category"],
                         "Vector Confidence": out["Category Confidence"]})
        st.dataframe(pd.DataFrame(rows).style.format({"Attack Probability": "{:.2%}", "Vector Confidence": "{:.2%}"}),
                     hide_index=True, width="stretch")

    with t_live:
        st.info("Replays held-out CIC-DDoS2019 telemetry batches through the active XGBoost models to simulate live SOC ingestion.")
        hold = load_holdout()
        c1, c2, c3 = st.columns(3)
        n_batches = c1.slider("Stream Batches", 5, 40, 15)
        batch = c2.slider("Flows per Batch", 20, 300, 100, step=20)
        delay = c3.slider("Batch Interval (s)", 0.0, 1.5, 0.3, step=0.1)
        if st.button("Start Stream Simulation", type="primary"):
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
                history.append({"batch": i + 1, **res["Attack Category"].value_counts().to_dict()})
                now = datetime.now().strftime("%H:%M:%S")
                for (_, rr), (_, raw) in zip(att.iterrows(), chunk.iloc[att.index.to_numpy()].iterrows()):
                    alerts.insert(0, {"Time": now, "Category": rr["Attack Category"], "Severity": rr["Severity"],
                                      "Probability": rr["Attack Probability"],
                                      "Flow Pkts/s": round(float(raw.get("Flow Packets/s", 0)), 1)})
                ph_total.metric("Flows Inspected", f"{total:,}")
                ph_norm.metric("Benign", f"{total - attacks:,}")
                ph_att.metric("Threats", f"{attacks:,}")
                ph_rate.metric("Threat Ratio", f"{attacks / total:.1%}")
                hdf = pd.DataFrame(history).fillna(0).melt(id_vars="batch", var_name="Category", value_name="Flows")
                fig = px.area(hdf, x="batch", y="Flows", color="Category", color_discrete_map=CATEGORY_COLORS,
                              title="Real-Time Flow Stream by Threat Category")
                ph_chart.plotly_chart(style_fig(fig, 320), width="stretch", key=f"live_{i}")
                ph_alerts.dataframe(pd.DataFrame(alerts[:150]), width="stretch", height=240)
                time.sleep(delay)
            st.session_state.setdefault("live_alerts", [])
            st.session_state["live_alerts"] = alerts[:1000] + st.session_state["live_alerts"]
            mark_done(6)
            st.success(f"Stream complete — {attacks:,} threats out of {total:,} flows appended to Stage 04 Incident Triage.")

    with t_eda:
        st.markdown(f"""
        - **Corpus**: {meta['dataset']} ({meta['clean_stats']['rows_raw']:,} raw → {meta['clean_stats']['rows_clean']:,} unique flows)
        - **Validation Split**: Stratified 80/20 ({meta['train_rows']:,} train / {meta['test_rows']:,} test) · {meta['feature_info']['n_selected_features']} features
        - **Benchmarked Models**: Decision Tree · Random Forest · SVM (RBF) · XGBoost
        """)
        figs = sorted(C.FIGURES_DIR.glob("eda_*.png"))
        if figs:
            cols = st.columns(2)
            for i, f in enumerate(figs):
                cols[i % 2].image(str(f), caption=f.stem.replace("eda_", "").replace("_", " ").title())

    render_nav_footer(prev_step=5, next_step=2, next_label="Start New Inspection (Stage 02)")


# ----------------------------------------------------------------------------
# Dispatch active step
# ----------------------------------------------------------------------------
{
    1: step_1_overview,
    2: step_2_load,
    3: step_3_detect,
    4: step_4_alerts,
    5: step_5_evaluation,
    6: step_6_lab,
}[st.session_state["step"]]()
