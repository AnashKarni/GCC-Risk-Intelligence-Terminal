"""
GCC Risk Intelligence & Prediction Hub
======================================
Quantitative risk analytics, multi-model ML pipeline, SHAP explainability,
automated outlier diagnostics, PDF/Excel reporting, and Gemini-powered Q&A.
"""

from __future__ import annotations

import io
import os
import re
import warnings
from typing import Optional

import google.generativeai as genai
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import streamlit as st
import xgboost as xgb
from dotenv import load_dotenv
from matplotlib.colors import to_rgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

load_dotenv()
warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
# COLOR PALETTE (HIGH-CONTRAST TERMINAL DARK)
# ──────────────────────────────────────────────────────────────────────────────
C_BG       = "#0a0a0f"
C_SURFACE  = "#0f0f1a"
C_CARD     = "#13131f"
C_BORDER   = "#24364d"
C_ACCENT   = "#00d4ff"
C_ACCENT2  = "#ff6b35"
C_GREEN    = "#00ff88"
C_RED      = "#ff3366"
C_YELLOW   = "#ffcc00"
C_TEXT     = "#e2eef5"
C_TEXT_DIM = "#8fa8bc"
C_GRID     = "#1e2d40"

MODEL_COLORS = [C_ACCENT, C_GREEN, C_ACCENT2]

# ──────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="GCC Risk Terminal",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────────
# TERMINAL UI STYLING
# ──────────────────────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;500;600;700&family=IBM+Plex+Sans:wght@300;400;500;600;700&display=swap');

*, *::before, *::after {{ box-sizing: border-box; }}
html, body, [class*="css"] {{
    font-family: 'IBM Plex Sans', sans-serif;
    background-color: {C_BG} !important;
    color: {C_TEXT} !important;
}}
code, .mono {{ font-family: 'IBM Plex Mono', monospace !important; }}
.block-container {{ padding: 2.5rem 1.5rem 1.5rem 1.5rem !important; max-width: 100% !important; }}
.stApp, [data-testid="stAppViewContainer"] {{ background-color: {C_BG} !important; color: {C_TEXT} !important; }}

header[data-testid="stHeader"] {{
    background-color: {C_BG} !important;
    border-bottom: 1px solid {C_BORDER};
}}
header[data-testid="stHeader"] * {{ color: {C_TEXT} !important; }}

.stApp::before {{
    content: '';
    position: fixed; top: 0; left: 0; right: 0; bottom: 0;
    background: repeating-linear-gradient(
        0deg, transparent, transparent 2px,
        rgba(0,212,255,0.012) 2px, rgba(0,212,255,0.012) 4px
    );
    pointer-events: none;
    z-index: 0;
}}

.terminal-header {{
    background: linear-gradient(135deg, {C_CARD} 0%, #0d1520 50%, {C_CARD} 100%);
    border: 1px solid {C_BORDER};
    border-top: 2px solid {C_ACCENT};
    border-radius: 4px;
    padding: 1rem 1.5rem 0.8rem 1.5rem;
    margin-bottom: 0.8rem;
    position: relative;
    overflow: hidden;
}}
.terminal-header::before {{
    content: '';
    position: absolute; top: 0; left: 0; right: 0; height: 1px;
    background: linear-gradient(90deg, transparent, {C_ACCENT}, {C_GREEN}, transparent);
    animation: scanH 3s linear infinite;
}}
@keyframes scanH {{ 0% {{ transform: translateX(-100%); }} 100% {{ transform: translateX(100%); }} }}
.terminal-header .title {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.3rem; font-weight: 700; color: {C_ACCENT};
    letter-spacing: 0.08em; text-shadow: 0 0 20px rgba(0,212,255,0.45);
}}
.terminal-header .subtitle {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem; color: {C_TEXT_DIM}; letter-spacing: 0.14em; margin-top: 0.2rem;
}}
.terminal-header .status-bar {{
    display: flex; gap: 1.5rem; margin-top: 0.6rem; flex-wrap: wrap;
    font-family: 'IBM Plex Mono', monospace; font-size: 0.7rem; color: {C_TEXT};
}}
.status-dot {{
    display: inline-block; width: 6px; height: 6px; border-radius: 50%;
    background: {C_GREEN}; box-shadow: 0 0 6px {C_GREEN};
    animation: pulse 2s ease-in-out infinite; margin-right: 5px; vertical-align: middle;
}}
@keyframes pulse {{
    0%, 100% {{ opacity: 1; box-shadow: 0 0 6px {C_GREEN}; }}
    50% {{ opacity: 0.4; box-shadow: 0 0 2px {C_GREEN}; }}
}}

.kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.6rem; margin-bottom: 0.8rem; }}
.kpi-card {{
    background: {C_CARD}; border: 1px solid {C_BORDER}; border-left: 3px solid {C_ACCENT};
    border-radius: 4px; padding: 0.8rem 1rem; position: relative; overflow: hidden;
    transition: border-color 0.2s, box-shadow 0.2s;
}}
.kpi-card:hover {{ border-left-color: {C_GREEN}; box-shadow: 0 0 15px rgba(0,212,255,0.12); }}
.kpi-label {{
    font-family: 'IBM Plex Mono', monospace; font-size: 0.65rem; color: {C_TEXT_DIM};
    letter-spacing: 0.12em; text-transform: uppercase; margin-bottom: 0.3rem;
}}
.kpi-value {{
    font-family: 'IBM Plex Mono', monospace; font-size: 1.6rem; font-weight: 700;
    color: {C_ACCENT}; text-shadow: 0 0 15px rgba(0,212,255,0.35); line-height: 1;
}}
.kpi-sub {{ font-family: 'IBM Plex Mono', monospace; font-size: 0.66rem; color: {C_TEXT_DIM}; margin-top: 0.25rem; }}
.kpi-green {{ border-left-color: {C_GREEN} !important; }}
.kpi-green .kpi-value {{ color: {C_GREEN}; text-shadow: 0 0 15px rgba(0,255,136,0.35); }}
.kpi-red {{ border-left-color: {C_RED} !important; }}
.kpi-red .kpi-value {{ color: {C_RED}; text-shadow: 0 0 15px rgba(255,51,102,0.35); }}
.kpi-amber {{ border-left-color: {C_YELLOW} !important; }}
.kpi-amber .kpi-value {{ color: {C_YELLOW}; text-shadow: 0 0 15px rgba(255,204,0,0.35); }}

.section-header {{
    font-family: 'IBM Plex Mono', monospace; font-size: 0.74rem; font-weight: 600;
    color: {C_ACCENT}; letter-spacing: 0.18em; text-transform: uppercase;
    border-bottom: 1px solid {C_BORDER}; padding-bottom: 0.4rem; margin-bottom: 1rem;
    display: flex; align-items: center; gap: 0.5rem;
}}
.section-header::before {{ content: '▶'; font-size: 0.5rem; color: {C_ACCENT}; }}

.leaderboard-row {{
    background: {C_CARD}; border: 1px solid {C_BORDER}; border-radius: 4px;
    padding: 0.7rem 1rem; margin-bottom: 0.4rem;
    display: flex; align-items: center; gap: 1rem;
    font-family: 'IBM Plex Mono', monospace; font-size: 0.78rem;
}}
.leaderboard-row:hover {{ background: #181c2e; }}
.leaderboard-row.winner {{
    border-color: {C_ACCENT}; background: linear-gradient(135deg, #0d1826, {C_CARD});
    box-shadow: 0 0 20px rgba(0,212,255,0.1);
}}
.lb-rank {{ color: {C_TEXT_DIM}; width: 24px; }}
.lb-name {{ color: {C_TEXT}; flex: 1; font-weight: 600; }}
.lb-metric {{ color: {C_ACCENT}; width: 92px; text-align: right; }}
.lb-badge {{ padding: 2px 8px; border-radius: 2px; font-size: 0.66rem; font-weight: 700; }}
.badge-excellent {{ background: rgba(0,255,136,0.15); color: {C_GREEN}; border: 1px solid {C_GREEN}55; }}
.badge-good      {{ background: rgba(255,204,0,0.15);  color: {C_YELLOW}; border: 1px solid {C_YELLOW}55; }}
.badge-poor      {{ background: rgba(255,51,102,0.15); color: {C_RED}; border: 1px solid {C_RED}55; }}

.pred-terminal {{
    font-family: 'IBM Plex Mono', monospace; border-radius: 4px; padding: 1.2rem 1.5rem;
    margin: 0.8rem 0; text-align: center; font-size: 1.1rem; font-weight: 700; letter-spacing: 0.05em;
}}
.pred-safe {{
    background: linear-gradient(135deg, rgba(0,255,136,0.1), rgba(0,212,255,0.06));
    border: 1px solid {C_GREEN}; color: {C_GREEN};
}}
.pred-danger {{
    background: linear-gradient(135deg, rgba(255,51,102,0.12), rgba(255,107,53,0.06));
    border: 1px solid {C_RED}; color: {C_RED};
}}
.pred-terminal .conf-bar {{
    height: 3px; border-radius: 2px; margin-top: 0.6rem;
    background: linear-gradient(90deg, currentColor, transparent);
}}

section[data-testid="stSidebar"] {{
    background: {C_SURFACE} !important;
    border-right: 1px solid {C_BORDER};
}}
section[data-testid="stSidebar"] .block-container {{ padding: 1rem !important; }}
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] small {{ color: {C_TEXT} !important; }}

[data-testid="stFileUploaderDropzone"] {{
    background-color: {C_CARD} !important;
    border: 1px dashed {C_ACCENT}66 !important;
    border-radius: 6px !important;
    color: {C_TEXT} !important;
}}
[data-testid="stFileUploaderDropzone"] * {{ color: {C_TEXT} !important; }}
[data-testid="stFileUploaderDropzone"] button {{
    background: #0d1a26 !important;
    color: {C_ACCENT} !important;
    border: 1px solid {C_ACCENT}88 !important;
    font-family: 'IBM Plex Mono', monospace !important;
}}
[data-testid="stFileUploaderFile"],
[data-testid="stFileUploaderFile"] * {{ color: {C_TEXT} !important; }}

.stTabs [data-baseweb="tab-list"] {{ background: {C_CARD}; border-bottom: 1px solid {C_BORDER}; gap: 0; }}
.stTabs [data-baseweb="tab"] {{
    font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; letter-spacing: 0.08em;
    color: {C_TEXT_DIM} !important; padding: 0.55rem 1rem; border-bottom: 2px solid transparent; background: transparent;
}}
.stTabs [data-baseweb="tab"]:hover {{ color: {C_TEXT} !important; }}
.stTabs [aria-selected="true"] {{
    color: {C_ACCENT} !important; border-bottom-color: {C_ACCENT} !important;
    background: rgba(0,212,255,0.08) !important;
}}

.stButton > button, .stDownloadButton > button {{
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.75rem !important; letter-spacing: 0.08em !important;
    background: linear-gradient(135deg, #0d1a26, #0a1520) !important;
    color: {C_ACCENT} !important;
    border: 1px solid {C_ACCENT}88 !important;
    border-radius: 3px !important;
    transition: all 0.2s !important;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
    background: rgba(0,212,255,0.14) !important;
    border-color: {C_ACCENT} !important;
    box-shadow: 0 0 15px rgba(0,212,255,0.22) !important;
    color: #ffffff !important;
}}

[data-testid="stMetric"], [data-testid="metric-container"] {{
    background: {C_CARD} !important;
    border: 1px solid {C_BORDER} !important;
    border-radius: 4px !important;
    padding: 0.7rem 0.9rem !important;
}}
[data-testid="stMetricLabel"] *, [data-testid="metric-container"] label {{
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.68rem !important; letter-spacing: 0.1em !important;
    color: {C_TEXT_DIM} !important;
}}
[data-testid="stMetricValue"] *, [data-testid="metric-container"] [data-testid="stMetricValue"] {{
    font-family: 'IBM Plex Mono', monospace !important;
    color: {C_ACCENT} !important; font-size: 1.55rem !important; font-weight: 700 !important;
}}

[data-testid="stExpander"] {{
    background: {C_CARD} !important;
    border: 1px solid {C_BORDER} !important;
    border-radius: 4px !important;
}}
[data-testid="stExpander"] details {{ background: {C_CARD} !important; }}
[data-testid="stExpander"] summary {{
    background: {C_CARD} !important;
    color: {C_TEXT} !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.76rem !important;
    font-weight: 500 !important;
}}
[data-testid="stExpander"] summary:hover {{
    background: #182032 !important;
    color: {C_ACCENT} !important;
}}
[data-testid="stExpander"] summary svg {{ fill: {C_ACCENT} !important; color: {C_ACCENT} !important; }}
[data-testid="stExpanderDetails"] {{
    background: {C_SURFACE} !important;
    color: {C_TEXT} !important;
    border-top: 1px solid {C_BORDER} !important;
}}

.stSelectbox label, .stSlider label, .stRadio label, .stNumberInput label, .stTextInput label {{
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.72rem !important; color: {C_TEXT_DIM} !important; letter-spacing: 0.06em;
}}
.stRadio div[role="radiogroup"] p, .stRadio span {{ color: {C_TEXT} !important; }}
div[data-baseweb="select"] > div {{
    background: {C_CARD} !important;
    border-color: {C_BORDER} !important;
    color: {C_TEXT} !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.78rem !important;
}}
div[data-baseweb="select"] span, div[data-baseweb="select"] svg {{ color: {C_TEXT} !important; fill: {C_TEXT} !important; }}
ul[role="listbox"] {{ background: {C_CARD} !important; border: 1px solid {C_BORDER} !important; }}
ul[role="listbox"] li {{ color: {C_TEXT} !important; font-family: 'IBM Plex Mono', monospace !important; }}
ul[role="listbox"] li:hover {{ background: #1c283d !important; color: {C_ACCENT} !important; }}

input[type="text"], input[type="number"] {{
    background: {C_CARD} !important;
    color: {C_TEXT} !important;
    border: 1px solid {C_BORDER} !important;
    font-family: 'IBM Plex Mono', monospace !important;
}}
input::placeholder {{ color: {C_TEXT_DIM} !important; }}

.stProgress > div > div {{ background: {C_ACCENT} !important; }}
.stAlert, .stAlert * {{ font-family: 'IBM Plex Mono', monospace !important; font-size: 0.74rem !important; color: {C_TEXT} !important; }}
.dataframe {{ font-family: 'IBM Plex Mono', monospace !important; font-size: 0.74rem !important; }}

.stMarkdown table {{ color: {C_TEXT} !important; border-color: {C_BORDER} !important; }}
.stMarkdown th {{ background: {C_CARD} !important; color: {C_ACCENT} !important; border-color: {C_BORDER} !important; }}
.stMarkdown td {{ background: {C_SURFACE} !important; color: {C_TEXT} !important; border-color: {C_BORDER} !important; }}

::-webkit-scrollbar {{ width: 5px; height: 5px; }}
::-webkit-scrollbar-track {{ background: {C_BG}; }}
::-webkit-scrollbar-thumb {{ background: {C_BORDER}; border-radius: 2px; }}
::-webkit-scrollbar-thumb:hover {{ background: {C_ACCENT}88; }}

.gauge-wrap {{ display: flex; justify-content: center; margin: 0.5rem 0; }}
.onboarding-box {{
    background: linear-gradient(135deg, {C_CARD}, #0d1520);
    border: 1px dashed {C_BORDER}; border-radius: 6px;
    padding: 2.5rem 2rem; text-align: center; margin-top: 1rem;
    font-family: 'IBM Plex Mono', monospace;
}}
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────────────────
# TERMINAL HEADER
# ──────────────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="terminal-header">
    <div class="title">📡 GCC RISK INTELLIGENCE TERMINAL</div>
    <div class="subtitle">QUANTITATIVE RISK ANALYTICS · ML PREDICTION ENGINE · REAL-TIME EXPLAINABILITY</div>
    <div class="status-bar">
        <span><span class="status-dot"></span>SYSTEM ONLINE</span>
        <span style="color:{C_TEXT_DIM}">│</span>
        <span style="color:{C_YELLOW}">ENGINE: XGBoost + RF + LR</span>
        <span style="color:{C_TEXT_DIM}">│</span>
        <span style="color:{C_ACCENT}">SHAP EXPLAINER READY</span>
        <span style="color:{C_TEXT_DIM}">│</span>
        <span style="color:{C_GREEN}">ZERO-LEAKAGE PIPELINE</span>
    </div>
</div>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# UI & PLOTTING HELPERS
# ──────────────────────────────────────────────────────────────────────────────
def terminal_fig(figsize=(8, 4)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(C_BG)
    ax.set_facecolor(C_CARD)
    ax.tick_params(colors=C_TEXT, labelsize=8)
    ax.xaxis.label.set_color(C_TEXT)
    ax.yaxis.label.set_color(C_TEXT)
    ax.title.set_color(C_ACCENT)
    for spine in ax.spines.values():
        spine.set_edgecolor(C_GRID)
    ax.grid(True, color=C_GRID, linewidth=0.5, alpha=0.7)
    return fig, ax


def render_fig(fig):
    """Display a Matplotlib figure in Streamlit and free memory."""
    st.pyplot(fig)
    plt.close(fig)


def style_shap_fig(fig):
    """Apply high-contrast dark terminal styling to SHAP Matplotlib figures."""
    fig.patch.set_facecolor(C_BG)
    for ax in fig.axes:
        if ax.patch.get_visible():
            ax.set_facecolor(C_CARD)
        ax.tick_params(colors=C_TEXT, which="both", labelsize=8.5)
        ax.xaxis.label.set_color(C_TEXT)
        ax.yaxis.label.set_color(C_TEXT)
        ax.title.set_color(C_ACCENT)
        for spine in ax.spines.values():
            spine.set_edgecolor(C_GRID)
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_color(C_TEXT)
        for txt in ax.texts:
            try:
                r, g, b = to_rgb(txt.get_color())
                chroma = max(r, g, b) - min(r, g, b)
                luminance = 0.299 * r + 0.587 * g + 0.114 * b
                if chroma < 0.15 and luminance < 0.65:
                    txt.set_color(C_TEXT)
            except Exception:
                txt.set_color(C_TEXT)
    return fig


def get_badge_html(score: float) -> str:
    if score >= 0.85:
        return f'<span class="lb-badge badge-excellent">▲ {score:.3f}</span>'
    if score >= 0.70:
        return f'<span class="lb-badge badge-good">◆ {score:.3f}</span>'
    return f'<span class="lb-badge badge-poor">▼ {score:.3f}</span>'


def kpi_card(label: str, value: str, sub: str = "", color_class: str = "") -> str:
    return f"""
    <div class="kpi-card {color_class}">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-sub">{sub}</div>
    </div>"""


def section_header(icon: str, title: str):
    st.markdown(f'<div class="section-header">{icon} {title}</div>', unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# DATA LOADING & CONTEXT DETECTION
# ──────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data(file_bytes: bytes, filename: str) -> Optional[pd.DataFrame]:
    try:
        df = pd.read_csv(io.BytesIO(file_bytes))
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
        if df.empty or df.shape[1] < 2:
            raise ValueError("Dataset must contain at least 2 columns and 1 row.")
        return df
    except Exception as exc:
        st.error(f"Unable to read '{filename}': {exc}")
        return None


def detect_context_and_target(df: pd.DataFrame) -> tuple[str, Optional[str]]:
    cols = df.columns.tolist()
    if "class" in cols and any(re.fullmatch(r"v\d+", c) for c in cols):
        return "Credit Card Fraud", "class"
    if "exited" in cols:
        return "Customer Churn", "exited"
    if "churn" in cols:
        return "Customer Churn", "churn"
    if "loan_status" in cols:
        return "Loan Risk", "loan_status"
    if "default" in cols:
        return "Loan Risk", "default"
    if "fraud" in cols:
        return "Financial Fraud", "fraud"
    if "risk" in cols:
        return "General Risk", "risk"
    for col in df.columns:
        if df[col].dropna().nunique() == 2:
            return "General Finance", col
    return "General Finance", None


# ──────────────────────────────────────────────────────────────────────────────
# PREPROCESSING & FEATURE SCALING
# ──────────────────────────────────────────────────────────────────────────────
_ID_PATTERN = re.compile(
    r"^(?:id|index|unnamed:_0|rownum|rownumber|name|surname|first_name|last_name|"
    r"customer_name|full_name)$|"
    r"(?:^|_)(?:id|rownum|rownumber|surname)(?:$|_)|"
    r"(?:customer|user|client|account|transaction|loan|record|row)id$"
)


def is_identifier_column(col_name: str) -> bool:
    """Detect non-predictive ID or name columns without matching words like 'paid' or 'valid'."""
    return bool(_ID_PATTERN.search(col_name.lower()))


def preprocess_data(df: pd.DataFrame, target_col: str) -> tuple[pd.DataFrame, pd.Series, dict]:
    df_proc = df.dropna(subset=[target_col]).copy()

    drop_cols: list[str] = []
    for col in df_proc.columns:
        if col == target_col:
            continue
        if is_identifier_column(col):
            drop_cols.append(col)
        elif df_proc[col].dtype == "object" and df_proc[col].nunique() > 50:
            drop_cols.append(col)
    df_proc.drop(columns=list(set(drop_cols)), inplace=True, errors="ignore")

    cat_feature_cols = [c for c in df_proc.select_dtypes(include="object").columns if c != target_col]
    for col in cat_feature_cols:
        df_proc[col] = df_proc[col].fillna("MISSING").astype(str)

    cat_mappings = {col: sorted(df_proc[col].unique().tolist()) for col in cat_feature_cols}

    le = LabelEncoder()
    if df_proc[target_col].dtype in ("object", "bool"):
        df_proc[target_col] = le.fit_transform(df_proc[target_col].astype(str))
    else:
        df_proc[target_col] = le.fit_transform(df_proc[target_col])

    X = df_proc.drop(columns=[target_col])
    y = pd.Series(df_proc[target_col].astype(int), index=df_proc.index, name=target_col)
    return X, y, cat_mappings


def make_processed(
    X_raw_df: pd.DataFrame,
    ohe: Optional[OneHotEncoder],
    imputer: Optional[SimpleImputer],
    cat_cols: list[str],
    num_cols: list[str],
) -> pd.DataFrame:
    """Transform raw features into the numeric + one-hot matrix expected by trained models."""
    if cat_cols and ohe is not None:
        ohe_part = ohe.transform(X_raw_df[cat_cols])
        ohe_names = ohe.get_feature_names_out(cat_cols).tolist()
    else:
        ohe_part, ohe_names = np.empty((len(X_raw_df), 0)), []

    if num_cols and imputer is not None:
        num_part = imputer.transform(X_raw_df[num_cols])
    else:
        num_part = np.empty((len(X_raw_df), 0))

    return pd.DataFrame(np.hstack([num_part, ohe_part]), columns=num_cols + ohe_names)


def scale_numeric_columns(
    X_df: pd.DataFrame,
    scaler: Optional[StandardScaler],
    num_cols: list[str],
) -> pd.DataFrame:
    """Apply StandardScaler strictly to numeric columns, preserving one-hot indicators."""
    X_scaled = X_df.copy()
    valid_num_cols = [c for c in num_cols if c in X_scaled.columns]
    if scaler is not None and valid_num_cols:
        X_scaled[valid_num_cols] = scaler.transform(X_scaled[valid_num_cols])
    return X_scaled


# ──────────────────────────────────────────────────────────────────────────────
# MODEL TRAINING PIPELINE
# ──────────────────────────────────────────────────────────────────────────────
def train_all_models(X_train_raw, X_test_raw, y_train, y_test, progress_bar) -> tuple:
    cat_cols = X_train_raw.select_dtypes(include="object").columns.tolist()
    num_cols = X_train_raw.select_dtypes(include="number").columns.tolist()

    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop="first")
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False, drop="first")

    if cat_cols:
        ohe_train = ohe.fit_transform(X_train_raw[cat_cols])
        ohe_test  = ohe.transform(X_test_raw[cat_cols])
        ohe_cols  = ohe.get_feature_names_out(cat_cols).tolist()
    else:
        ohe = None
        ohe_train = np.empty((len(X_train_raw), 0))
        ohe_test  = np.empty((len(X_test_raw), 0))
        ohe_cols  = []
    progress_bar.progress(15, "One-Hot Encoder fitted")

    if num_cols:
        imputer = SimpleImputer(strategy="median")
        num_train = imputer.fit_transform(X_train_raw[num_cols])
        num_test  = imputer.transform(X_test_raw[num_cols])
    else:
        imputer = None
        num_train = np.empty((len(X_train_raw), 0))
        num_test  = np.empty((len(X_test_raw), 0))
    progress_bar.progress(25, "Median Imputer fitted")

    final_feature_cols = num_cols + ohe_cols
    X_train = pd.DataFrame(np.hstack([num_train, ohe_train]), columns=final_feature_cols)
    X_test  = pd.DataFrame(np.hstack([num_test,  ohe_test]),  columns=final_feature_cols)

    class_counts = y_train.value_counts()
    if len(class_counts) < 2:
        raise ValueError(f"Training split contains only one class: {class_counts.index[0]}")
    imbalance_ratio = float(min(max(int(class_counts.get(0, 1)) / int(class_counts.get(1, 1)), 1.0), 100.0))

    scaler: Optional[StandardScaler] = None
    if num_cols:
        scaler = StandardScaler()
        scaler.fit(X_train[num_cols])

    X_train_sc = scale_numeric_columns(X_train, scaler, num_cols)
    X_test_sc  = scale_numeric_columns(X_test, scaler, num_cols)

    models: dict = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, class_weight="balanced"),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=100, random_state=42, eval_metric="logloss",
            verbosity=0, scale_pos_weight=imbalance_ratio,
        ),
    }

    results: dict = {}
    for step_i, (name, model) in enumerate(models.items()):
        progress_bar.progress(30 + step_i * 23, f"Training {name}...")
        if name == "Logistic Regression":
            model.fit(X_train_sc, y_train)
            y_pred, y_prob, cv_X = model.predict(X_test_sc), model.predict_proba(X_test_sc)[:, 1], X_train_sc
        else:
            model.fit(X_train, y_train)
            y_pred, y_prob, cv_X = model.predict(X_test), model.predict_proba(X_test)[:, 1], X_train

        acc = accuracy_score(y_test, y_pred)
        f1  = f1_score(y_test, y_pred, average="macro")
        try:
            auc = roc_auc_score(y_test, y_prob)
        except Exception:
            auc = 0.0
        try:
            cv_scores = cross_val_score(model, cv_X, y_train, cv=5, scoring="roc_auc", n_jobs=-1)
            cv_mean, cv_std = float(cv_scores.mean()), float(cv_scores.std())
        except Exception:
            cv_mean, cv_std = 0.0, 0.0

        results[name] = {
            "model": model, "y_pred": y_pred, "y_prob": y_prob,
            "accuracy": acc, "f1": f1, "auc": auc,
            "cv_auc_mean": cv_mean, "cv_auc_std": cv_std,
        }

    progress_bar.progress(100, "Training complete")
    return results, ohe, imputer, scaler, final_feature_cols


# ──────────────────────────────────────────────────────────────────────────────
# VISUALIZATION FUNCTIONS
# ──────────────────────────────────────────────────────────────────────────────
def plot_roc_comparison(results: dict, y_test):
    fig, ax = terminal_fig((7, 4))
    for (name, res), col in zip(results.items(), MODEL_COLORS):
        try:
            fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
            ax.plot(fpr, tpr, color=col, lw=2, label=f"{name}  AUC={res['auc']:.3f}", alpha=0.9)
            ax.fill_between(fpr, tpr, alpha=0.06, color=col)
        except Exception:
            pass
    ax.plot([0, 1], [0, 1], "--", color=C_TEXT_DIM, lw=1, alpha=0.6)
    ax.set_xlabel("FALSE POSITIVE RATE", color=C_TEXT_DIM, fontsize=7.5, labelpad=6)
    ax.set_ylabel("TRUE POSITIVE RATE", color=C_TEXT_DIM, fontsize=7.5, labelpad=6)
    ax.set_title("ROC CURVE COMPARISON", color=C_ACCENT, fontsize=9, pad=8, fontfamily="monospace", fontweight="bold")
    ax.legend(facecolor=C_CARD, edgecolor=C_BORDER, labelcolor=C_TEXT, fontsize=7.5, framealpha=0.9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    plt.tight_layout(pad=1.2)
    return fig


def plot_confusion_matrix_chart(y_test, y_pred, title: str):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = terminal_fig((4.5, 3.5))
    cmap = plt.cm.colors.LinearSegmentedColormap.from_list("terminal_cmap", [C_CARD, C_ACCENT + "88", C_ACCENT], N=256)
    sns.heatmap(
        cm, annot=True, fmt="d", cmap=cmap, ax=ax, linewidths=1, linecolor=C_BG,
        annot_kws={"size": 13, "color": "white", "fontfamily": "monospace", "fontweight": "bold"},
    )
    ax.set_title(title, color=C_ACCENT, fontsize=8, pad=8, fontfamily="monospace")
    ax.set_xlabel("PREDICTED", color=C_TEXT_DIM, fontsize=7.5)
    ax.set_ylabel("ACTUAL", color=C_TEXT_DIM, fontsize=7.5)
    plt.tight_layout(pad=1.0)
    return fig


def plot_feature_importance(model, feature_names: list[str], title: str):
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
    elif hasattr(model, "coef_"):
        imp = np.abs(model.coef_[0])
    else:
        return None

    fi = pd.Series(imp, index=feature_names).sort_values(ascending=True).tail(15)
    n = len(fi)
    fig, ax = terminal_fig((7, max(3.5, n * 0.38)))
    colors = plt.cm.YlOrRd(np.linspace(0.35, 1.0, n))
    bars = ax.barh(fi.index, fi.values, color=colors, edgecolor="none", height=0.65)
    for bar, val, col in zip(bars, fi.values, colors):
        ax.barh(bar.get_y() + bar.get_height() / 2, val * 0.95, height=0.2, left=0, color=col, alpha=0.3, edgecolor="none")

    ax.set_title(f"FEATURE IMPORTANCE — {title.upper()}", color=C_ACCENT, fontsize=8, pad=8, fontfamily="monospace", fontweight="bold")
    ax.set_xlabel("IMPORTANCE SCORE", color=C_TEXT_DIM, fontsize=7.5)
    ax.tick_params(labelsize=8, colors=C_TEXT)
    plt.tight_layout(pad=1.2)
    return fig


def plot_distribution(series: pd.Series, col_name: str, is_numeric: bool):
    fig, ax = terminal_fig((6, 3))
    clean_series = series.dropna()

    if is_numeric and not clean_series.empty:
        n, bins, patches = ax.hist(clean_series, bins=40, edgecolor="none", alpha=0.0)
        if len(patches) > 0:
            for i, patch in enumerate(patches):
                patch.set_facecolor(plt.cm.cool((i / len(patches)) * 0.6 + 0.2))
                patch.set_alpha(0.85)
            ax.fill_between([(bins[i] + bins[i + 1]) / 2 for i in range(len(bins) - 1)], n, alpha=0.15, color=C_ACCENT)
        if clean_series.nunique() > 1:
            try:
                from scipy.stats import gaussian_kde
                kde = gaussian_kde(clean_series)
                xs = np.linspace(clean_series.min(), clean_series.max(), 200)
                ys = kde(xs) * len(clean_series) * (bins[1] - bins[0])
                ax.plot(xs, ys, color=C_ACCENT, lw=2, alpha=0.9)
                ax.fill_between(xs, ys, alpha=0.08, color=C_ACCENT)
            except Exception:
                pass
    else:
        vc = clean_series.value_counts().head(12)
        colors = [C_ACCENT, C_GREEN, C_ACCENT2, C_YELLOW, C_RED] * 3
        bars = ax.bar(range(len(vc)), vc.values, color=colors[: len(vc)], edgecolor="none", width=0.7)
        ax.set_xticks(range(len(vc)))
        ax.set_xticklabels(vc.index.astype(str), rotation=30, ha="right", fontsize=7.5, color=C_TEXT)
        for bar, val in zip(bars, vc.values):
            ax.fill_between([bar.get_x(), bar.get_x() + bar.get_width()], [0, 0], [val, val], alpha=0.15, color=bar.get_facecolor())

    ax.set_title(f"DISTRIBUTION: {col_name.upper()}", color=C_ACCENT, fontsize=8, pad=8, fontfamily="monospace", fontweight="bold")
    ax.set_xlabel(col_name.upper(), color=C_TEXT_DIM, fontsize=7.5)
    ax.set_ylabel("COUNT / DENSITY", color=C_TEXT_DIM, fontsize=7.5)
    plt.tight_layout(pad=1.2)
    return fig


def plot_risk_gauge(probability: float):
    """Render a semicircular risk gauge chart."""
    fig, ax = plt.subplots(figsize=(5, 3), subplot_kw=dict(aspect="equal"))
    fig.patch.set_facecolor(C_BG)
    ax.set_facecolor(C_BG)

    r_outer, r_inner = 1.0, 0.55
    segments = [
        (np.linspace(np.pi, np.pi * 0.6, 100), C_GREEN),
        (np.linspace(np.pi * 0.6, np.pi * 0.3, 100), C_YELLOW),
        (np.linspace(np.pi * 0.3, 0, 100), C_RED),
    ]
    for t_seg, col in segments:
        ax.fill_between(np.cos(t_seg), np.sin(t_seg) * r_inner, np.sin(t_seg) * r_outer, color=col, alpha=0.28)
        ax.plot(np.cos(t_seg) * r_outer, np.sin(t_seg) * r_outer, color=col, lw=2, alpha=0.9)
        ax.plot(np.cos(t_seg) * r_inner, np.sin(t_seg) * r_inner, color=col, lw=1, alpha=0.5)

    angle = np.pi * (1 - probability)
    needle_color = C_GREEN if probability < 0.4 else (C_YELLOW if probability < 0.7 else C_RED)
    ax.annotate(
        "", xy=(np.cos(angle) * 0.72, np.sin(angle) * 0.72), xytext=(0, 0),
        arrowprops=dict(arrowstyle="-|>", color=needle_color, lw=2.5, mutation_scale=14),
    )
    ax.plot(0, 0, "o", color=needle_color, markersize=8, markerfacecolor=C_CARD, markeredgewidth=2)

    ax.text(-1.12, -0.08, "LOW", color=C_GREEN, fontsize=7.5, fontfamily="monospace", ha="center", fontweight="bold")
    ax.text(0, 1.08, "MED", color=C_YELLOW, fontsize=7.5, fontfamily="monospace", ha="center", fontweight="bold")
    ax.text(1.12, -0.08, "HIGH", color=C_RED, fontsize=7.5, fontfamily="monospace", ha="center", fontweight="bold")
    ax.text(0, -0.28, f"{probability * 100:.1f}%", color=needle_color, fontsize=18, fontfamily="monospace", ha="center", va="center", fontweight="bold")
    ax.text(0, -0.46, "RISK PROBABILITY", color=C_TEXT_DIM, fontsize=7, fontfamily="monospace", ha="center", va="center")

    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-0.6, 1.2)
    ax.axis("off")
    plt.tight_layout(pad=0.5)
    return fig


def plot_prob_bars(pred_prob: np.ndarray):
    fig, ax = terminal_fig((6, 1.8))
    for val, col, lbl, yp in zip(pred_prob, [C_GREEN, C_RED], ["LOW RISK", "HIGH RISK"], [0.65, 0.1]):
        ax.barh(yp, 1.0, height=0.25, color=C_GRID, left=0, edgecolor="none")
        ax.barh(yp, val, height=0.25, color=col, left=0, edgecolor="none", alpha=0.9)
        ax.text(1.02, yp, f"{val * 100:.1f}%", color=col, fontsize=8.5, fontfamily="monospace", fontweight="bold", va="center")
        ax.text(-0.02, yp, lbl, color=C_TEXT, fontsize=7, fontfamily="monospace", va="center", ha="right")
    ax.set_xlim(-0.24, 1.18)
    ax.set_ylim(-0.1, 1.0)
    ax.axis("off")
    plt.tight_layout(pad=0.5)
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# PDF REPORT GENERATOR
# ──────────────────────────────────────────────────────────────────────────────
def generate_pdf_report(df, results, best_name, target_col, context) -> bytes:
    try:
        from reportlab.lib import colors as rl_colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

        buf = io.BytesIO()
        doc = SimpleDocTemplate(buf, pagesize=A4, topMargin=1.5 * cm, bottomMargin=1.5 * cm, leftMargin=2 * cm, rightMargin=2 * cm)
        bg_col, cyan, dim = rl_colors.HexColor("#0a0a0f"), rl_colors.HexColor("#00d4ff"), rl_colors.HexColor("#e2eef5")

        title_style = ParagraphStyle("title", fontSize=16, textColor=cyan, fontName="Courier-Bold", spaceAfter=4)
        sub_style   = ParagraphStyle("sub",   fontSize=8,  textColor=dim,  fontName="Courier", spaceAfter=12)
        head_style  = ParagraphStyle("head",  fontSize=10, textColor=cyan, fontName="Courier-Bold", spaceAfter=6, spaceBefore=12)

        story = [
            Paragraph("GCC RISK INTELLIGENCE TERMINAL", title_style),
            Paragraph(f"AUTOMATED RISK REPORT  ·  CONTEXT: {context.upper()}  ·  TARGET: {target_col.upper()}", sub_style),
            Spacer(1, 0.3 * cm),
            Paragraph("DATASET SUMMARY", head_style),
        ]

        data_rows = [
            ["METRIC", "VALUE"],
            ["Total Records", f"{len(df):,}"],
            ["Features", f"{df.shape[1] - 1}"],
            ["Target Column", target_col],
            ["Missing Values", f"{df.isnull().sum().sum():,}"],
            ["Context", context],
        ]
        tbl_style = TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), cyan),
            ("TEXTCOLOR",  (0, 0), (-1, 0), bg_col),
            ("FONTNAME",   (0, 0), (-1, -1), "Courier"),
            ("FONTSIZE",   (0, 0), (-1, -1), 7.5),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [rl_colors.HexColor("#13131f"), rl_colors.HexColor("#0f0f1a")]),
            ("TEXTCOLOR",  (0, 1), (-1, -1), dim),
            ("GRID",       (0, 0), (-1, -1), 0.5, rl_colors.HexColor("#24364d")),
            ("PADDING",    (0, 0), (-1, -1), 5),
        ])
        tbl = Table(data_rows, colWidths=[8 * cm, 8 * cm])
        tbl.setStyle(tbl_style)
        story.append(tbl)

        story.append(Paragraph("MODEL PERFORMANCE LEADERBOARD", head_style))
        model_rows = [["MODEL", "ACCURACY", "F1 MACRO", "AUC (TEST)", "CV AUC", "RANK"]]
        for rank, (name, r) in enumerate(sorted(results.items(), key=lambda x: x[1]["auc"], reverse=True), 1):
            model_rows.append([
                name, f"{r['accuracy']:.4f}", f"{r['f1']:.4f}", f"{r['auc']:.4f}",
                f"{r['cv_auc_mean']:.3f}±{r['cv_auc_std']:.3f}",
                f"#{rank} {'★ BEST' if name == best_name else ''}",
            ])
        tbl2 = Table(model_rows, colWidths=[4.5 * cm, 2.5 * cm, 2.5 * cm, 2.5 * cm, 3 * cm, 2 * cm])
        tbl2.setStyle(tbl_style)
        story.append(tbl2)
        story.append(Spacer(1, 0.5 * cm))
        story.append(
            Paragraph(
                "Generated by GCC Risk Intelligence Terminal · Zero-Leakage ML Pipeline",
                ParagraphStyle("foot", fontSize=7, textColor=rl_colors.HexColor("#8fa8bc"), fontName="Courier"),
            )
        )
        doc.build(story)
        buf.seek(0)
        return buf.read()
    except ImportError:
        return b""


# ──────────────────────────────────────────────────────────────────────────────
# GEMINI DATA ASSISTANT HELPERS
# ──────────────────────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner=False)
def resolve_gemini_model(api_key: str) -> Optional[str]:
    """Resolve and cache the best available Gemini text generation model for the configured API key."""
    genai.configure(api_key=api_key)
    blocked = ("tts", "audio", "image", "imagen", "veo", "embedding", "aqa", "live")
    valid_models = [
        m.name.replace("models/", "")
        for m in genai.list_models()
        if "generateContent" in (getattr(m, "supported_generation_methods", []) or [])
        and not any(k in m.name.lower() for k in blocked)
    ]
    if not valid_models:
        return None
    for preferred in ("gemini-2.5-flash", "gemini-2.0-flash", "gemini-flash-latest", "gemini-2.5-pro"):
        if preferred in valid_models:
            return preferred
    for preferred in ("gemini-2.5-flash", "gemini-2.0-flash"):
        for available in valid_models:
            if preferred in available:
                return available
    return valid_models[0]


def build_data_context(df: pd.DataFrame, target_col: str, context: str, results: Optional[dict] = None) -> str:
    ctx_parts = [
        f"DATASET CONTEXT: {context}",
        f"TARGET COLUMN: {target_col} (binary values: {df[target_col].dropna().unique().tolist()})",
        f"SHAPE: {df.shape[0]:,} rows x {df.shape[1]} columns",
        f"COLUMNS: {', '.join(df.columns.tolist())}",
        f"TARGET DISTRIBUTION: {dict(df[target_col].value_counts().items())}",
        f"TOTAL MISSING VALUES: {int(df.isnull().sum().sum()):,}",
    ]
    num_cols = df.select_dtypes(include="number").columns.tolist()
    if num_cols:
        ctx_parts.append(f"NUMERIC SUMMARY (top 8 columns):\n{df[num_cols[:8]].describe().round(2).to_string()}")
    if results:
        best = max(results, key=lambda k: results[k]["auc"])
        ctx_parts.append(
            f"BEST ML MODEL: {best} "
            f"(AUC={results[best]['auc']:.3f}, F1={results[best]['f1']:.3f}, Accuracy={results[best]['accuracy']:.3f})"
        )
    return "\n\n".join(ctx_parts)


def ask_data_assistant(question: str, data_context: str, chat_history: list[dict]) -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return "Configuration Error: `GEMINI_API_KEY` was not found in your environment or `.env` file."
    chosen_model = None
    try:
        chosen_model = resolve_gemini_model(api_key)
        if not chosen_model:
            return "API Error: No compatible Gemini text generation models are enabled for this API key."
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(chosen_model)
        formatted_history = [
            {"role": "user" if msg["role"] == "user" else "model", "parts": [msg["content"]]}
            for msg in chat_history[-6:]
        ]
        chat = model.start_chat(history=formatted_history)
        prompt = (
            "You are a senior quantitative risk and data analyst.\n"
            "Use ONLY the dataset context provided below to answer the user's question.\n"
            f"Dataset Context:\n{data_context}\n\n"
            f"User Question: {question}\n\n"
            "Provide a clear, concise, and accurate answer grounded in the numbers above. "
            "If the requested detail is not present in the context, state that explicitly. "
            "Respond in the same language as the user."
        )
        return chat.send_message(prompt).text
    except Exception as exc:
        return f"API Error ({chosen_model or 'unresolved model'}): {exc}"


# ──────────────────────────────────────────────────────────────────────────────
# SIDEBAR & SESSION MANAGEMENT
# ──────────────────────────────────────────────────────────────────────────────
st.sidebar.markdown(f"""
<div style="font-family:'IBM Plex Mono',monospace; font-size:0.7rem; color:{C_ACCENT};
            letter-spacing:0.15em; text-transform:uppercase; margin-bottom:0.8rem;
            border-bottom:1px solid {C_BORDER}; padding-bottom:0.5rem;">
    ⚙ CONTROL PANEL
</div>
""", unsafe_allow_html=True)

uploaded_file = st.sidebar.file_uploader(
    "UPLOAD DATASET (CSV)",
    type="csv",
    help="Upload a CSV dataset containing a binary target column (max 200MB).",
)

MODEL_STATE_KEYS = [
    "results", "best_model", "best_name", "best_scaler", "best_imputer",
    "best_ohe", "model_feature_cols", "cat_mappings",
    "X", "y", "X_train", "X_test", "y_train", "y_test", "features",
    "train_cat_cols", "train_num_cols", "live_pred_result", "shap_result",
]
ALL_RESET_KEYS = MODEL_STATE_KEYS + ["chat_history", "chat_pending"]

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
    file_signature = (uploaded_file.name, len(file_bytes))
    if st.session_state.get("_last_file") != file_signature:
        for k in ALL_RESET_KEYS:
            st.session_state.pop(k, None)
        st.session_state["_last_file"] = file_signature
        st.session_state.pop("_last_target", None)

    df = load_data(file_bytes, uploaded_file.name)
    if df is None:
        st.stop()

    context, auto_target = detect_context_and_target(df)
    strictly_binary = [c for c in df.columns if df[c].dropna().nunique() == 2]
    if not strictly_binary:
        st.error("No binary target column detected. Please upload a dataset with a two-class target column.")
        st.stop()

    default_idx = strictly_binary.index(auto_target) if auto_target in strictly_binary else 0
    st.sidebar.markdown(f"""
    <div style="font-family:'IBM Plex Mono',monospace; font-size:0.7rem; margin:0.5rem 0;">
        <div style="color:{C_GREEN};">✔ {len(df):,} ROWS LOADED</div>
        <div style="color:{C_TEXT_DIM}; margin-top:0.2rem;">
            CONTEXT: <span style="color:{C_ACCENT};">{context.upper()}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    target_col = st.sidebar.selectbox("TARGET COLUMN:", options=strictly_binary, index=default_idx)
    if st.session_state.get("_last_target") != target_col:
        for k in MODEL_STATE_KEYS:
            st.session_state.pop(k, None)
        st.session_state["_last_target"] = target_col

    # ── Top KPI Dashboard ──────────────────────────────────────────────────
    missing_pct = df.isnull().sum().sum() / (df.shape[0] * df.shape[1]) * 100
    vc = df[target_col].value_counts()
    class_ratio = f"{vc.iloc[0] / len(df) * 100:.0f}% / {vc.iloc[1] / len(df) * 100:.0f}%" if len(vc) >= 2 else "N/A"
    is_skewed_target = (vc.max() / vc.min() > 3) if len(vc) >= 2 else False

    kpi_row_1 = (
        kpi_card("TOTAL RECORDS", f"{len(df):,}", f"{df.shape[1]} columns", "")
        + kpi_card("FEATURES", str(df.shape[1] - 1), "excluding target", "kpi-green")
        + kpi_card("MISSING VALUES", f"{df.isnull().sum().sum():,}", f"{missing_pct:.1f}% of cells", "kpi-amber" if missing_pct > 0 else "kpi-green")
        + kpi_card("CLASS BALANCE", class_ratio, f"target: {target_col}", "kpi-amber" if is_skewed_target else "")
    )
    st.markdown(f'<div class="kpi-grid">{kpi_row_1}</div>', unsafe_allow_html=True)

    if "results" in st.session_state:
        results   = st.session_state["results"]
        best_name = st.session_state["best_name"]
        best_auc, best_f1, best_acc = results[best_name]["auc"], results[best_name]["f1"], results[best_name]["accuracy"]
        kpi_row_2 = (
            kpi_card("BEST MODEL", best_name.split()[0].upper(), best_name, "kpi-green")
            + kpi_card("AUC-ROC", f"{best_auc:.3f}", "primary metric", "kpi-green" if best_auc >= 0.85 else "kpi-amber")
            + kpi_card("F1 MACRO", f"{best_f1:.3f}", "macro averaged", "kpi-green" if best_f1 >= 0.80 else "kpi-amber")
            + kpi_card("ACCURACY", f"{best_acc:.3f}", "test split", "")
        )
        st.markdown(f'<div class="kpi-grid">{kpi_row_2}</div>', unsafe_allow_html=True)

    # ── Sidebar Report Exports ─────────────────────────────────────────────
    if "results" in st.session_state:
        pdf_bytes = generate_pdf_report(df, st.session_state["results"], st.session_state["best_name"], target_col, context)
        if pdf_bytes:
            st.sidebar.download_button("📄 EXPORT PDF REPORT", pdf_bytes, "GCC_Risk_Report.pdf", "application/pdf", use_container_width=True)

    st.sidebar.divider()
    excel_buffer = io.BytesIO()
    with pd.ExcelWriter(excel_buffer, engine="xlsxwriter") as writer:
        df.head(10_000).to_excel(writer, sheet_name="Raw Data", index=False)
        df.describe().to_excel(writer, sheet_name="Statistics")
        if "results" in st.session_state:
            pd.DataFrame([
                {"Model": n, "Accuracy": r["accuracy"], "F1": r["f1"], "AUC": r["auc"]}
                for n, r in st.session_state["results"].items()
            ]).to_excel(writer, sheet_name="Model Results", index=False)
    excel_buffer.seek(0)
    st.sidebar.download_button("📊 EXPORT EXCEL REPORT", excel_buffer, "GCC_Risk_Report.xlsx", use_container_width=True)

    # ── Application Tabs ───────────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
        "📊  DATA INSPECTOR", "⚠  RISK SCANNER", "🤖  MODEL ARENA",
        "🔮  LIVE PREDICTOR", "🧠  SHAP EXPLAINER", "📘  GUIDE", "💬  CHAT WITH DATA",
    ])

    # ════════════════════════════════════════════════════════════════════════
    # TAB 1 — DATA INSPECTOR
    # ════════════════════════════════════════════════════════════════════════
    with tab1:
        section_header("◈", "DEEP DATA INSPECTOR")
        total_cells = df.shape[0] * df.shape[1]
        view_mode = st.radio("VIEW MODE:", ["FULL DATA", "MISSING ROWS ONLY"], horizontal=True)

        if total_cells > 200_000:
            st.warning("Large dataset detected — cell highlighting disabled to maintain UI responsiveness.")
            view_df = df if view_mode == "FULL DATA" else df[df.isnull().any(axis=1)]
            if view_df.empty:
                st.success("✔ NO MISSING VALUES DETECTED")
            else:
                st.dataframe(view_df, use_container_width=True, height=380)
        elif view_mode == "FULL DATA":
            st.dataframe(df.style.highlight_null(color="#ff336633"), use_container_width=True, height=380)
        else:
            missing = df[df.isnull().any(axis=1)]
            if not missing.empty:
                st.dataframe(missing.style.highlight_null(color="#ff3366"), use_container_width=True)
            else:
                st.success("✔ NO MISSING VALUES DETECTED")

        c1, c2 = st.columns([1, 1])
        with c1:
            section_header("◈", "DESCRIPTIVE STATISTICS")
            st.dataframe(df.describe().T.style.format("{:.4f}", na_rep="—"), use_container_width=True)
        with c2:
            section_header("◈", "COLUMN DISTRIBUTION")
            col_viz = st.selectbox("SELECT COLUMN:", df.columns[:30], key="dist_col")
            is_num  = pd.api.types.is_numeric_dtype(df[col_viz])
            data_s  = df[col_viz].sample(5000, random_state=42) if len(df) > 5000 else df[col_viz]
            try:
                render_fig(plot_distribution(data_s, col_viz, is_num))
            except Exception as exc:
                st.error(f"Unable to plot '{col_viz}': {exc}")

        section_header("◈", "TARGET CLASS DISTRIBUTION")
        fig_tgt, ax_tgt = terminal_fig((7, 2.5))
        bar_cols = [C_GREEN, C_RED][: len(vc)]
        bars = ax_tgt.bar(vc.index.astype(str), vc.values, color=bar_cols, edgecolor="none", width=0.4)
        for bar, val, col in zip(bars, vc.values, bar_cols):
            ax_tgt.fill_between([bar.get_x(), bar.get_x() + bar.get_width()], [0, 0], [val * 0.85, val * 0.85], alpha=0.2, color=col)
            ax_tgt.text(
                bar.get_x() + bar.get_width() / 2, val + vc.max() * 0.02,
                f"{val:,}\n({val / len(df) * 100:.1f}%)", ha="center", color=col, fontsize=8, fontfamily="monospace",
            )
        ax_tgt.set_xlabel("CLASS", color=C_TEXT_DIM, fontsize=7.5)
        ax_tgt.set_ylabel("COUNT", color=C_TEXT_DIM, fontsize=7.5)
        ax_tgt.set_title(f"TARGET: {target_col.upper()}", color=C_ACCENT, fontsize=8, fontfamily="monospace", fontweight="bold")
        plt.tight_layout(pad=1.0)
        render_fig(fig_tgt)

    # ════════════════════════════════════════════════════════════════════════
    # TAB 2 — RISK SCANNER
    # ════════════════════════════════════════════════════════════════════════
    with tab2:
        section_header("◈", "AUTOMATED RISK SCANNER — IQR OUTLIER DETECTION")
        st.markdown(
            f'<div style="font-family:\'IBM Plex Mono\',monospace; font-size:0.7rem; color:{C_TEXT_DIM}; margin-bottom:0.8rem;">'
            f"METHOD: Interquartile Range (Q1 - 1.5xIQR, Q3 + 1.5xIQR) · Neon red markers indicate detected outliers"
            f"</div>",
            unsafe_allow_html=True,
        )

        num_scan = [c for c in df.select_dtypes(include="number").columns if c != target_col][:15]
        total_outliers = 0
        risk_summary = []

        for col in num_scan:
            q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            iqr = q3 - q1
            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            count = int(((df[col] < lo) | (df[col] > hi)).sum())
            pct   = count / len(df) * 100
            total_outliers += count
            risk_summary.append({"Feature": col.upper(), "Outliers": count, "Pct": pct, "Lo": lo, "Hi": hi})

            icon  = "⚠" if count else "✔"
            label = f"{icon}  {col.upper()} — {count:,} outliers ({pct:.1f}%)" if count else f"{icon}  {col.upper()} — STABLE"
            with st.expander(label, expanded=(0 < count < 500)):
                cc1, cc2 = st.columns([1, 2])
                with cc1:
                    if count:
                        st.markdown(f'<div style="font-family:\'IBM Plex Mono\',monospace; font-size:0.74rem; color:{C_RED}; font-weight:700;">RISK DETECTED</div>', unsafe_allow_html=True)
                        st.metric("OUTLIERS", f"{count:,}", delta=f"+{pct:.1f}% of rows", delta_color="inverse")
                        st.markdown(f'<div style="font-family:\'IBM Plex Mono\',monospace; font-size:0.68rem; color:{C_TEXT_DIM}; margin-top:0.3rem;">BOUNDS: [{lo:.2f}, {hi:.2f}]</div>', unsafe_allow_html=True)
                    else:
                        st.markdown(f'<div style="font-family:\'IBM Plex Mono\',monospace; font-size:0.74rem; color:{C_GREEN}; font-weight:700;">STABLE</div>', unsafe_allow_html=True)
                        st.metric("OUTLIERS", 0)
                with cc2:
                    fig_b, ax_b = terminal_fig((6, 1.9))
                    plot_d = df[col].sample(5000, random_state=42) if len(df) > 5000 else df[col]
                    ax_b.boxplot(
                        plot_d.dropna(),
                        vert=False,
                        patch_artist=True,
                        flierprops=dict(
                            marker="o",
                            markerfacecolor=C_RED,
                            markeredgecolor="#ff99b3",
                            markersize=4.5,
                            alpha=0.9,
                            linestyle="none",
                        ),
                        medianprops=dict(color=C_ACCENT, lw=2.2),
                        boxprops=dict(
                            facecolor=C_RED + "44" if count else C_GREEN + "33",
                            edgecolor=C_RED if count else C_GREEN,
                            linewidth=1.5,
                        ),
                        whiskerprops=dict(color=C_TEXT_DIM, linewidth=1.3),
                        capprops=dict(color=C_TEXT_DIM, linewidth=1.3),
                    )
                    plt.tight_layout(pad=0.5)
                    render_fig(fig_b)

        section_header("◈", f"SCAN SUMMARY — {total_outliers:,} TOTAL OUTLIER RECORDS")
        if risk_summary:
            rdf = pd.DataFrame(risk_summary)
            rdf["STATUS"] = rdf["Outliers"].apply(lambda x: "⚠ RISK" if x > 0 else "✔ STABLE")
            st.dataframe(
                rdf.rename(columns={"Feature": "FEATURE", "Outliers": "OUTLIERS", "Pct": "PCT %", "Lo": "IQR LOW", "Hi": "IQR HIGH"})
                .style.format({"PCT %": "{:.2f}", "IQR LOW": "{:.2f}", "IQR HIGH": "{:.2f}"}),
                use_container_width=True, hide_index=True,
            )
        else:
            st.info("No numeric feature columns available for IQR outlier scanning.")

    # ════════════════════════════════════════════════════════════════════════
    # TAB 3 — MODEL ARENA
    # ════════════════════════════════════════════════════════════════════════
    with tab3:
        section_header("◈", "ML MODEL ARENA — ZERO-LEAKAGE TRAINING PIPELINE")

        if st.button("🚀  INITIATE TRAINING SEQUENCE", type="primary", use_container_width=True):
            prog = st.progress(0, "Initializing pipeline...")
            with st.spinner("Preprocessing dataset..."):
                try:
                    X_raw, y, cat_mappings = preprocess_data(df, target_col)
                    if X_raw.shape[1] == 0:
                        raise ValueError("No valid feature columns remain after preprocessing.")
                    prog.progress(10, "Preprocessing complete")
                except Exception as exc:
                    st.error(f"Preprocessing error: {exc}")
                    st.stop()

            try:
                X_train_raw, X_test_raw, y_train, y_test = train_test_split(
                    X_raw, y, test_size=0.2, random_state=42, stratify=y
                )
            except Exception as exc:
                st.error(f"Train/test split failed: {exc}")
                st.stop()

            cc = y_train.value_counts()
            is_imbalanced = len(cc) >= 2 and (cc.max() / cc.min()) > 5

            try:
                results, ohe, imputer, scaler, feat_cols = train_all_models(
                    X_train_raw, X_test_raw, y_train, y_test, prog
                )
            except Exception as exc:
                st.error(f"Training error: {exc}")
                st.stop()

            best_name = max(results, key=lambda k: results[k]["auc"])
            st.session_state.pop("live_pred_result", None)
            st.session_state.pop("shap_result", None)
            st.session_state.update({
                "results": results, "best_model": results[best_name]["model"], "best_name": best_name,
                "X": X_raw, "y": y, "X_train": X_train_raw, "X_test": X_test_raw,
                "y_train": y_train, "y_test": y_test, "features": feat_cols,
                "cat_mappings": cat_mappings, "model_feature_cols": feat_cols,
                "best_ohe": ohe, "best_imputer": imputer, "best_scaler": scaler,
                "train_cat_cols": X_train_raw.select_dtypes(include="object").columns.tolist(),
                "train_num_cols": X_train_raw.select_dtypes(include="number").columns.tolist(),
            })

            if is_imbalanced:
                st.warning(
                    f"Imbalanced target detected (ratio ~ {cc.max() / cc.min():.0f}:1). "
                    "Class weighting enabled; prioritize AUC-ROC and Macro F1 over Accuracy."
                )
            prog.empty()
            st.success("✔ ALL 3 MODELS TRAINED SUCCESSFULLY")
            st.rerun()

        if "results" in st.session_state:
            results, y_test, features, best_name = (
                st.session_state["results"], st.session_state["y_test"],
                st.session_state["features"], st.session_state["best_name"],
            )

            section_header("◈", f"MODEL LEADERBOARD — WINNER: {best_name.upper()}")
            for rank, (name, r) in enumerate(sorted(results.items(), key=lambda x: x[1]["auc"], reverse=True), 1):
                winner_class = "winner" if name == best_name else ""
                trophy = "🏆" if name == best_name else f"#{rank}"
                st.markdown(f"""
                <div class="leaderboard-row {winner_class}">
                    <span class="lb-rank">{trophy}</span>
                    <span class="lb-name">{name.upper()}</span>
                    <span style="color:{C_TEXT_DIM}; font-size:0.7rem; flex:1;">
                        ACC {r['accuracy']:.3f} &nbsp;·&nbsp; F1 {r['f1']:.3f} &nbsp;·&nbsp;
                        CV {r['cv_auc_mean']:.3f}±{r['cv_auc_std']:.3f}
                    </span>
                    <span class="lb-metric">AUC {r['auc']:.3f}</span>
                    {get_badge_html(r['auc'])}
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            c1, c2 = st.columns([1.1, 0.9])
            with c1:
                section_header("◈", "ROC CURVE COMPARISON")
                render_fig(plot_roc_comparison(results, y_test))
            with c2:
                section_header("◈", f"CONFUSION MATRIX — {best_name.upper()}")
                render_fig(plot_confusion_matrix_chart(y_test, results[best_name]["y_pred"], f"BEST MODEL: {best_name.upper()}"))

            section_header("◈", "FEATURE IMPORTANCE")
            fi_fig = plot_feature_importance(results[best_name]["model"], features, best_name)
            if fi_fig is not None:
                render_fig(fi_fig)

            with st.expander("📋  FULL CLASSIFICATION REPORT"):
                report = classification_report(y_test, results[best_name]["y_pred"], output_dict=True)
                st.dataframe(pd.DataFrame(report).T.style.format("{:.3f}", na_rep="—"), use_container_width=True)
        else:
            st.info("Click INITIATE TRAINING SEQUENCE to train and benchmark all three models.")

    # ════════════════════════════════════════════════════════════════════════
    # TAB 4 — LIVE PREDICTOR (PERSISTED IN SESSION STATE)
    # ════════════════════════════════════════════════════════════════════════
    with tab4:
        section_header("◈", "LIVE RISK PREDICTOR — REAL-TIME INFERENCE ENGINE")

        if "best_model" not in st.session_state:
            st.warning("Train models first in the MODEL ARENA tab.")
        else:
            model         = st.session_state["best_model"]
            scaler        = st.session_state["best_scaler"]
            imp_live      = st.session_state["best_imputer"]
            ohe_live      = st.session_state["best_ohe"]
            X_raw         = st.session_state["X"]
            cat_mappings  = st.session_state.get("cat_mappings", {})
            feat_cols     = st.session_state["model_feature_cols"]
            best_name     = st.session_state["best_name"]
            num_live_cols = st.session_state.get("train_num_cols", [])
            cat_live_cols = st.session_state.get("train_cat_cols", [])

            st.markdown(
                f'<div style="font-family:\'IBM Plex Mono\',monospace; font-size:0.72rem; color:{C_TEXT_DIM}; margin-bottom:0.8rem;">'
                f'ACTIVE MODEL: <span style="color:{C_ACCENT}; font-weight:700;">{best_name.upper()}</span>'
                f" &nbsp;·&nbsp; Configure feature inputs below and click EXECUTE PREDICTION"
                f"</div>",
                unsafe_allow_html=True,
            )

            raw_input: dict = {}
            ui_cols = st.columns(3)
            idx = 0

            for orig_col in cat_live_cols:
                with ui_cols[idx % 3]:
                    raw_input[orig_col] = st.selectbox(
                        orig_col.replace("_", " ").upper(),
                        options=cat_mappings.get(orig_col, ["MISSING"]),
                        key=f"raw_{orig_col}",
                    )
                idx += 1

            for feat in num_live_cols:
                if feat not in X_raw.columns:
                    continue
                with ui_cols[idx % 3]:
                    series = X_raw[feat].dropna()
                    min_v = float(series.min()) if not series.empty else 0.0
                    max_v = float(series.max()) if not series.empty else 1.0
                    med_v = float(series.median()) if not series.empty else 0.0
                    label = feat.replace("_", " ").upper()

                    if min_v == max_v:
                        raw_input[feat] = st.number_input(label, value=med_v, key=f"num_{feat}")
                    elif series.nunique() <= 10 and pd.api.types.is_integer_dtype(X_raw[feat]):
                        raw_input[feat] = st.selectbox(label, sorted(series.unique().tolist()), key=f"num_{feat}")
                    else:
                        raw_input[feat] = st.slider(label, min_value=min_v, max_value=max_v, value=med_v, key=f"num_{feat}")
                idx += 1

            if st.button("⚡  EXECUTE PREDICTION", type="primary", use_container_width=True):
                raw_row_df = pd.DataFrame([raw_input])
                combined = make_processed(raw_row_df, ohe_live, imp_live, cat_live_cols, num_live_cols)
                for col in feat_cols:
                    if col not in combined.columns:
                        combined[col] = 0.0
                combined = combined[feat_cols]

                model_input = (
                    scale_numeric_columns(combined, scaler, num_live_cols)
                    if best_name == "Logistic Regression"
                    else combined
                )
                pred = int(model.predict(model_input)[0])
                pred_prob = model.predict_proba(model_input)[0]

                st.session_state["live_pred_result"] = {
                    "pred": pred,
                    "pred_prob": pred_prob,
                    "confidence": float(np.max(pred_prob)) * 100,
                    "risk_prob": float(pred_prob[1]) if len(pred_prob) > 1 else float(pred_prob[0]),
                    "model_input": model_input,
                }

            if "live_pred_result" in st.session_state:
                lp = st.session_state["live_pred_result"]
                if lp["pred"] == 1:
                    st.markdown(f"""
                    <div class="pred-terminal pred-danger">
                        🚨 &nbsp; HIGH RISK DETECTED &nbsp; · &nbsp; {lp['confidence']:.1f}% CONFIDENCE
                        <div class="conf-bar" style="width:{lp['confidence']}%;"></div>
                    </div>""", unsafe_allow_html=True)
                    st.error("ACTION REQUIRED: High-risk profile identified. Immediate review recommended.")
                else:
                    st.markdown(f"""
                    <div class="pred-terminal pred-safe">
                        ✔ &nbsp; LOW RISK — WITHIN SAFE PARAMETERS &nbsp; · &nbsp; {lp['confidence']:.1f}% CONFIDENCE
                        <div class="conf-bar" style="width:{lp['confidence']}%;"></div>
                    </div>""", unsafe_allow_html=True)
                    st.success("ALL CLEAR: Profile falls within acceptable risk thresholds.")

                g1, g2 = st.columns([1, 1.2])
                with g1:
                    section_header("◈", "RISK GAUGE")
                    st.markdown('<div class="gauge-wrap">', unsafe_allow_html=True)
                    render_fig(plot_risk_gauge(lp["risk_prob"]))
                    st.markdown("</div>", unsafe_allow_html=True)
                with g2:
                    section_header("◈", "CLASS PROBABILITY")
                    render_fig(plot_prob_bars(lp["pred_prob"]))

                with st.expander("🔍  ENCODED INPUT SENT TO MODEL"):
                    st.dataframe(lp["model_input"], use_container_width=True)
                    st.markdown(
                        f'<div style="font-family:\'IBM Plex Mono\',monospace; font-size:0.68rem; color:{C_TEXT_DIM};">'
                        f"Transformed using the fitted training-time imputer, encoder, and numeric scaler."
                        f"</div>",
                        unsafe_allow_html=True,
                    )

    # ════════════════════════════════════════════════════════════════════════
    # TAB 5 — SHAP EXPLAINER (PERSISTED IN SESSION STATE)
    # ════════════════════════════════════════════════════════════════════════
    with tab5:
        section_header("◈", "SHAP EXPLAINABILITY ENGINE")
        st.markdown(
            f'<div style="font-family:\'IBM Plex Mono\',monospace; font-size:0.7rem; color:{C_TEXT_DIM}; margin-bottom:0.8rem;">'
            f"SHapley Additive exPlanations — global and local feature attribution"
            f"</div>",
            unsafe_allow_html=True,
        )

        if "best_model" not in st.session_state:
            st.warning("Train models first in the MODEL ARENA tab.")
        else:
            model     = st.session_state["best_model"]
            X_test_r  = st.session_state["X_test"]
            X_train_r = st.session_state["X_train"]
            best_name = st.session_state["best_name"]
            ohe_s     = st.session_state["best_ohe"]
            imp_s     = st.session_state["best_imputer"]
            sc_s      = st.session_state["best_scaler"]
            cat_s     = st.session_state.get("train_cat_cols", [])
            num_s     = st.session_state.get("train_num_cols", [])

            max_samples = min(500, len(X_test_r))
            min_samples = min(50, max_samples)
            default_samples = min(100, max_samples)
            n_samples = (
                st.slider("SAMPLE SIZE FOR SHAP:", min_samples, max_samples, default_samples)
                if max_samples > min_samples
                else max_samples
            )

            if st.button("⚡  COMPUTE SHAP VALUES", type="primary", use_container_width=True):
                with st.spinner("Computing SHAP values..."):
                    try:
                        X_proc_test  = make_processed(X_test_r.iloc[:n_samples], ohe_s, imp_s, cat_s, num_s)
                        X_proc_train = make_processed(X_train_r, ohe_s, imp_s, cat_s, num_s)

                        if best_name in ("Random Forest", "XGBoost"):
                            explainer = shap.TreeExplainer(model)
                            shap_vals = explainer.shap_values(X_proc_test)
                            if isinstance(shap_vals, list):
                                sv = shap_vals[1]
                            elif isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
                                sv = shap_vals[:, :, 1]
                            else:
                                sv = shap_vals

                            exp_val = explainer.expected_value
                            base_val = (
                                float(np.ravel(exp_val)[1])
                                if isinstance(exp_val, (list, np.ndarray)) and len(np.ravel(exp_val)) > 1
                                else float(np.ravel(exp_val)[0])
                            )
                            shap_display_df = X_proc_test
                        else:
                            X_sc_test  = scale_numeric_columns(X_proc_test, sc_s, num_s)
                            X_sc_train = scale_numeric_columns(X_proc_train, sc_s, num_s)
                            explainer  = shap.LinearExplainer(model, X_sc_train)
                            sv         = explainer.shap_values(X_sc_test)
                            base_val   = float(np.ravel(explainer.expected_value)[0])
                            shap_display_df = X_sc_test

                        st.session_state["shap_result"] = {
                            "sv": sv,
                            "base_val": base_val,
                            "display_df": shap_display_df,
                            "best_name": best_name,
                        }
                    except Exception as exc:
                        st.error(f"SHAP computation error: {exc}")

            if "shap_result" in st.session_state:
                sr = st.session_state["shap_result"]
                sv, base_val, shap_display_df, shap_model_name = (
                    sr["sv"], sr["base_val"], sr["display_df"], sr["best_name"],
                )

                section_header("◈", "GLOBAL FEATURE IMPACT")
                plt.figure(figsize=(8, 5))
                shap.summary_plot(sv, shap_display_df, plot_type="bar", show=False)
                fig_sum = style_shap_fig(plt.gcf())
                plt.tight_layout()
                render_fig(fig_sum)

                if shap_model_name in ("Random Forest", "XGBoost"):
                    section_header("◈", "BEESWARM — DIRECTION OF IMPACT")
                    plt.figure(figsize=(8, 5))
                    shap.summary_plot(sv, shap_display_df, show=False)
                    fig_bw = style_shap_fig(plt.gcf())
                    plt.tight_layout()
                    render_fig(fig_bw)

                section_header("◈", "WATERFALL — SINGLE PREDICTION BREAKDOWN (ROW 0)")
                try:
                    exp = shap.Explanation(
                        values=sv[0],
                        base_values=base_val,
                        data=shap_display_df.iloc[0].values,
                        feature_names=shap_display_df.columns.tolist(),
                    )
                    plt.figure(figsize=(8, 4.5))
                    shap.plots.waterfall(exp, show=False)
                    fig_wf = style_shap_fig(plt.gcf())
                    plt.tight_layout()
                    render_fig(fig_wf)
                except Exception as exc:
                    st.warning(f"Waterfall plot skipped: {exc}")

                st.success("✔ SHAP ANALYSIS COMPLETE")
                st.markdown(
                    f'<div style="font-family:\'IBM Plex Mono\',monospace; font-size:0.72rem; color:{C_TEXT_DIM}; margin-top:0.5rem;">'
                    f'<span style="color:{C_RED};">●</span> Red pushes prediction toward HIGH RISK &nbsp;·&nbsp; '
                    f'<span style="color:{C_ACCENT};">●</span> Blue pushes toward LOW RISK'
                    f"</div>",
                    unsafe_allow_html=True,
                )

    # ════════════════════════════════════════════════════════════════════════
    # TAB 6 — GUIDE & ARCHITECTURE
    # ════════════════════════════════════════════════════════════════════════
    with tab6:
        section_header("◈", "SYSTEM GUIDE & DOCUMENTATION")

        guides = {
            "Credit Card Fraud": "FRAUD DETECTION ENGINE — Identifies abnormal transaction patterns using ML anomaly scoring.",
            "Customer Churn":    "CHURN PREDICTION MODULE — Quantifies customer defection probability for proactive retention.",
            "Loan Risk":         "CREDIT RISK ANALYSER — Estimates default probability using borrower profile features.",
            "General Finance":   "GENERAL RISK TERMINAL — Flexible binary risk scoring for any structured financial dataset.",
        }
        st.markdown(f"""
        <div class="kpi-card" style="margin-bottom:0.8rem;">
            <div class="kpi-label">ACTIVE MODULE</div>
            <div class="kpi-value" style="font-size:1rem;">{context.upper()}</div>
            <div class="kpi-sub" style="margin-top:0.4rem;">{guides.get(context, guides["General Finance"])}</div>
        </div>
        """, unsafe_allow_html=True)

        with st.expander("🤖  ML MODEL ENGINES"):
            st.markdown("""
            | MODEL | MECHANISM | BEST FOR |
            |---|---|---|
            | **Logistic Regression** | Linear log-odds scoring | Fast, transparent baseline |
            | **Random Forest** | Bagged ensemble of decision trees | Nonlinear patterns, noise resilience |
            | **XGBoost** | Gradient-boosted decision trees | High predictive accuracy on tabular risk data |
            """)

        with st.expander("📊  EVALUATION METRICS"):
            st.markdown("""
            | METRIC | DEFINITION | GUIDANCE |
            |---|---|---|
            | **Accuracy** | Overall proportion of correct predictions | Reliable only on balanced datasets |
            | **F1 Macro** | Unweighted harmonic mean of Precision & Recall across classes | Essential for imbalanced fraud/churn data |
            | **AUC-ROC** | Probability ranking quality (1.0 optimal, 0.5 random) | Primary model selection metric |
            | **5-Fold CV AUC** | Mean cross-validated AUC with standard deviation | Measures generalization stability |
            """)

        with st.expander("🏗️  ARCHITECTURE & ML PIPELINE DESIGN"):
            st.markdown("""
            1. **Zero-Leakage Preprocessing** — `SimpleImputer`, `OneHotEncoder`, and `StandardScaler` are fitted strictly on `X_train` and reused for `X_test`, live inference, and SHAP.
            2. **Selective Numeric Scaling** — `StandardScaler` transforms only numeric columns, preserving binary one-hot encoded indicators.
            3. **Boundary-Aware ID Filtering** — Identifier and name columns are detected via regex boundaries to avoid dropping legitimate financial features (e.g., `paid`, `valid`, `dividend`).
            4. **Missing Category Handling** — Null categorical values are explicitly encoded as `"MISSING"` prior to one-hot encoding.
            5. **Class Imbalance Mitigation** — Uses `class_weight="balanced"` for Logistic Regression / Random Forest and clamped `scale_pos_weight` for XGBoost.
            6. **Robust Outlier Diagnostics** — Uses Interquartile Range (IQR) bounds rather than Gaussian standard deviations for skewed financial metrics.
            7. **Persistent Interactive State** — Live predictions and SHAP attributions persist across tab switches and reset automatically on dataset, target, or model updates.
            8. **Explainability & Reporting** — Integrates SHAP global/local attributions alongside automated PDF (`reportlab`) and Excel (`xlsxwriter`) exports.
            """)

    # ════════════════════════════════════════════════════════════════════════
    # TAB 7 — CHAT WITH YOUR DATA
    # ════════════════════════════════════════════════════════════════════════
    with tab7:
        section_header("◈", "CHAT WITH YOUR DATA — GEMINI ANALYST")
        st.markdown(
            f'<div style="font-family:\'IBM Plex Mono\',monospace; font-size:0.7rem; color:{C_TEXT_DIM}; margin-bottom:1rem;">'
            f"Query dataset statistics, risk patterns, and model metrics via Gemini AI."
            f"</div>",
            unsafe_allow_html=True,
        )

        if "chat_history" not in st.session_state:
            st.session_state["chat_history"] = []

        data_ctx = build_data_context(df, target_col, context, st.session_state.get("results"))

        st.markdown(
            f'<div style="font-family:\'IBM Plex Mono\',monospace; font-size:0.68rem; color:{C_TEXT_DIM}; margin-bottom:0.4rem; letter-spacing:0.1em;">'
            f"SUGGESTED QUERIES:"
            f"</div>",
            unsafe_allow_html=True,
        )

        dynamic_suggestions = {
            "Customer Churn": [
                "Summarize the key churn drivers.",
                "How balanced is the target class?",
                "Highlight major numeric distributions.",
                "Explain the top ML model results.",
            ],
            "Credit Card Fraud": [
                "Summarize the fraud class distribution.",
                "Which numeric features vary the most?",
                "Are there signs of severe class imbalance?",
                "Explain the top ML model results.",
            ],
            "Loan Risk": [
                "Summarize borrower risk statistics.",
                "How skewed is the default target?",
                "Highlight key numeric feature ranges.",
                "Explain the top ML model results.",
            ],
            "General Finance": [
                "Summarize key dataset insights.",
                "How balanced is the target column?",
                "Highlight notable numeric distributions.",
                "Explain the top ML model results.",
            ],
        }

        sugg_list = dynamic_suggestions.get(context, dynamic_suggestions["General Finance"])
        for i, (col, q) in enumerate(zip(st.columns(len(sugg_list)), sugg_list)):
            with col:
                if st.button(q, key=f"sugg_{i}", use_container_width=True):
                    st.session_state["chat_pending"] = q

        st.markdown("<br>", unsafe_allow_html=True)

        for msg in st.session_state["chat_history"]:
            if msg["role"] == "user":
                st.markdown(f"""
                <div style="display:flex; justify-content:flex-end; margin-bottom:0.6rem;">
                    <div style="background:{C_CARD}; border:1px solid {C_ACCENT}55; border-radius:8px 8px 2px 8px;
                                padding:0.6rem 0.9rem; max-width:75%; font-family:'IBM Plex Mono',monospace;
                                font-size:0.78rem; color:{C_ACCENT};">
                        <span style="color:{C_TEXT_DIM}; font-size:0.62rem;">YOU</span><br>{msg["content"]}
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                formatted = msg["content"].replace("\n", "<br>")
                st.markdown(f"""
                <div style="display:flex; justify-content:flex-start; margin-bottom:0.6rem;">
                    <div style="background:{C_SURFACE}; border:1px solid {C_BORDER}; border-left:3px solid {C_GREEN};
                                border-radius:8px 8px 8px 2px; padding:0.6rem 0.9rem; max-width:85%;
                                font-family:'IBM Plex Sans',sans-serif; font-size:0.82rem; color:{C_TEXT}; line-height:1.6;">
                        <span style="font-family:'IBM Plex Mono',monospace; color:{C_GREEN}; font-size:0.64rem; font-weight:700;">
                            ◈ RISK-AI TERMINAL
                        </span><br>{formatted}
                    </div>
                </div>
                """, unsafe_allow_html=True)

        def handle_chat_submit():
            if st.session_state.user_chat_input.strip():
                st.session_state.chat_pending = st.session_state.user_chat_input.strip()
                st.session_state.user_chat_input = ""

        st.markdown("<br>", unsafe_allow_html=True)
        inp_col, btn_col = st.columns([5, 1])
        with inp_col:
            st.text_input(
                "ASK YOUR QUESTION:",
                key="user_chat_input",
                on_change=handle_chat_submit,
                placeholder="e.g., What is the class distribution and best model AUC?",
                label_visibility="collapsed",
            )
        with btn_col:
            st.button("SEND ⚡", type="primary", on_click=handle_chat_submit, use_container_width=True)

        if st.session_state.get("chat_pending"):
            pending_q = st.session_state.pop("chat_pending")
            st.session_state["chat_history"].append({"role": "user", "content": pending_q})
            with st.spinner("Analyzing dataset context..."):
                reply = ask_data_assistant(pending_q, data_ctx, st.session_state["chat_history"][:-1])
            st.session_state["chat_history"].append({"role": "assistant", "content": reply})
            st.rerun()

        if st.session_state["chat_history"]:
            if st.button("🗑 CLEAR CONVERSATION", use_container_width=False):
                st.session_state["chat_history"] = []
                st.rerun()
        else:
            st.markdown(f"""
            <div style="text-align:center; padding:2rem; border:1px dashed {C_BORDER}; border-radius:8px;
                        font-family:'IBM Plex Mono',monospace; color:{C_TEXT_DIM};">
                <div style="font-size:2rem; margin-bottom:0.5rem;">💬</div>
                <div style="font-size:0.78rem; color:{C_ACCENT}; margin-bottom:0.3rem;">LLM ENGINE READY</div>
                <div style="font-size:0.68rem; line-height:1.8;">
                    Dataset context loaded. Ask a question above or pick a suggested query.
                </div>
            </div>
            """, unsafe_allow_html=True)

else:
    st.markdown(f"""
    <div class="onboarding-box">
        <div style="font-size:2.2rem; margin-bottom:0.6rem;">📡</div>
        <div style="font-size:1rem; font-weight:700; color:{C_ACCENT}; letter-spacing:0.12em;">
            AWAITING DATASET INGESTION
        </div>
        <div style="font-size:0.76rem; color:{C_TEXT}; max-width:640px; margin:0.8rem auto 1.2rem auto; line-height:1.8;">
            Upload any structured CSV dataset with a binary target column from the left control panel to launch
            automated IQR anomaly detection, zero-leakage ML benchmarking (XGBoost, Random Forest, Logistic Regression),
            real-time risk scoring, SHAP explainability, and Gemini-powered Q&amp;A.
        </div>
        <div style="display:flex; justify-content:center; gap:0.8rem; flex-wrap:wrap; font-size:0.68rem; color:{C_GREEN};">
            <span style="border:1px solid {C_BORDER}; padding:4px 10px; border-radius:3px;">CREDIT CARD FRAUD</span>
            <span style="border:1px solid {C_BORDER}; padding:4px 10px; border-radius:3px;">CUSTOMER CHURN</span>
            <span style="border:1px solid {C_BORDER}; padding:4px 10px; border-radius:3px;">LOAN DEFAULT RISK</span>
            <span style="border:1px solid {C_BORDER}; padding:4px 10px; border-radius:3px;">GENERAL BINARY RISK</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
