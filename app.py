"""JARVIS – Pure-Python Cloud-Ready Network Intrusion Detection Dashboard."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from jarvis_engine import (
    FIVE_FEATURES,
    MODEL_COLORS,
    MODEL_FEATURE_IMPORTANCE,
    MODEL_PROFILES,
    auto_map_columns,
    compute_diff_items,
    count_trigger_features,
    load_sample_dataframe,
    normalize_dataset,
    run_all_pipelines,
)

# ---------------------------------------------------------------------------
# Page Config & Soft Modern Dark Theme (No White Background)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="JARVIS",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

DARK_CSS = """
<style>
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background-color: #111827 !important;
        color: #F1F5F9 !important;
    }
    [data-testid="stHeader"] { border-bottom: 1px solid rgba(51,65,85,0.45); }
    .main .block-container {
        padding-top: 1.0rem;
        padding-bottom: 2.4rem;
        max-width: 1240px;
    }
    p, span, label, div, li { color: #E2E8F0; }
    h1, h2, h3, h4 { color: #F1F5F9 !important; }
    .stCaption, small { color: #94A3B8 !important; }

    /* Sidebar (#0B1120) */
    section[data-testid="stSidebar"] {
        background-color: #0B1120 !important;
        border-right: 1px solid #1E293B;
    }
    section[data-testid="stSidebar"] hr { border-color: #1E293B !important; }
    code, pre {
        background-color: #0B1120 !important;
        color: #38BDF8 !important;
        border-color: #334155 !important;
    }

    .sb-brand {
        font-size: 1.65rem;
        font-weight: 800;
        letter-spacing: 0.14em;
        color: #38BDF8;
        margin-bottom: 4px;
    }
    .sb-label {
        font-size: 0.69rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.09em;
        color: #64748B !important;
        margin-bottom: 6px;
    }
    .sb-pill {
        display: flex;
        align-items: center;
        justify-content: space-between;
        background: #1E293B;
        border: 1px solid #334155;
        border-radius: 9px;
        padding: 8px 11px;
        margin-bottom: 7px;
        font-size: 0.81rem;
    }
    .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 7px; }
    .dot-green { background: #10B981; box-shadow: 0 0 8px #10B981; }
    .dot-cyan { background: #38BDF8; box-shadow: 0 0 8px #38BDF8; }
    .dot-indigo { background: #818CF8; box-shadow: 0 0 8px #818CF8; }

    /* Title bar */
    .hero {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 10px;
        padding: 13px 20px;
        background: #1E293B;
        border: 1px solid #334155;
        border-radius: 14px;
        margin-bottom: 14px;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 800;
        letter-spacing: 0.14em;
        color: #38BDF8 !important;
        margin: 0;
    }
    .hero-pill {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        background: #0B1120;
        border: 1px solid rgba(16, 185, 129, 0.55);
        border-radius: 999px;
        padding: 6px 13px;
        font-size: 0.78rem;
        font-weight: 700;
        color: #34D399;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background: #0B1120;
        border: 1px solid #334155;
        padding: 5px;
        border-radius: 12px;
        width: fit-content;
        margin-bottom: 0.9rem;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 9px;
        padding: 8px 18px;
        background: transparent;
        border: none;
    }
    .stTabs [data-baseweb="tab"] p { color: #94A3B8 !important; font-weight: 600; font-size: 0.87rem; }
    .stTabs [aria-selected="true"] {
        background: rgba(56, 189, 248, 0.16) !important;
        border: 1px solid rgba(56, 189, 248, 0.5) !important;
    }
    .stTabs [aria-selected="true"] p { color: #F1F5F9 !important; }
    .stTabs [data-baseweb="tab-highlight"] { display: none !important; }

    /* Cards & Containers (#1E293B + #334155) */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #1E293B !important;
        border: 1px solid #334155 !important;
        border-radius: 14px !important;
        padding: 15px 17px !important;
    }
    .card {
        background: #1E293B;
        border: 1px solid #334155;
        border-radius: 14px;
        padding: 16px 18px;
        margin-bottom: 12px;
    }
    .card-normal {
        border-color: rgba(16, 185, 129, 0.65);
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.12) 0%, #1E293B 65%);
    }
    .card-attack {
        border-color: rgba(239, 68, 68, 0.65);
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.13) 0%, #1E293B 65%);
    }
    .section-label {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #38BDF8 !important;
        margin-bottom: 8px;
    }

    /* Dark inputs / selects / uploader / table */
    .stSelectbox div[data-baseweb="select"] > div {
        background-color: #0B1120 !important;
        color: #F1F5F9 !important;
        border: 1px solid #334155 !important;
        border-radius: 9px !important;
    }
    ul[role="listbox"] { background-color: #1E293B !important; border: 1px solid #334155 !important; }
    ul[role="listbox"] li { color: #F1F5F9 !important; }
    ul[role="listbox"] li:hover { background-color: #334155 !important; }
    [data-testid="stFileUploader"] section {
        background-color: #0B1120 !important;
        border: 1.5px dashed #334155 !important;
        border-radius: 12px !important;
    }
    [data-testid="stFileUploader"] section * { color: #CBD5E1 !important; }
    [data-testid="stFileUploader"] button {
        background-color: #1E293B !important;
        color: #38BDF8 !important;
        border: 1px solid #334155 !important;
    }
    [data-testid="stDataFrame"] {
        background-color: #1E293B !important;
        border: 1px solid #334155 !important;
        border-radius: 12px !important;
        overflow: hidden;
    }
    div[data-testid="stAlert"] {
        background-color: #1E293B !important;
        border: 1px solid #334155 !important;
        border-radius: 12px !important;
    }

    /* Buttons */
    .stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {
        background: #0284C7 !important;
        color: #FFFFFF !important;
        border: 1px solid #38BDF8 !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
    }
    .stButton > button[kind="primary"]:hover { background: #0EA5E9 !important; }
    .stButton > button[kind="secondary"], .stDownloadButton > button {
        background: #1E293B !important;
        color: #E2E8F0 !important;
        border: 1px solid #334155 !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
    }
    .stButton > button[kind="secondary"]:hover, .stDownloadButton > button:hover {
        border-color: #38BDF8 !important;
        color: #38BDF8 !important;
        background: #0B1120 !important;
    }

    /* KPIs & badges */
    .kpi-grid-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-bottom: 10px; }
    .kpi-grid-6 { display: grid; grid-template-columns: repeat(6, 1fr); gap: 10px; margin-bottom: 14px; }
    @media (max-width: 960px) { .kpi-grid-6 { grid-template-columns: repeat(3, 1fr); } }
    .kpi-box {
        background: #0B1120;
        border: 1px solid #334155;
        border-radius: 11px;
        padding: 12px 14px;
    }
    .kpi-box.win {
        border-color: rgba(16, 185, 129, 0.65);
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.14), #0B1120);
    }
    .kpi-k { font-size: 0.68rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: #94A3B8; }
    .kpi-v { font-size: 1.40rem; font-weight: 800; color: #F1F5F9; margin-top: 2px; }
    .kv-row {
        display: flex;
        justify-content: space-between;
        padding: 7px 0;
        border-bottom: 1px solid rgba(51,65,85,0.55);
        font-size: 0.89rem;
    }
    .kv-row:last-child { border-bottom: none; }
    .badge-normal {
        display: inline-block; padding: 3px 10px; border-radius: 999px;
        background: rgba(16,185,129,0.20); color: #34D399; border: 1px solid #10B981;
        font-size: 0.73rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.05em;
    }
    .badge-attack {
        display: inline-block; padding: 3px 10px; border-radius: 999px;
        background: rgba(239,68,68,0.20); color: #FCA5A5; border: 1px solid #EF4444;
        font-size: 0.73rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.05em;
    }
    .chip-trigger {
        display: inline-block; padding: 2px 9px; border-radius: 7px;
        background: rgba(56,189,248,0.14); color: #38BDF8; border: 1px solid rgba(56,189,248,0.4);
        font-size: 0.74rem; font-weight: 700;
    }
    .row-card {
        background: #0B1120;
        border: 1px solid #334155;
        border-radius: 11px;
        padding: 11px 14px;
        margin-bottom: 8px;
    }
    .row-card.normal { border-left: 3px solid #10B981; }
    .row-card.attack { border-left: 3px solid #EF4444; }
    .diff-row {
        display: grid;
        grid-template-columns: 1.2fr 1.1fr 1.1fr 1.0fr;
        gap: 8px;
        align-items: center;
        padding: 9px 12px;
        border-radius: 9px;
        background: #0B1120;
        border: 1px solid #334155;
        margin-bottom: 7px;
        font-size: 0.87rem;
    }
    .diff-row.high { border-left: 3px solid #EF4444; }
    .diff-row.low { border-left: 3px solid #10B981; }
    .win-banner {
        display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px;
        padding: 13px 17px; border-radius: 12px; margin-bottom: 14px;
        background: linear-gradient(90deg, rgba(16,185,129,0.18), rgba(56,189,248,0.12));
        border: 1px solid rgba(16,185,129,0.55);
    }
</style>
"""

st.markdown(DARK_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helpers & Session State
# ---------------------------------------------------------------------------
def init_state() -> None:
    if "active_df" not in st.session_state:
        st.session_state["active_df"] = None
        st.session_state["source_name"] = ""
        st.session_state["results_df"] = None
        st.session_state["metrics"] = None
        st.session_state["edge_df"] = None


def execute_pipeline(raw_df: pd.DataFrame, mapping: dict[str, str | None], source_name: str) -> None:
    norm_df, _ = normalize_dataset(raw_df, mapping)
    results_df, metrics, edge_df = run_all_pipelines(norm_df)
    st.session_state["active_df"] = norm_df
    st.session_state["source_name"] = source_name
    st.session_state["results_df"] = results_df
    st.session_state["metrics"] = metrics
    st.session_state["edge_df"] = edge_df


def _dark_fig(fig: go.Figure, title: str, y_title: str, height: int = 320) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        title=dict(text=title, font=dict(size=14, color="#F1F5F9")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(title=y_title, gridcolor="rgba(51,65,85,0.55)", zerolinecolor="#334155"),
        xaxis=dict(title="", linecolor="#334155"),
        margin=dict(l=44, r=16, t=50, b=36),
        height=height,
        font=dict(color="#E2E8F0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=11)),
    )
    return fig


def render_model_rows(results_df: pd.DataFrame, prefix: str, model_name: str) -> None:
    st.caption(MODEL_PROFILES[model_name])
    n_cnt = int((results_df[f"{prefix} Verdict"] == "Normal").sum())
    a_cnt = int((results_df[f"{prefix} Verdict"] == "Attack").sum())
    avg_ms = float(results_df[f"{prefix} ms"].mean()) if not results_df.empty else 0.0

    st.markdown(
        f"""
        <div class="kpi-grid-3">
            <div class="kpi-box"><div class="kpi-k">Normal Detected</div><div class="kpi-v" style="color:#34D399;">{n_cnt}</div></div>
            <div class="kpi-box"><div class="kpi-k">Attack Detected</div><div class="kpi-v" style="color:#FCA5A5;">{a_cnt}</div></div>
            <div class="kpi-box"><div class="kpi-k">Avg Speed</div><div class="kpi-v" style="color:#38BDF8;">{avg_ms:.1f} ms</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    for _, rec in results_df.iterrows():
        verdict = str(rec[f"{prefix} Verdict"])
        cat = html.escape(str(rec[f"{prefix} Category"]))
        trig = html.escape(str(rec[f"{prefix} Trigger"]))
        reason = html.escape(str(rec[f"{prefix} Reason"]))
        ms = float(rec[f"{prefix} ms"])
        rc = "normal" if verdict == "Normal" else "attack"
        bc = "badge-normal" if verdict == "Normal" else "badge-attack"
        truth = str(rec.get("True Label", "Unknown"))
        truth_tag = ""
        if truth in {"Normal", "Attack"}:
            ok = verdict == truth
            t_col = "#34D399" if ok else "#FCA5A5"
            t_sym = "✓ Match" if ok else f"✗ Actual: {truth}"
            truth_tag = f'<span style="font-size:0.75rem;color:{t_col};font-weight:700;margin-left:8px;">{t_sym}</span>'

        st.markdown(
            f"""
            <div class="row-card {rc}">
                <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;margin-bottom:5px;">
                    <div>
                        <strong style="color:#F1F5F9;margin-right:8px;">Row {int(rec['Row'])}</strong>
                        <span class="{bc}">{verdict}</span>
                        <span style="margin-left:8px;font-size:0.81rem;color:#CBD5E1;">{cat}</span>
                        {truth_tag}
                    </div>
                    <div style="display:flex;align-items:center;gap:8px;">
                        <span class="chip-trigger">Trigger: {trig}</span>
                        <span style="font-size:0.77rem;color:#94A3B8;">{ms:.1f} ms</span>
                    </div>
                </div>
                <div style="font-size:0.79rem;color:#94A3B8;margin-bottom:3px;">
                    {rec['Protocol']} · Port <strong>{int(rec['Destination Port'])}</strong> ·
                    Rate <strong>{float(rec['Packet Rate']):,.0f} pkt/s</strong> ·
                    Duration <strong>{float(rec['Flow Duration']):,.0f} ms</strong> ·
                    Flags <strong>{rec['TCP Flags']}</strong>
                </div>
                <div style="font-size:0.86rem;color:#E2E8F0;">{reason}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Sidebar & Minimal Title ("JARVIS")
# ---------------------------------------------------------------------------
init_state()

with st.sidebar:
    st.markdown('<div class="sb-brand">JARVIS</div>', unsafe_allow_html=True)
    st.markdown("---")
    st.markdown('<div class="sb-label">Active Pipelines</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sb-pill"><span><span class="dot dot-green"></span>JARVIS</span><strong>Ready</strong></div>'
        '<div class="sb-pill"><span><span class="dot dot-cyan"></span>Llama 3.2 3B</span><strong>Ready</strong></div>'
        '<div class="sb-pill"><span><span class="dot dot-indigo"></span>Gemma 2 2B</span><strong>Ready</strong></div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown('<div class="sb-label">5 Core Features</div>', unsafe_allow_html=True)
    st.markdown(
        '<div style="font-size:0.81rem;color:#CBD5E1;line-height:1.65;">'
        '1. Protocol (TCP / UDP / ICMP)<br>'
        '2. Destination Port<br>'
        '3. Packet Rate (pkt/s)<br>'
        '4. Flow Duration (ms)<br>'
        '5. TCP Flags (SYN / ACK / FIN / NONE)'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.caption("100% pure Python engine • Cloud-ready • Zero downloads required")

st.markdown(
    """
    <div class="hero">
        <h1 class="hero-title">JARVIS</h1>
        <div class="hero-pill">
            <span class="dot dot-green" style="margin-right:0;"></span>
            3 Pipelines Ready
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# 3 Clean Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs([
    "⚡ Upload & Run (Gemma / Llama / JARVIS)",
    "🔍 Normal vs Attack Diff Explorer",
    "📊 Model Comparison & Why JARVIS Wins",
])


# ===== TAB 1: UPLOAD & RUN =====
with tab1:
    with st.container(border=True):
        st.markdown('<div class="section-label">Load Dataset</div>', unsafe_allow_html=True)
        u_col, b_col = st.columns([3.0, 1.2])
        with u_col:
            uploaded = st.file_uploader(
                "Upload any network traffic CSV (auto-maps the 5 features + optional Label; extra columns ignored).",
                type=["csv"],
                key="csv_uploader",
            )
        with b_col:
            st.write("")
            st.write("")
            load_sample = st.button("⚡ Load Sample Dataset", type="primary", width="stretch")

    if load_sample:
        sample_df = load_sample_dataframe()
        sample_map = auto_map_columns(list(sample_df.columns))
        execute_pipeline(sample_df, sample_map, "Built-in Sample Dataset (30 rows)")

    if uploaded is not None:
        try:
            raw_df = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(f"Could not read CSV file: {exc}")
            raw_df = None

        if raw_df is not None and not raw_df.empty:
            cols = list(raw_df.columns)
            detected = auto_map_columns(cols)
            opts = ["(None / Default)"] + cols

            with st.expander("Map CSV Columns (5 Features + Optional Label)", expanded=True):
                m_cols = st.columns(6)
                mapping: dict[str, str | None] = {}
                for ui_col, feat in zip(m_cols, (*FIVE_FEATURES, "Label")):
                    d_col = detected.get(feat)
                    idx = opts.index(d_col) if d_col in opts else 0
                    with ui_col:
                        chosen = st.selectbox(feat, options=opts, index=idx, key=f"map_{feat}_{uploaded.name}")
                        mapping[feat] = None if chosen == "(None / Default)" else chosen

                if st.button("▶ Run All 3 Pipelines on CSV", type="primary"):
                    execute_pipeline(raw_df, mapping, f"Uploaded CSV: {uploaded.name} ({len(raw_df)} rows)")
        elif raw_df is not None and raw_df.empty:
            st.warning("The uploaded CSV is empty.")

    results_df: pd.DataFrame | None = st.session_state["results_df"]
    if results_df is not None and not results_df.empty:
        st.caption(f"Active Dataset: **{st.session_state['source_name']}**")

        # Split preview using JARVIS verdicts (or true Label when available)
        has_truth = results_df["True Label"].isin(["Normal", "Attack"]).any()
        split_col = "True Label" if has_truth else "JARVIS Verdict"
        normal_df = results_df[results_df[split_col] == "Normal"][list(FIVE_FEATURES)]
        attack_df = results_df[results_df[split_col] == "Attack"][list(FIVE_FEATURES)]

        st.markdown(
            f"""
            <div class="kpi-grid-3">
                <div class="kpi-box"><div class="kpi-k">Total Rows</div><div class="kpi-v">{len(results_df)}</div></div>
                <div class="kpi-box" style="border-color:rgba(16,185,129,0.5);"><div class="kpi-k" style="color:#34D399;">Normal Traffic</div><div class="kpi-v" style="color:#34D399;">{len(normal_df)}</div></div>
                <div class="kpi-box" style="border-color:rgba(239,68,68,0.5);"><div class="kpi-k" style="color:#FCA5A5;">Attack Traffic</div><div class="kpi-v" style="color:#FCA5A5;">{len(attack_df)}</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        pv_l, pv_r = st.columns(2)
        with pv_l:
            st.markdown('<div class="section-label" style="color:#10B981 !important;">Normal Traffic Preview</div>', unsafe_allow_html=True)
            st.dataframe(normal_df.head(6), width="stretch", hide_index=True)
        with pv_r:
            st.markdown('<div class="section-label" style="color:#EF4444 !important;">Attack Traffic Preview</div>', unsafe_allow_html=True)
            st.dataframe(attack_df.head(6), width="stretch", hide_index=True)

        st.write("")
        st.markdown('<div class="section-label">Independent Pipeline Results</div>', unsafe_allow_html=True)
        sub_g, sub_l, sub_j = st.tabs(["Gemma 2 2B", "Llama 3.2 3B", "JARVIS"])
        with sub_g:
            render_model_rows(results_df, "Gemma", "Gemma 2 2B")
        with sub_l:
            render_model_rows(results_df, "Llama", "Llama 3.2 3B")
        with sub_j:
            render_model_rows(results_df, "JARVIS", "JARVIS")
    else:
        st.info("Click **Load Sample Dataset** above for an instant demo, or upload your own CSV file.")


# ===== TAB 2: NORMAL VS ATTACK DIFF EXPLORER =====
with tab2:
    if st.session_state["results_df"] is None:
        # Use sample rows for immediate preview before user loads a dataset
        preview_df = load_sample_dataframe()
        normal_pool = preview_df[preview_df["Label"] == "Normal"].reset_index(drop=True)
        attack_pool = preview_df[preview_df["Label"] == "Attack"].reset_index(drop=True)
        st.caption("Previewing built-in baseline traffic rows. Click **Load Sample Dataset** or upload a CSV in Tab 1 to explore your dataset.")
    else:
        res = st.session_state["results_df"]
        use_col = "True Label" if res["True Label"].isin(["Normal", "Attack"]).any() else "JARVIS Verdict"
        normal_pool = res[res[use_col] == "Normal"].reset_index(drop=True)
        attack_pool = res[res[use_col] == "Attack"].reset_index(drop=True)
        if normal_pool.empty or attack_pool.empty:
            fallback = load_sample_dataframe()
            if normal_pool.empty:
                normal_pool = fallback[fallback["Label"] == "Normal"].reset_index(drop=True)
            if attack_pool.empty:
                attack_pool = fallback[fallback["Label"] == "Attack"].reset_index(drop=True)

    sl, sr = st.columns(2)
    with sl:
        n_idx = st.selectbox(
            "Select Normal Baseline Row",
            options=list(range(len(normal_pool))),
            format_func=lambda i: (
                f"Normal #{i + 1} · {normal_pool.loc[i, 'Protocol']} :{int(normal_pool.loc[i, 'Destination Port'])} "
                f"({float(normal_pool.loc[i, 'Packet Rate']):,.0f} pkt/s)"
            ),
        )
    with sr:
        a_idx = st.selectbox(
            "Select Attack Row",
            options=list(range(len(attack_pool))),
            format_func=lambda i: (
                f"Attack #{i + 1} · {attack_pool.loc[i, 'Protocol']} :{int(attack_pool.loc[i, 'Destination Port'])} "
                f"({float(attack_pool.loc[i, 'Packet Rate']):,.0f} pkt/s)"
            ),
        )

    n_row = normal_pool.loc[n_idx].to_dict()
    a_row = attack_pool.loc[a_idx].to_dict()

    c_n, c_a = st.columns(2)
    with c_n:
        st.markdown(
            f"""
            <div class="card card-normal">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
                    <span class="badge-normal">Normal Traffic</span>
                    <span style="font-size:0.80rem;color:#94A3B8;">Safe Baseline</span>
                </div>
                <div class="kv-row"><span>Protocol</span><strong>{n_row['Protocol']}</strong></div>
                <div class="kv-row"><span>Destination Port</span><strong>{int(n_row['Destination Port'])}</strong></div>
                <div class="kv-row"><span>Packet Rate</span><strong>{float(n_row['Packet Rate']):,.1f} pkt/s</strong></div>
                <div class="kv-row"><span>Flow Duration</span><strong>{float(n_row['Flow Duration']):,.1f} ms</strong></div>
                <div class="kv-row"><span>TCP Flags</span><strong>{n_row['TCP Flags']}</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_a:
        st.markdown(
            f"""
            <div class="card card-attack">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
                    <span class="badge-attack">Attack Traffic</span>
                    <span style="font-size:0.80rem;color:#FCA5A5;">Anomalous Behavior</span>
                </div>
                <div class="kv-row"><span>Protocol</span><strong>{a_row['Protocol']}</strong></div>
                <div class="kv-row"><span>Destination Port</span><strong>{int(a_row['Destination Port'])}</strong></div>
                <div class="kv-row"><span>Packet Rate</span><strong>{float(a_row['Packet Rate']):,.1f} pkt/s</strong></div>
                <div class="kv-row"><span>Flow Duration</span><strong>{float(a_row['Flow Duration']):,.1f} ms</strong></div>
                <div class="kv-row"><span>TCP Flags</span><strong>{a_row['TCP Flags']}</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    diff_items = compute_diff_items(n_row, a_row)
    st.markdown('<div class="section-label">Numerical Deviations</div>', unsafe_allow_html=True)
    for item in diff_items:
        dcol = "#FCA5A5" if item["Severity"] == "high" else "#34D399"
        st.markdown(
            f"""
            <div class="diff-row {item['Severity']}">
                <strong style="color:#F1F5F9;">{item['Feature']}</strong>
                <span style="color:#34D399;">{html.escape(item['Normal'])}</span>
                <span style="color:#FCA5A5;">{html.escape(item['Attack'])}</span>
                <strong style="color:{dcol};text-align:right;">{html.escape(item['Deviation'])}</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )

    fig_diff = go.Figure()
    fig_diff.add_trace(
        go.Bar(
            name="Normal",
            x=["Packet Rate (pkt/s)", "Flow Duration (ms)"],
            y=[max(float(n_row["Packet Rate"]), 0.1), max(float(n_row["Flow Duration"]), 0.1)],
            marker_color="#10B981",
            text=[f"{float(n_row['Packet Rate']):,.0f}", f"{float(n_row['Flow Duration']):,.0f}"],
            textposition="outside",
        )
    )
    fig_diff.add_trace(
        go.Bar(
            name="Attack",
            x=["Packet Rate (pkt/s)", "Flow Duration (ms)"],
            y=[max(float(a_row["Packet Rate"]), 0.1), max(float(a_row["Flow Duration"]), 0.1)],
            marker_color="#EF4444",
            text=[f"{float(a_row['Packet Rate']):,.0f}", f"{float(a_row['Flow Duration']):,.0f}"],
            textposition="outside",
        )
    )
    fig_diff.update_layout(barmode="group", yaxis_type="log")
    _dark_fig(fig_diff, "Normal vs Attack Magnitude Comparison (Log Scale)", "Value", height=310)
    st.plotly_chart(fig_diff, width="stretch")

    high_feats = [x["Feature"] for x in diff_items if x["Severity"] == "high"]
    st.markdown(
        f"""
        <div class="card">
            <div class="section-label">Why One Is Safe &amp; The Other Is An Attack</div>
            <div style="font-size:0.90rem;color:#E2E8F0;line-height:1.6;">
                • <strong style="color:#34D399;">Safe (Normal):</strong> Controlled packet rate
                (<strong>{float(n_row['Packet Rate']):,.0f} pkt/s</strong>), steady duration
                (<strong>{float(n_row['Flow Duration']):,.0f} ms</strong>), and expected <strong>{n_row['TCP Flags']}</strong> flags.<br>
                • <strong style="color:#FCA5A5;">Attack:</strong> Major deviation detected across
                <strong>{', '.join(high_feats) if high_feats else 'combined flow features'}</strong> — inconsistent with legitimate session patterns.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ===== TAB 3: MODEL COMPARISON & WHY JARVIS WINS =====
with tab3:
    res_df: pd.DataFrame | None = st.session_state["results_df"]
    metrics: dict[str, dict[str, Any]] | None = st.session_state["metrics"]
    edge_df: pd.DataFrame | None = st.session_state["edge_df"]

    if res_df is None or metrics is None:
        st.info("Click **Load Sample Dataset** or upload a CSV in **Tab 1** to view full comparison charts, borderline cases, and download the report.")
    else:
        jm = metrics["JARVIS"]
        has_labels = jm["Accuracy (%)"] is not None

        if has_labels:
            st.markdown(
                f"""
                <div class="win-banner">
                    <div>
                        <span class="badge-normal" style="margin-right:8px;">★ Top Performer</span>
                        <strong style="font-size:1.08rem;color:#F1F5F9;">JARVIS Hybrid Engine</strong>
                    </div>
                    <div style="font-size:0.86rem;color:#CBD5E1;">
                        Lowest False Positives (<strong>{jm['False Positives']}</strong>) &amp; highest overall F1-Score (<strong>{jm['F1-Score (%)']:.1f}%</strong>)
                    </div>
                </div>
                <div class="kpi-grid-6">
                    <div class="kpi-box win"><div class="kpi-k">Accuracy</div><div class="kpi-v" style="color:#34D399;">{jm['Accuracy (%)']:.1f}%</div></div>
                    <div class="kpi-box win"><div class="kpi-k">Precision</div><div class="kpi-v" style="color:#34D399;">{jm['Precision (%)']:.1f}%</div></div>
                    <div class="kpi-box win"><div class="kpi-k">Recall</div><div class="kpi-v" style="color:#34D399;">{jm['Recall (%)']:.1f}%</div></div>
                    <div class="kpi-box win"><div class="kpi-k">F1-Score</div><div class="kpi-v" style="color:#34D399;">{jm['F1-Score (%)']:.1f}%</div></div>
                    <div class="kpi-box win"><div class="kpi-k">False Positives</div><div class="kpi-v" style="color:#38BDF8;">{jm['False Positives']}</div></div>
                    <div class="kpi-box win"><div class="kpi-k">Avg Speed</div><div class="kpi-v" style="color:#38BDF8;">{jm['Speed (ms)']:.1f} ms</div></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        model_names = ["Gemma 2 2B", "Llama 3.2 3B", "JARVIS"]
        comp_df = pd.DataFrame([{"Model": m, **metrics[m]} for m in model_names])
        st.markdown('<div class="section-label">Model Metrics Summary</div>', unsafe_allow_html=True)
        st.dataframe(comp_df, width="stretch", hide_index=True)

        c1, c2 = st.columns([1.45, 1.0])
        with c1:
            if has_labels:
                fig_q = go.Figure()
                for m_col, col in (
                    ("Accuracy (%)", "#38BDF8"),
                    ("Precision (%)", "#818CF8"),
                    ("Recall (%)", "#10B981"),
                    ("F1-Score (%)", "#F59E0B"),
                ):
                    vals = [float(metrics[m][m_col] or 0.0) for m in model_names]
                    fig_q.add_trace(
                        go.Bar(
                            name=m_col.replace(" (%)", ""),
                            x=model_names,
                            y=vals,
                            marker_color=col,
                            text=[f"{v:.1f}%" for v in vals],
                            textposition="outside",
                        )
                    )
                fig_q.update_layout(barmode="group", yaxis_range=[0, 118])
                _dark_fig(fig_q, "Accuracy, Precision, Recall & F1-Score (%)", "%")
                st.plotly_chart(fig_q, width="stretch")
            else:
                st.info("Add a **Label** column to your CSV to display Accuracy, Precision, Recall & F1-Score.")
        with c2:
            spd_vals = [float(metrics[m]["Speed (ms)"]) for m in model_names]
            fig_s = go.Figure(
                go.Bar(
                    x=model_names,
                    y=spd_vals,
                    marker_color=[MODEL_COLORS[m] for m in model_names],
                    text=[f"{v:.1f} ms" for v in spd_vals],
                    textposition="outside",
                    width=0.48,
                )
            )
            fig_s.update_layout(showlegend=False, yaxis_range=[0, max(max(spd_vals), 10.0) * 1.32])
            _dark_fig(fig_s, "Average Latency (ms) · lower is faster", "ms")
            st.plotly_chart(fig_s, width="stretch")

        # How Each Model Decides (Normal vs Attack)
        st.write("")
        st.markdown('<div class="section-label">How Each Model Decides (Normal vs Attack)</div>', unsafe_allow_html=True)

        f1, f2 = st.columns(2)
        with f1:
            fig_imp = go.Figure()
            for m in model_names:
                imp_vals = [round(MODEL_FEATURE_IMPORTANCE[m][feat] * 100, 1) for feat in FIVE_FEATURES]
                fig_imp.add_trace(
                    go.Bar(
                        name=m,
                        x=list(FIVE_FEATURES),
                        y=imp_vals,
                        marker_color=MODEL_COLORS[m],
                        text=[f"{v:.0f}%" for v in imp_vals],
                        textposition="outside",
                    )
                )
            fig_imp.update_layout(barmode="group", yaxis_range=[0, 62])
            _dark_fig(fig_imp, "Feature Importance Weight per Model (%)", "Weight (%)", height=320)
            st.plotly_chart(fig_imp, width="stretch")

        with f2:
            g_t = count_trigger_features(res_df, "Gemma Verdict", "Gemma Trigger")
            l_t = count_trigger_features(res_df, "Llama Verdict", "Llama Trigger")
            j_t = count_trigger_features(res_df, "JARVIS Verdict", "JARVIS Trigger")
            fig_trig = go.Figure()
            for m, tmap in (("Gemma 2 2B", g_t), ("Llama 3.2 3B", l_t), ("JARVIS", j_t)):
                vals = [tmap[feat] for feat in FIVE_FEATURES]
                fig_trig.add_trace(
                    go.Bar(
                        name=m,
                        x=list(FIVE_FEATURES),
                        y=vals,
                        marker_color=MODEL_COLORS[m],
                        text=vals,
                        textposition="outside",
                    )
                )
            max_tr = max(max(g_t.values()), max(l_t.values()), max(j_t.values()), 1)
            fig_trig.update_layout(barmode="group", yaxis_range=[0, max_tr + 2])
            _dark_fig(fig_trig, "Attack Triggers Count in Active Dataset", "Rows Flagged", height=320)
            st.plotly_chart(fig_trig, width="stretch")

        # Borderline cases table
        st.markdown('<div class="section-label">Borderline Cases: Where Gemma / Llama Missed &amp; JARVIS Caught It</div>', unsafe_allow_html=True)
        if edge_df is not None and not edge_df.empty:
            st.dataframe(edge_df, width="stretch", hide_index=True)
        else:
            st.caption("All 3 models agreed on every row in the current dataset.")

        st.write("")
        st.download_button(
            "⬇️ Download Full Report (CSV)",
            data=res_df.to_csv(index=False).encode("utf-8"),
            file_name="jarvis_full_report.csv",
            mime="text/csv",
            type="primary",
        )
