"""
dashboard/app.py
----------------
Main Streamlit entry point for the UAC Care Transition Analytics Platform.
Handles global layout, sidebar navigation, date filtering, and data loading.
"""

import sys
import os
from pathlib import Path

# ── ensure project root is on sys.path ──────────────────────────────────────
ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
import pandas as pd

# ── page config must be the very first Streamlit call ────────────────────────
st.set_page_config(
    page_title  = "UAC Care Transition Analytics",
    page_icon   = "🛡️",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

# ── inject global CSS (dark government theme) ────────────────────────────────
st.markdown("""
<style>
/* ── Global resets & Animations ──────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Outfit', sans-serif !important;
}

@keyframes fadeIn {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}

/* ── Background ──────────────────────────────────────────── */
.stApp { 
    background: radial-gradient(circle at 15% 50%, #15092A 0%, #0A0914 100%); 
    background-attachment: fixed;
}

/* ── Sidebar ─────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: rgba(10, 9, 20, 0.7);
    backdrop-filter: blur(12px);
    border-right: 1px solid rgba(157, 78, 221, 0.2);
}

/* ── Sidebar nav buttons (Boxier Look) ───────────────────────── */
.stButton > button {
    width: 100%;
    background: rgba(10, 9, 20, 0.5);
    border: 1px solid rgba(157, 78, 221, 0.3);
    color: #ADB5BD;
    font-size: 14px;
    font-weight: 500;
    padding: 12px 16px;
    text-align: left;
    border-radius: 2px;
    transition: all 0.2s ease-in-out;
    cursor: pointer;
    margin-bottom: 8px;
    box-shadow: inset 0 0 10px rgba(0,0,0,0.5);
}
.stButton > button:hover {
    background: rgba(0, 245, 212, 0.05);
    color: #00F5D4;
    border: 1px solid #00F5D4;
    transform: none;
    box-shadow: 0 0 10px rgba(0, 245, 212, 0.2);
}

/* ── KPI metric cards (Glassmorphism) ─────────────────────── */
[data-testid="stMetric"] {
    background: rgba(26, 22, 49, 0.65);
    backdrop-filter: blur(16px);
    border: 1px solid rgba(157, 78, 221, 0.3);
    border-radius: 16px;
    padding: 20px 24px;
    transition: all 0.3s ease;
    animation: fadeIn 0.5s ease-out;
}
[data-testid="stMetric"]:hover {
    transform: translateY(-5px) scale(1.02);
    box-shadow: 0 12px 32px rgba(157, 78, 221, 0.25);
    border-color: rgba(0, 245, 212, 0.5);
}
[data-testid="stMetricLabel"]  { color: #ADB5BD !important; font-size: 13px !important; letter-spacing: 0.5px; text-transform: uppercase; }
[data-testid="stMetricValue"]  { color: #F8F9FA !important; font-size: 28px !important; font-weight: 700 !important; text-shadow: 0 0 10px rgba(0, 245, 212, 0.3); }
[data-testid="stMetricDelta"]  { font-size: 14px !important; }

/* ── Headings ─────────────────────────────────────────────── */
h1 { color: #F8F9FA; font-weight: 700; text-shadow: 0 2px 8px rgba(0,0,0,0.5); }
h2 { color: #00F5D4; font-weight: 600; }
h3 { color: #9D4EDD; font-weight: 500; }

/* ── Dividers ────────────────────────────────────────────── */
hr { border-color: rgba(255, 255, 255, 0.1); }

/* ── DataFrame tables ────────────────────────────────────── */
.stDataFrame { 
    border-radius: 12px; 
    overflow: hidden; 
    box-shadow: 0 4px 16px rgba(0,0,0,0.4);
    border: 1px solid rgba(157, 78, 221, 0.2);
}

/* ── Alert / info boxes ──────────────────────────────────── */
.stAlert { border-radius: 12px; backdrop-filter: blur(8px); }

/* ── Plotly charts ───────────────────────────────────────── */
.js-plotly-plot { 
    border-radius: 16px;
    transition: transform 0.3s ease;
}
.js-plotly-plot:hover {
    transform: scale(1.01);
}

/* ── Section title bar ───────────────────────────────────── */
.section-title {
    background: linear-gradient(90deg, rgba(157, 78, 221, 0.2), transparent);
    border-left: 4px solid #00F5D4;
    padding: 12px 20px;
    border-radius: 0 12px 12px 0;
    margin-bottom: 20px;
    animation: fadeIn 0.6s ease-out;
}
.section-title h2 { margin: 0; font-size: 20px; color: #F8F9FA; letter-spacing: 0.5px; }

/* ── Badge pills ─────────────────────────────────────────── */
.badge-high   { background: rgba(241, 91, 181, 0.2); color: #F15BB5; border: 1px solid rgba(241, 91, 181, 0.4); border-radius: 20px; padding: 4px 12px; font-size: 12px; font-weight: 600; text-shadow: 0 0 8px rgba(241, 91, 181, 0.5); }
.badge-medium { background: rgba(254, 228, 64, 0.2); color: #FEE440; border: 1px solid rgba(254, 228, 64, 0.4); border-radius: 20px; padding: 4px 12px; font-size: 12px; font-weight: 600; text-shadow: 0 0 8px rgba(254, 228, 64, 0.5); }
.badge-low    { background: rgba(0, 245, 212, 0.2);  color: #00F5D4; border: 1px solid rgba(0, 245, 212, 0.4); border-radius: 20px; padding: 4px 12px; font-size: 12px; font-weight: 600; text-shadow: 0 0 8px rgba(0, 245, 212, 0.5); }
</style>
""", unsafe_allow_html=True)

# ── Data loading (cached) ─────────────────────────────────────────────────────
DATA_PATH = ROOT / "data" / "HHS_Unaccompanied_Alien_Children_Program (1).csv"


@st.cache_data(show_spinner="⚙️  Loading HHS UAC dataset…")
def load_data() -> dict:
    """Load, clean and enrich the UAC dataset. Returns the full pipeline output."""
    import sys
    sys.path.insert(0, str(ROOT))
    from src import load_and_process
    return load_and_process(str(DATA_PATH))


# ── Check dataset exists ──────────────────────────────────────────────────────
if not DATA_PATH.exists():
    # Fallback 1: try without the ' (1)' suffix
    alt = DATA_PATH.parent / "HHS_Unaccompanied_Alien_Children_Program.csv"
    if alt.exists():
        DATA_PATH = alt
    else:
        # Fallback 2: try the synthetic dataset
        synth = DATA_PATH.parent / "uac_data.csv"
        if synth.exists():
            DATA_PATH = synth

if not DATA_PATH.exists():
    st.error("**Dataset not found.** Please run `python generate_data.py` to generate the synthetic dataset, or place the real HHS dataset in the `data/` folder.", icon="⚠️")
    st.stop()


# ── Load data ─────────────────────────────────────────────────────────────────
pipeline = load_data()
enriched  = pipeline["enriched_df"]
kpis      = pipeline["kpis"]
monthly   = pipeline["monthly_kpis"]

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    # Logo / title
    st.markdown("""
    <div style="padding: 12px 0 24px 0; border-bottom: 1px solid #21262D; margin-bottom: 20px;">
        <div style="font-size:22px; font-weight:700; color:#E6EDF3;">UAC Analytics</div>
        <div style="font-size:11px; color:#8B949E; margin-top:4px;">Care Transition Intelligence Platform</div>
    </div>
    """, unsafe_allow_html=True)

    # Navigation
    st.markdown("<div style='font-size:11px;color:#8B949E;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px;'>Navigation</div>", unsafe_allow_html=True)

    pages = {
        "Overview":            "overview",
        "Care Pipeline":       "pipeline",
        "Transfer Analytics":  "transfer_analysis",
        "Placement Outcomes":  "placement_analysis",
        "Bottlenecks":         "bottlenecks",
        "Anomaly Detection":   "anomaly_detection",
        "Forecasting":         "forecasting",
        "Recommendations":     "recommendations",
    }

    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "overview"

    for label, key in pages.items():
        if st.button(label, key=f"nav_{key}"):
            st.session_state["active_page"] = key

    # ── Global date filter ─────────────────────────────────────────────────
    st.markdown("<hr/>", unsafe_allow_html=True)
    st.markdown("<div style='font-size:11px;color:#8B949E;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px;'>Filters</div>", unsafe_allow_html=True)

    min_date = enriched["date"].min().date()
    max_date = enriched["date"].max().date()

    date_range = st.date_input(
        "Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        key="global_date_range",
    )

    if len(date_range) == 2:
        start_date, end_date = date_range
    else:
        start_date, end_date = min_date, max_date

    # Year filter
    years = sorted(enriched["year"].unique().tolist())
    selected_years = st.multiselect("Year", years, default=years, key="filter_year")

    # ── Data info ──────────────────────────────────────────────────────────
    st.markdown("<hr/>", unsafe_allow_html=True)
    st.markdown(f"""
    <div style='font-size:11px; color:#8B949E;'>
        <b style='color:#C9D1D9;'>Dataset</b><br/>
        {len(enriched):,} daily records<br/>
        {enriched['date'].min().strftime('%b %d, %Y')} – {enriched['date'].max().strftime('%b %d, %Y')}
    </div>
    """, unsafe_allow_html=True)


# ── Apply filters ─────────────────────────────────────────────────────────────
df_filtered = enriched[
    (enriched["date"].dt.date >= start_date) &
    (enriched["date"].dt.date <= end_date) &
    (enriched["year"].isin(selected_years))
].copy()

# ── Project Title Banner ──────────────────────────────────────────────────────
st.markdown("""
<div style="
    background: rgba(26, 22, 49, 0.65);
    backdrop-filter: blur(16px);
    border: 1px solid rgba(157, 78, 221, 0.3);
    border-bottom: 4px solid #00F5D4;
    border-radius: 16px;
    padding: 24px 36px;
    margin-bottom: 32px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.5), 0 0 20px rgba(0, 245, 212, 0.1);
    animation: fadeIn 0.8s ease-out;
">
    <div>
        <div style="
            font-size: 12px;
            color: #00F5D4;
            text-transform: uppercase;
            letter-spacing: 3px;
            font-weight: 700;
            margin-bottom: 8px;
            text-shadow: 0 0 8px rgba(0, 245, 212, 0.5);
        ">U.S. Department of Health &amp; Human Services</div>
        <h1 style="
            margin: 0;
            font-size: 28px;
            font-weight: 800;
            color: #F8F9FA;
            letter-spacing: -0.5px;
            line-height: 1.2;
        ">UAC Care Transition Efficiency &amp; Placement Outcome Analytics</h1>
        <div style="
            font-size: 14px;
            color: #ADB5BD;
            margin-top: 8px;
            font-weight: 300;
        ">Apprehension → CBP Custody → HHS Care → Sponsor Placement &nbsp;|&nbsp;
           <span style="color: #9D4EDD; font-weight: 500;">AI-Powered Operational Intelligence Platform</span></div>
    </div>
    <div style="text-align: right; flex-shrink: 0; margin-left: 24px;">
        <div style="
            background: rgba(0, 245, 212, 0.1);
            border: 1px solid rgba(0, 245, 212, 0.3);
            border-radius: 12px;
            padding: 10px 20px;
            font-size: 12px;
            color: #00F5D4;
            box-shadow: 0 4px 12px rgba(0, 245, 212, 0.1);
        ">
            <div style="font-weight: 600; margin-bottom: 4px; letter-spacing: 1px; text-transform: uppercase;">Data Range</div>
            <div style="color: #F8F9FA; font-size: 14px; font-weight: 700;">
                Jan 2023 – Dec 2025
            </div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Route to page ─────────────────────────────────────────────────────────────
active_page = st.session_state.get("active_page", "overview")


if active_page == "overview":
    from dashboard.views import overview as page_mod
    page_mod.render(df_filtered, kpis, monthly)

elif active_page == "pipeline":
    from dashboard.views import pipeline as page_mod
    page_mod.render(df_filtered, kpis)

elif active_page == "transfer_analysis":
    from dashboard.views import transfer_analysis as page_mod
    page_mod.render(df_filtered, monthly)

elif active_page == "placement_analysis":
    from dashboard.views import placement_analysis as page_mod
    page_mod.render(df_filtered, monthly)

elif active_page == "bottlenecks":
    from dashboard.views import bottlenecks as page_mod
    page_mod.render(df_filtered)

elif active_page == "anomaly_detection":
    from dashboard.views import anomaly_detection as page_mod
    page_mod.render(df_filtered)

elif active_page == "forecasting":
    from dashboard.views import forecasting as page_mod
    page_mod.render(df_filtered)

elif active_page == "recommendations":
    from dashboard.views import recommendations as page_mod
    page_mod.render(df_filtered, kpis)
