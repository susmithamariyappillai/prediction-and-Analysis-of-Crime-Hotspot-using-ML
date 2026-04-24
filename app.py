import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import folium
from folium.plugins import HeatMap, MarkerCluster
from streamlit_folium import st_folium
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings
warnings.filterwarnings("ignore")

# ─── PAGE CONFIG ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="TN Crime Hotspot Analysis",
    page_icon="🚔",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CUSTOM CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@400;500;600;700&family=Exo+2:wght@300;400;500;600;700;800&family=Share+Tech+Mono&display=swap');

    /* ── ROOT VARIABLES ── */
    :root {
        --bg-deep:       #04060f;
        --bg-panel:      #080d1a;
        --bg-card:       #0c1225;
        --border:        rgba(0,200,255,0.18);
        --border-bright: rgba(0,200,255,0.55);
        --accent-cyan:   #00c8ff;
        --accent-amber:  #ffaa00;
        --accent-red:    #ff3a4a;
        --accent-green:  #00ff88;
        --text-primary:  #e8f4ff;
        --text-secondary:#7db8d4;
        --text-muted:    #3a6278;
        --glow-cyan:     0 0 18px rgba(0,200,255,0.45);
        --glow-amber:    0 0 18px rgba(255,170,0,0.45);
        --glow-red:      0 0 18px rgba(255,58,74,0.45);
    }

    /* ── GLOBAL ── */
    html, body, [class*="css"] {
        font-family: 'Exo 2', sans-serif;
        background-color: var(--bg-deep) !important;
        color: var(--text-primary) !important;
    }

    /* ── MAIN AREA — deep dark with subtle grid ── */
    .main, .block-container {
        background: var(--bg-deep) !important;
        background-image:
            linear-gradient(rgba(0,200,255,0.04) 1px, transparent 1px),
            linear-gradient(90deg, rgba(0,200,255,0.04) 1px, transparent 1px);
        background-size: 48px 48px;
        padding-top: 0.8rem;
    }

    /* ── HEADER HERO BANNER ── */
    .hero-banner {
        position: relative;
        overflow: hidden;
        border-radius: 16px;
        margin-bottom: 28px;
        padding: 36px 40px;
        background:
            linear-gradient(135deg, rgba(4,6,15,0.88) 0%, rgba(12,18,37,0.92) 100%),
            url('https://images.unsplash.com/photo-1557804506-669a67965ba0?w=1400&q=80') center/cover no-repeat;
        border: 1px solid var(--border-bright);
        box-shadow: var(--glow-cyan), inset 0 0 60px rgba(0,200,255,0.06);
    }
    .hero-banner::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 2px;
        background: linear-gradient(90deg, transparent, var(--accent-cyan), var(--accent-amber), transparent);
        animation: scanline 3s ease-in-out infinite;
    }
    @keyframes scanline {
        0%,100% { opacity: 0.6; }
        50% { opacity: 1; }
    }
    .hero-title {
        font-family: 'Rajdhani', sans-serif;
        font-size: 2.4rem;
        font-weight: 700;
        color: var(--text-primary);
        text-transform: uppercase;
        letter-spacing: 3px;
        margin-bottom: 6px;
        text-shadow: 0 0 24px rgba(0,200,255,0.6), 0 2px 8px rgba(0,0,0,0.8);
    }
    .hero-title span {
        color: var(--accent-cyan);
    }
    .hero-sub {
        font-family: 'Share Tech Mono', monospace;
        font-size: 0.82rem;
        color: var(--accent-amber);
        letter-spacing: 2px;
        text-transform: uppercase;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(0,200,255,0.12);
        border: 1px solid var(--border-bright);
        color: var(--accent-cyan);
        font-size: 0.72rem;
        font-family: 'Share Tech Mono', monospace;
        padding: 4px 12px;
        border-radius: 4px;
        margin-right: 8px;
        margin-top: 12px;
        letter-spacing: 1px;
    }

    /* ── SIDEBAR ── */
    [data-testid="stSidebar"] {
        background:
            linear-gradient(180deg, rgba(4,6,15,0.97) 0%, rgba(8,13,26,0.99) 100%),
            url('https://images.unsplash.com/photo-1580130732478-4e339fb33746?w=400&q=60') center/cover no-repeat !important;
        border-right: 1px solid var(--border-bright) !important;
    }
    [data-testid="stSidebar"]::before {
        content: '';
        position: absolute;
        top: 0; right: 0;
        width: 1px;
        height: 100%;
        background: linear-gradient(180deg, transparent, var(--accent-cyan), transparent);
        animation: sideglow 4s ease-in-out infinite;
    }
    @keyframes sideglow {
        0%,100% { opacity: 0.3; }
        50% { opacity: 0.9; }
    }
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] .stRadio label,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span {
        color: var(--text-primary) !important;
        font-family: 'Exo 2', sans-serif !important;
    }
    [data-testid="stSidebar"] .stMultiSelect span,
    [data-testid="stSidebar"] .stSelectbox span {
        color: var(--text-primary) !important;
    }
    .sidebar-logo {
        text-align: center;
        padding: 20px 0 12px 0;
    }
    .sidebar-logo .icon {
        font-size: 2.8rem;
        display: block;
        filter: drop-shadow(0 0 12px var(--accent-cyan));
    }
    .sidebar-logo .title {
        font-family: 'Rajdhani', sans-serif;
        color: var(--accent-cyan);
        font-size: 1.15rem;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-top: 6px;
    }
    .sidebar-logo .sub {
        font-family: 'Share Tech Mono', monospace;
        color: var(--accent-amber);
        font-size: 0.68rem;
        letter-spacing: 1.5px;
        margin-top: 4px;
    }
    .filter-label {
        color: var(--accent-cyan) !important;
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 6px;
        font-family: 'Share Tech Mono', monospace !important;
    }
    .record-count {
        font-family: 'Share Tech Mono', monospace;
        color: var(--text-secondary);
        font-size: 0.72rem;
        text-align: center;
        border: 1px solid var(--border);
        border-radius: 6px;
        padding: 6px;
        background: rgba(0,200,255,0.05);
    }

    /* ── KPI CARDS ── */
    .kpi-card {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 22px 18px;
        text-align: center;
        position: relative;
        overflow: hidden;
        transition: transform 0.25s, box-shadow 0.25s, border-color 0.25s;
    }
    .kpi-card::after {
        content: '';
        position: absolute;
        bottom: 0; left: 0; right: 0;
        height: 2px;
        background: linear-gradient(90deg, transparent, var(--accent-cyan), transparent);
        opacity: 0.6;
    }
    .kpi-card:hover {
        transform: translateY(-4px);
        box-shadow: var(--glow-cyan);
        border-color: var(--border-bright);
    }
    .kpi-title {
        font-family: 'Share Tech Mono', monospace;
        color: var(--text-muted);
        font-size: 0.65rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 2px;
        margin-bottom: 10px;
    }
    .kpi-value {
        font-family: 'Rajdhani', sans-serif;
        color: var(--accent-cyan);
        font-size: 2.2rem;
        font-weight: 700;
        line-height: 1;
        text-shadow: var(--glow-cyan);
    }
    .kpi-delta {
        font-family: 'Exo 2', sans-serif;
        font-size: 0.75rem;
        margin-top: 8px;
        font-weight: 600;
        letter-spacing: 0.5px;
    }
    .kpi-delta.up   { color: var(--accent-red); }
    .kpi-delta.down { color: var(--accent-green); }

    /* ── SECTION HEADERS ── */
    .section-header {
        font-family: 'Rajdhani', sans-serif;
        font-size: 1.05rem;
        font-weight: 700;
        color: var(--text-primary);
        text-transform: uppercase;
        letter-spacing: 2px;
        border-left: 3px solid var(--accent-cyan);
        padding-left: 14px;
        margin: 24px 0 14px 0;
        text-shadow: 0 0 12px rgba(0,200,255,0.3);
    }

    /* ── ALERT BOXES ── */
    .alert-high {
        background: rgba(255,58,74,0.1);
        border: 1px solid rgba(255,58,74,0.4);
        border-left: 4px solid var(--accent-red);
        border-radius: 10px;
        padding: 14px 18px;
        color: #ff8c94;
        font-weight: 600;
        font-size: 0.88rem;
        box-shadow: inset 0 0 20px rgba(255,58,74,0.05);
    }
    .alert-medium {
        background: rgba(255,170,0,0.1);
        border: 1px solid rgba(255,170,0,0.4);
        border-left: 4px solid var(--accent-amber);
        border-radius: 10px;
        padding: 14px 18px;
        color: #ffc84d;
        font-weight: 600;
        font-size: 0.88rem;
        box-shadow: inset 0 0 20px rgba(255,170,0,0.05);
    }
    .alert-low {
        background: rgba(0,255,136,0.1);
        border: 1px solid rgba(0,255,136,0.4);
        border-left: 4px solid var(--accent-green);
        border-radius: 10px;
        padding: 14px 18px;
        color: #4dffa3;
        font-weight: 600;
        font-size: 0.88rem;
        box-shadow: inset 0 0 20px rgba(0,255,136,0.05);
    }

    /* ── PREDICTION BOX ── */
    .pred-box {
        background: linear-gradient(135deg, var(--bg-card) 0%, #0a162f 100%);
        border: 1px solid var(--border-bright);
        border-radius: 14px;
        padding: 28px;
        text-align: center;
        box-shadow: var(--glow-cyan);
    }

    /* ── MODEL CARDS ── */
    .model-card {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 22px 18px;
        text-align: center;
        position: relative;
        overflow: hidden;
    }
    .model-card::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 2px;
        background: linear-gradient(90deg, transparent, var(--accent-amber), transparent);
    }
    .model-card .title {
        font-family: 'Share Tech Mono', monospace;
        color: var(--accent-amber);
        font-size: 0.7rem;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 10px;
    }
    .model-card .value {
        font-family: 'Rajdhani', sans-serif;
        color: var(--text-primary);
        font-size: 2.2rem;
        font-weight: 700;
        text-shadow: var(--glow-amber);
    }
    .model-card .sub {
        font-family: 'Exo 2', sans-serif;
        color: var(--text-secondary);
        font-size: 0.76rem;
        margin-top: 6px;
    }

    /* ── DIVIDER ── */
    hr.cyber {
        border: none;
        height: 1px;
        background: linear-gradient(90deg, transparent, var(--border-bright), transparent);
        margin: 16px 0;
    }

    /* ── PAGE HEADERS ── */
    .page-title {
        font-family: 'Rajdhani', sans-serif;
        font-size: 2rem;
        font-weight: 700;
        color: var(--text-primary);
        text-transform: uppercase;
        letter-spacing: 3px;
        margin-bottom: 4px;
        text-shadow: 0 0 20px rgba(0,200,255,0.4);
    }
    .page-sub {
        font-family: 'Share Tech Mono', monospace;
        color: var(--accent-amber);
        font-size: 0.78rem;
        letter-spacing: 2px;
        margin-bottom: 24px;
    }

    /* ── STAT IMAGE STRIP ── */
    .img-strip {
        display: flex;
        gap: 12px;
        margin-bottom: 20px;
    }
    .img-strip-item {
        flex: 1;
        height: 90px;
        border-radius: 10px;
        border: 1px solid var(--border);
        overflow: hidden;
        position: relative;
    }
    .img-strip-item img {
        width: 100%;
        height: 100%;
        object-fit: cover;
        opacity: 0.5;
        filter: saturate(0.4) hue-rotate(170deg);
    }
    .img-strip-item .overlay {
        position: absolute;
        inset: 0;
        display: flex;
        align-items: center;
        justify-content: center;
        font-family: 'Rajdhani', sans-serif;
        font-size: 0.78rem;
        font-weight: 700;
        color: var(--accent-cyan);
        letter-spacing: 2px;
        text-transform: uppercase;
        text-shadow: 0 0 8px var(--accent-cyan);
    }

    /* ── DATAFRAME OVERRIDES ── */
    .stDataFrame table {
        background: var(--bg-card) !important;
        color: var(--text-primary) !important;
        font-family: 'Exo 2', sans-serif !important;
        font-size: 0.83rem !important;
    }
    .stDataFrame thead tr th {
        background: rgba(0,200,255,0.1) !important;
        color: var(--accent-cyan) !important;
        font-family: 'Share Tech Mono', monospace !important;
        font-size: 0.72rem !important;
        letter-spacing: 1px !important;
        border-bottom: 1px solid var(--border-bright) !important;
    }
    .stDataFrame tbody tr:hover td {
        background: rgba(0,200,255,0.06) !important;
    }

    /* ── BUTTONS ── */
    .stButton > button {
        background: linear-gradient(135deg, #003d5c, #00607a) !important;
        color: var(--accent-cyan) !important;
        border: 1px solid var(--border-bright) !important;
        font-family: 'Rajdhani', sans-serif !important;
        font-size: 1rem !important;
        font-weight: 700 !important;
        letter-spacing: 2px !important;
        text-transform: uppercase !important;
        border-radius: 8px !important;
        box-shadow: var(--glow-cyan) !important;
        transition: all 0.2s !important;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #005578, #008fa8) !important;
        box-shadow: 0 0 28px rgba(0,200,255,0.6) !important;
        transform: translateY(-1px) !important;
    }

    /* ── INPUT WIDGETS ── */
    .stSelectbox label, .stMultiSelect label,
    .stSlider label, .stRadio label {
        color: var(--text-secondary) !important;
        font-family: 'Exo 2', sans-serif !important;
        font-size: 0.85rem !important;
        font-weight: 600 !important;
    }
    .stSelectbox > div > div,
    .stMultiSelect > div > div {
        background: var(--bg-card) !important;
        border-color: var(--border) !important;
        color: var(--text-primary) !important;
    }

    /* ── TABS ── */
    .stTabs [data-baseweb="tab-list"] {
        background: var(--bg-panel) !important;
        border-bottom: 1px solid var(--border-bright) !important;
        gap: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        font-family: 'Rajdhani', sans-serif !important;
        font-size: 0.9rem !important;
        font-weight: 700 !important;
        letter-spacing: 1.5px !important;
        color: var(--text-muted) !important;
        text-transform: uppercase !important;
        border-radius: 6px 6px 0 0 !important;
        padding: 10px 22px !important;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(0,200,255,0.12) !important;
        color: var(--accent-cyan) !important;
        border-bottom: 2px solid var(--accent-cyan) !important;
        text-shadow: var(--glow-cyan) !important;
    }

    /* ── SLIDER ── */
    .stSlider .st-ae { background: var(--accent-cyan) !important; }

    /* ── REMOVE STREAMLIT CHROME ── */
    #MainMenu, footer, header { visibility: hidden; }
    .block-container { padding-top: 0.8rem; }
</style>
""", unsafe_allow_html=True)

# ─── DATA LOADING ────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("tamilnadu_crime_dataset_full.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df["Hour"] = df["Time"].apply(lambda x: int(str(x).split(":")[0]))
    df["Time_Period"] = pd.cut(
        df["Hour"],
        bins=[-1, 5, 11, 17, 20, 24],
        labels=["Night (0–5)", "Morning (6–11)", "Afternoon (12–17)", "Evening (18–20)", "Late Night (21–23)"]
    )
    df["Week"] = df["Date"].dt.isocalendar().week
    df["Quarter"] = df["Date"].dt.quarter
    df["City_Clean"] = df["District"].apply(lambda x: x.split("_")[0])
    return df

@st.cache_data
def train_models(df):
    le_crime   = LabelEncoder()
    le_district= LabelEncoder()
    le_day     = LabelEncoder()
    le_month   = LabelEncoder()

    df2 = df.copy()
    df2["Crime_enc"]    = le_crime.fit_transform(df2["Crime_Type"])
    df2["District_enc"] = le_district.fit_transform(df2["District"])
    df2["Day_enc"]      = le_day.fit_transform(df2["Day_of_Week"])
    df2["Month_enc"]    = le_month.fit_transform(df2["Month"])

    features = ["District_enc", "Day_enc", "Month_enc", "Hour", "Severity"]
    X = df2[features]
    y = df2["Crime_enc"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    rf = RandomForestClassifier(n_estimators=150, max_depth=12, random_state=42)
    rf.fit(X_train, y_train)
    acc = accuracy_score(y_test, rf.predict(X_test))

    df2["High_Risk"] = (df2["Severity"] >= 4).astype(int)
    y2 = df2["High_Risk"]
    X2_train, X2_test, y2_train, y2_test = train_test_split(X, y2, test_size=0.2, random_state=42)
    gb = GradientBoostingClassifier(n_estimators=100, random_state=42)
    gb.fit(X2_train, y2_train)
    acc2 = accuracy_score(y2_test, gb.predict(X2_test))

    return rf, gb, le_crime, le_district, le_day, le_month, acc, acc2, features

# ─── LOAD ───────────────────────────────────────────────────────────────────
df = load_data()
rf_model, gb_model, le_crime, le_district, le_day, le_month, rf_acc, gb_acc, FEATURES = train_models(df)

# ─── PLOTLY DARK TEMPLATE ────────────────────────────────────────────────────
PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(8,13,26,0.7)",
    font=dict(family="Exo 2, sans-serif", color="#7db8d4", size=11),
)
# Use M0 as shorthand default margin wherever needed
_M0 = dict(l=0, r=0, t=10, b=0)

CRIME_COLORS = {
    "Robbery":          "#ff3a4a",
    "Assault":          "#ff6e44",
    "House_Burglary":   "#ffaa00",
    "Vehicle_Theft":    "#ffe066",
    "Theft":            "#00c8ff",
    "Chain_Snatching":  "#00a6d6",
    "Mobile_Snatching": "#00ff88",
    "Drug_Offense":     "#cc44ff",
    "Cyber_Crime":      "#44cfcc",
    "Domestic_Violence":"#ff6699",
    "Cheating":         "#88c0ff",
    "Vandalism":        "#ff9944",
}
SEVERITY_COLOR = ["#00ff88","#aaffcc","#ffaa00","#ff6600","#ff3a4a"]

# ─── SIDEBAR ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sidebar-logo">
        <span class="icon">🚔</span>
        <div class="title">Crime Hotspot</div>
        <div class="sub">Tamil Nadu 2024 · ML Analytics</div>
    </div>
    <hr class="cyber">
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        ["🏠  Overview", "📊  Crime Analysis", "🗺️  Hotspot Map", "🤖  Prediction", "📈  Statistics"],
        label_visibility="collapsed"
    )

    st.markdown("<hr class='cyber'>", unsafe_allow_html=True)
    st.markdown('<div class="filter-label">▸ Filters</div>', unsafe_allow_html=True)

    months_all = df["Month"].unique().tolist()
    sel_months = st.multiselect("Month", months_all, default=months_all, key="month_filter")

    cities_all = sorted(df["City_Clean"].unique().tolist())
    sel_cities = st.multiselect("City", cities_all, default=cities_all, key="city_filter")

    crimes_all = sorted(df["Crime_Type"].unique().tolist())
    sel_crimes = st.multiselect("Crime Type", crimes_all, default=crimes_all, key="crime_filter")

    sev_range = st.slider("Severity Range", 1, 5, (1, 5))

    st.markdown("<hr class='cyber'>", unsafe_allow_html=True)
    st.markdown(f'<div class="record-count">⬡ DATASET: {len(df):,} RECORDS</div>', unsafe_allow_html=True)

# ─── FILTER DATA ─────────────────────────────────────────────────────────────
fdf = df[
    df["Month"].isin(sel_months) &
    df["City_Clean"].isin(sel_cities) &
    df["Crime_Type"].isin(sel_crimes) &
    df["Severity"].between(sev_range[0], sev_range[1])
].copy()

# ════════════════════════════════════════════════════════════════════════════
#  PAGE 1 – OVERVIEW
# ════════════════════════════════════════════════════════════════════════════
if page == "🏠  Overview":
    # Hero Banner
    st.markdown("""
    <div class="hero-banner">
        <div class="hero-title">Tamil Nadu <span>Crime</span> Intelligence</div>
        <div class="hero-sub">▸ Predictive Hotspot Analytics · 2024 Dataset</div>
        <div>
            <span class="hero-badge">🌲 Random Forest</span>
            <span class="hero-badge">🚀 Gradient Boosting</span>
            <span class="hero-badge">🔬 KMeans Clustering</span>
            <span class="hero-badge">🗺️ Geo-Mapping</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # KPIs
    top_crime  = fdf["Crime_Type"].value_counts().idxmax()
    top_city   = fdf["City_Clean"].value_counts().idxmax()
    avg_sev    = fdf["Severity"].mean()
    high_risk  = (fdf["Severity"] >= 4).sum()

    c1, c2, c3, c4, c5 = st.columns(5)
    cards = [
        (c1, "TOTAL INCIDENTS",    f"{len(fdf):,}",            "", ""),
        (c2, "DISTRICTS COVERED",  str(fdf["City_Clean"].nunique()), "", ""),
        (c3, "CRIME TYPES",        str(fdf["Crime_Type"].nunique()), "", ""),
        (c4, "AVG SEVERITY",       f"{avg_sev:.2f}/5",
             "🔴 HIGH" if avg_sev > 3 else "🟢 MODERATE", "up" if avg_sev > 3 else "down"),
        (c5, "HIGH-RISK EVENTS",   f"{high_risk:,}",
             f"{high_risk/len(fdf)*100:.1f}% OF TOTAL", "up"),
    ]
    for col, title, val, delta, delta_cls in cards:
        with col:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">{title}</div>
                <div class="kpi-value">{val}</div>
                <div class="kpi-delta {delta_cls}">{delta}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("")

    # Row 1
    col1, col2 = st.columns([3, 2])
    with col1:
        st.markdown('<div class="section-header">Monthly Crime Trend</div>', unsafe_allow_html=True)
        month_order = ["January","February","March","April","May","June",
                       "July","August","September","October","November","December"]
        monthly = fdf.groupby("Month").size().reindex([m for m in month_order if m in fdf["Month"].unique()]).reset_index()
        monthly.columns = ["Month","Count"]
        fig = px.area(monthly, x="Month", y="Count", template="plotly_dark",
                      color_discrete_sequence=["#00c8ff"])
        fig.update_traces(line_color="#00c8ff", fillcolor="rgba(0,200,255,0.1)")
        fig.update_layout(**PLOT_LAYOUT, height=270)
        fig.update_xaxes(showgrid=False, color="#3a6278")
        fig.update_yaxes(gridcolor="#0f1f30", color="#3a6278")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">Crime Type Distribution</div>', unsafe_allow_html=True)
        crime_counts = fdf["Crime_Type"].value_counts().head(8)
        fig2 = px.pie(values=crime_counts.values, names=crime_counts.index, template="plotly_dark",
                      color=crime_counts.index, color_discrete_map=CRIME_COLORS, hole=0.58)
        fig2.update_layout(**PLOT_LAYOUT, height=270,
                           legend=dict(font=dict(size=9, color="#7db8d4"), bgcolor="rgba(0,0,0,0)"))
        fig2.update_traces(textinfo="percent", textfont_size=10, textfont_color="#e8f4ff")
        st.plotly_chart(fig2, use_container_width=True)

    # Row 2
    col3, col4 = st.columns(2)
    with col3:
        st.markdown('<div class="section-header">Top 10 High-Crime Districts</div>', unsafe_allow_html=True)
        dist_counts = fdf.groupby("City_Clean").size().nlargest(10).reset_index()
        dist_counts.columns = ["District","Incidents"]
        fig3 = px.bar(dist_counts.sort_values("Incidents"), x="Incidents", y="District",
                      orientation="h", template="plotly_dark",
                      color="Incidents", color_continuous_scale=["#003d5c","#ff3a4a"])
        fig3.update_layout(**PLOT_LAYOUT, height=290, coloraxis_showscale=False)
        fig3.update_xaxes(showgrid=False, color="#3a6278")
        fig3.update_yaxes(gridcolor="#0f1f30", color="#7db8d4")
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        st.markdown('<div class="section-header">Severity Distribution</div>', unsafe_allow_html=True)
        sev_counts = fdf["Severity"].value_counts().sort_index().reset_index()
        sev_counts.columns = ["Severity","Count"]
        sev_counts["Label"] = sev_counts["Severity"].map({1:"Low",2:"Moderate",3:"Medium",4:"High",5:"Critical"})
        fig4 = px.bar(sev_counts, x="Label", y="Count", template="plotly_dark",
                      color="Count", color_continuous_scale=["#00ff88","#ffaa00","#ff3a4a"])
        fig4.update_layout(**PLOT_LAYOUT, height=290, coloraxis_showscale=False)
        fig4.update_xaxes(showgrid=False, color="#3a6278")
        fig4.update_yaxes(gridcolor="#0f1f30", color="#3a6278")
        st.plotly_chart(fig4, use_container_width=True)

    # Alerts
    st.markdown('<div class="section-header">⚠️ Live Alert Summary</div>', unsafe_allow_html=True)
    a1, a2, a3 = st.columns(3)
    critical_city = fdf[fdf["Severity"]==5]["City_Clean"].value_counts().idxmax() if len(fdf[fdf["Severity"]==5]) else "N/A"
    top_time = fdf["Time_Period"].value_counts().idxmax() if len(fdf) else "N/A"
    top_day  = fdf["Day_of_Week"].value_counts().idxmax() if len(fdf) else "N/A"
    with a1:
        st.markdown(f'<div class="alert-high">🔴 CRITICAL ZONE: <b>{critical_city}</b> — Highest severity-5 incident density</div>', unsafe_allow_html=True)
    with a2:
        st.markdown(f'<div class="alert-medium">🟡 PEAK TIME: <b>{top_time}</b> — Maximum criminal activity recorded</div>', unsafe_allow_html=True)
    with a3:
        st.markdown(f'<div class="alert-low">🟢 PEAK DAY: <b>{top_day}</b> — Highest weekly incident count</div>', unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
#  PAGE 2 – CRIME ANALYSIS
# ════════════════════════════════════════════════════════════════════════════
elif page == "📊  Crime Analysis":
    st.markdown('<div class="page-title">Crime Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">▸ Deep-dive patterns — type · time · location · severity</div>', unsafe_allow_html=True)

    # Image strip
    st.markdown("""
    <div class="img-strip">
        <div class="img-strip-item">
            <img src="https://images.unsplash.com/photo-1580130732478-4e339fb33746?w=400&q=60" />
            <div class="overlay">Pattern Analysis</div>
        </div>
        <div class="img-strip-item">
            <img src="https://images.unsplash.com/photo-1584907797015-7554cd315667?w=400&q=60" />
            <div class="overlay">Temporal Data</div>
        </div>
        <div class="img-strip-item">
            <img src="https://images.unsplash.com/photo-1542744173-05336fcc7ad4?w=400&q=60" />
            <div class="overlay">District Map</div>
        </div>
        <div class="img-strip-item">
            <img src="https://images.unsplash.com/photo-1551288049-bebda4e38f71?w=400&q=60" />
            <div class="overlay">Risk Metrics</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">Crime Heatmap — Day of Week vs Hour</div>', unsafe_allow_html=True)
    heat_data = fdf.groupby(["Day_of_Week","Hour"]).size().reset_index(name="Count")
    day_order  = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    heat_pivot = heat_data.pivot(index="Day_of_Week", columns="Hour", values="Count").reindex(day_order).fillna(0)
    fig_h = px.imshow(heat_pivot, color_continuous_scale=["#04060f","#003d5c","#00c8ff","#ffaa00","#ff3a4a"],
                      template="plotly_dark", labels=dict(x="Hour of Day", y="Day", color="Crimes"), aspect="auto")
    fig_h.update_layout(**PLOT_LAYOUT, height=290)
    st.plotly_chart(fig_h, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-header">Crime Type by District (Top 8)</div>', unsafe_allow_html=True)
        top8_cities = fdf["City_Clean"].value_counts().head(8).index.tolist()
        grouped = fdf[fdf["City_Clean"].isin(top8_cities)].groupby(["City_Clean","Crime_Type"]).size().reset_index(name="Count")
        fig5 = px.bar(grouped, x="City_Clean", y="Count", color="Crime_Type", template="plotly_dark",
                      color_discrete_map=CRIME_COLORS, barmode="stack")
        fig5.update_layout(**PLOT_LAYOUT, height=330,
                           legend=dict(font=dict(size=8, color="#7db8d4"), bgcolor="rgba(0,0,0,0)"),
                           xaxis_tickangle=-30)
        fig5.update_xaxes(showgrid=False, color="#3a6278")
        fig5.update_yaxes(gridcolor="#0f1f30", color="#3a6278")
        st.plotly_chart(fig5, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">Time Period vs Severity</div>', unsafe_allow_html=True)
        time_sev = fdf.groupby(["Time_Period","Severity"]).size().reset_index(name="Count")
        fig6 = px.bar(time_sev, x="Time_Period", y="Count", color="Severity", template="plotly_dark",
                      color_continuous_scale=SEVERITY_COLOR, barmode="group")
        fig6.update_layout(**PLOT_LAYOUT, height=330, xaxis_tickangle=-20)
        fig6.update_xaxes(showgrid=False, color="#3a6278")
        fig6.update_yaxes(gridcolor="#0f1f30", color="#3a6278")
        st.plotly_chart(fig6, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.markdown('<div class="section-header">Avg Severity per Crime Type</div>', unsafe_allow_html=True)
        avg_sev_crime = fdf.groupby("Crime_Type")["Severity"].mean().sort_values(ascending=False).reset_index()
        fig7 = px.bar(avg_sev_crime, x="Severity", y="Crime_Type", orientation="h",
                      template="plotly_dark",
                      color="Severity", color_continuous_scale=["#00ff88","#ffaa00","#ff3a4a"],
                      range_color=[1,5])
        fig7.update_layout(**PLOT_LAYOUT, height=330, coloraxis_showscale=False)
        fig7.update_xaxes(showgrid=False, color="#3a6278")
        fig7.update_yaxes(gridcolor="#0f1f30", color="#7db8d4")
        st.plotly_chart(fig7, use_container_width=True)

    with col4:
        st.markdown('<div class="section-header">Weekly Crime Trend by Type</div>', unsafe_allow_html=True)
        top5_crimes = fdf["Crime_Type"].value_counts().head(5).index.tolist()
        week_trend = fdf[fdf["Crime_Type"].isin(top5_crimes)].groupby(["Week","Crime_Type"]).size().reset_index(name="Count")
        fig8 = px.line(week_trend, x="Week", y="Count", color="Crime_Type",
                       template="plotly_dark", color_discrete_map=CRIME_COLORS, markers=False)
        fig8.update_layout(**PLOT_LAYOUT, height=330,
                           legend=dict(font=dict(size=8, color="#7db8d4"), bgcolor="rgba(0,0,0,0)"))
        fig8.update_xaxes(showgrid=False, color="#3a6278")
        fig8.update_yaxes(gridcolor="#0f1f30", color="#3a6278")
        st.plotly_chart(fig8, use_container_width=True)

    st.markdown('<div class="section-header">Feature Correlation Matrix</div>', unsafe_allow_html=True)
    corr_df = fdf[["Hour","Severity","Latitude","Longitude"]].copy()
    corr_df["Crime_Code"] = LabelEncoder().fit_transform(fdf["Crime_Type"])
    corr_df["District_Code"] = LabelEncoder().fit_transform(fdf["City_Clean"])
    corr = corr_df.corr()
    fig_corr = px.imshow(corr, text_auto=".2f",
                         color_continuous_scale=["#ff3a4a","#04060f","#00c8ff"],
                         template="plotly_dark", zmin=-1, zmax=1)
    fig_corr.update_layout(**PLOT_LAYOUT, height=330)
    st.plotly_chart(fig_corr, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
#  PAGE 3 – HOTSPOT MAP
# ════════════════════════════════════════════════════════════════════════════
elif page == "🗺️  Hotspot Map":
    st.markdown('<div class="page-title">Crime Hotspot Map</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">▸ Interactive heatmap & cluster analysis across Tamil Nadu</div>', unsafe_allow_html=True)

    m_col1, m_col2, m_col3 = st.columns(3)
    with m_col1:
        map_type = st.selectbox("Map View", ["Heatmap", "Clustered Markers", "KMeans Hotspots"])
    with m_col2:
        sel_severity_map = st.multiselect("Severity Filter", [1,2,3,4,5], default=[3,4,5])
    with m_col3:
        sel_crime_map = st.selectbox("Crime Type", ["All"] + sorted(fdf["Crime_Type"].unique().tolist()))

    map_df = fdf[fdf["Severity"].isin(sel_severity_map)].copy()
    if sel_crime_map != "All":
        map_df = map_df[map_df["Crime_Type"] == sel_crime_map]

    st.markdown(f"<div style='font-family:Share Tech Mono,monospace; color:#00c8ff; font-size:0.8rem; margin-bottom:8px;'>⬡ RENDERING <b>{len(map_df):,}</b> INCIDENTS</div>", unsafe_allow_html=True)

    m = folium.Map(location=[11.1271, 78.6569], zoom_start=7, tiles="CartoDB dark_matter")

    if map_type == "Heatmap":
        heat_data = [[row["Latitude"], row["Longitude"], row["Severity"]]
                     for _, row in map_df.iterrows()
                     if pd.notnull(row["Latitude"]) and pd.notnull(row["Longitude"])]
        HeatMap(heat_data, radius=14, blur=16, min_opacity=0.4,
                gradient={0.2:"#00ff88", 0.5:"#ffaa00", 0.8:"#ff6600", 1.0:"#ff3a4a"}).add_to(m)

    elif map_type == "Clustered Markers":
        cluster = MarkerCluster().add_to(m)
        crime_icon_color = {
            "Robbery":"red","Assault":"darkred","House_Burglary":"orange",
            "Vehicle_Theft":"beige","Theft":"lightgray","Chain_Snatching":"blue",
            "Mobile_Snatching":"green","Drug_Offense":"pink","Cyber_Crime":"purple",
            "Domestic_Violence":"cadetblue","Cheating":"white","Vandalism":"lightblue"
        }
        for _, row in map_df.sample(min(1000, len(map_df))).iterrows():
            color = crime_icon_color.get(row["Crime_Type"], "gray")
            folium.Marker(
                location=[row["Latitude"], row["Longitude"]],
                popup=folium.Popup(
                    f"<b>{row['Crime_Type']}</b><br>District: {row['District']}<br>Severity: {row['Severity']}<br>Date: {row['Date'].date()}<br>Time: {row['Time']}",
                    max_width=220
                ),
                icon=folium.Icon(color=color, icon="exclamation-sign", prefix="glyphicon")
            ).add_to(cluster)

    elif map_type == "KMeans Hotspots":
        coords = map_df[["Latitude","Longitude"]].dropna()
        n_clusters = min(15, len(coords))
        km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        km.fit(coords)
        centers = km.cluster_centers_
        labels  = km.labels_
        cluster_counts = pd.Series(labels).value_counts()
        for i, (lat, lon) in enumerate(centers):
            count = cluster_counts.get(i, 0)
            intensity = min(count / cluster_counts.max(), 1.0)
            radius = 8000 + int(12000 * intensity)
            folium.Circle(location=[lat, lon], radius=radius, color="#ff3a4a",
                          fill=True, fill_color="#ff3a4a",
                          fill_opacity=0.2 + 0.3*intensity,
                          popup=folium.Popup(f"<b>Hotspot Cluster {i+1}</b><br>Incidents: {count}", max_width=180)).add_to(m)
            folium.Marker(location=[lat, lon],
                icon=folium.DivIcon(html=f'<div style="background:#ff3a4a;color:#fff;border-radius:50%;width:28px;height:28px;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:11px;border:2px solid #ffaa00;">{count}</div>'),
                popup=f"Cluster {i+1}: {count} incidents").add_to(m)
        heat_data = [[row["Latitude"], row["Longitude"]] for _, row in map_df.iterrows() if pd.notnull(row["Latitude"])]
        HeatMap(heat_data, radius=10, blur=12, min_opacity=0.2).add_to(m)

    st_folium(m, width="100%", height=520)

    st.markdown('<div class="section-header">District Crime Summary</div>', unsafe_allow_html=True)
    dist_summary = map_df.groupby("City_Clean").agg(
        Incidents=("Crime_Type","count"),
        Avg_Severity=("Severity","mean"),
        Critical_Count=("Severity", lambda x: (x>=4).sum()),
        Top_Crime=("Crime_Type", lambda x: x.value_counts().idxmax())
    ).round(2).sort_values("Incidents", ascending=False).reset_index()
    dist_summary.columns = ["District","Incidents","Avg Severity","Critical (4-5)","Top Crime Type"]
    st.dataframe(dist_summary, use_container_width=True, height=300)


# ════════════════════════════════════════════════════════════════════════════
#  PAGE 4 – PREDICTION
# ════════════════════════════════════════════════════════════════════════════
elif page == "🤖  Prediction":
    st.markdown('<div class="page-title">Crime Prediction Engine</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">▸ ML-powered crime type & risk level prediction — Random Forest · Gradient Boosting</div>', unsafe_allow_html=True)

    # Model Cards
    mc1, mc2, mc3 = st.columns(3)
    with mc1:
        st.markdown(f"""<div class="model-card">
            <div class="title">🌲 Random Forest</div>
            <div class="value">{rf_acc*100:.1f}%</div>
            <div class="sub">Crime Type Accuracy</div>
        </div>""", unsafe_allow_html=True)
    with mc2:
        st.markdown(f"""<div class="model-card">
            <div class="title">🚀 Gradient Boosting</div>
            <div class="value">{gb_acc*100:.1f}%</div>
            <div class="sub">High-Risk Accuracy</div>
        </div>""", unsafe_allow_html=True)
    with mc3:
        st.markdown(f"""<div class="model-card">
            <div class="title">📊 Training Data</div>
            <div class="value">{int(len(df)*0.8):,}</div>
            <div class="sub">80% train / 20% test split</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("")
    st.markdown('<div class="section-header">🔮 Predict Crime for Input</div>', unsafe_allow_html=True)

    p1, p2, p3 = st.columns(3)
    with p1:
        pred_district = st.selectbox("District", sorted(df["District"].unique().tolist()))
        pred_day      = st.selectbox("Day of Week", ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"])
    with p2:
        pred_month  = st.selectbox("Month", ["January","February","March","April","May","June",
                                              "July","August","September","October","November","December"])
        pred_hour   = st.slider("Hour of Day", 0, 23, 12)
    with p3:
        pred_sev    = st.slider("Severity", 1, 5, 3)
        st.markdown("")
        predict_btn = st.button("🔮 PREDICT NOW", use_container_width=True, type="primary")

    if predict_btn:
        try:
            d_enc = le_district.transform([pred_district])[0]
            day_enc = le_day.transform([pred_day])[0]
            mon_enc = le_month.transform([pred_month])[0]
        except ValueError:
            d_enc = 0; day_enc = 0; mon_enc = 0

        X_input = np.array([[d_enc, day_enc, mon_enc, pred_hour, pred_sev]])
        crime_pred   = le_crime.inverse_transform(rf_model.predict(X_input))[0]
        crime_proba  = rf_model.predict_proba(X_input)[0]
        risk_pred    = gb_model.predict(X_input)[0]
        risk_proba   = gb_model.predict_proba(X_input)[0][1]

        top_indices  = np.argsort(crime_proba)[::-1][:5]
        top_crimes   = [(le_crime.classes_[i], crime_proba[i]) for i in top_indices]

        r1, r2 = st.columns(2)
        with r1:
            risk_label = "🔴 HIGH RISK" if risk_pred == 1 else "🟢 LOW RISK"
            risk_color = "#ff3a4a" if risk_pred == 1 else "#00ff88"
            st.markdown(f"""
            <div class="pred-box" style="border-color:{risk_color}; box-shadow:0 0 28px {risk_color}44;">
                <div style="font-family:Share Tech Mono,monospace; color:#7db8d4; font-size:0.65rem; font-weight:600; text-transform:uppercase; letter-spacing:2px;">Predicted Crime Type</div>
                <div style="font-family:Rajdhani,sans-serif; color:{risk_color}; font-size:2.4rem; font-weight:800; margin: 14px 0 6px 0; text-shadow:0 0 20px {risk_color}88; text-transform:uppercase; letter-spacing:2px;">{crime_pred.replace("_"," ")}</div>
                <div style="font-family:Exo 2,sans-serif; color:#7db8d4; font-size:0.85rem;">Confidence: <b style="color:#e8f4ff;">{max(crime_proba)*100:.1f}%</b></div>
                <hr style="border-color:#0f1f30; margin:14px 0;">
                <div style="font-family:Rajdhani,sans-serif; color:{risk_color}; font-size:1.2rem; font-weight:700; letter-spacing:2px; text-shadow:0 0 12px {risk_color};">{risk_label}</div>
                <div style="font-family:Share Tech Mono,monospace; color:#7db8d4; font-size:0.8rem; margin-top:6px;">RISK PROBABILITY: {risk_proba*100:.1f}%</div>
            </div>""", unsafe_allow_html=True)

        with r2:
            st.markdown('<div class="section-header">Top 5 Predicted Crime Types</div>', unsafe_allow_html=True)
            prob_df = pd.DataFrame(top_crimes, columns=["Crime","Probability"])
            fig_prob = px.bar(prob_df, x="Probability", y="Crime", orientation="h",
                              template="plotly_dark", color="Probability",
                              color_continuous_scale=["#00c8ff","#ffaa00","#ff3a4a"])
            fig_prob.update_layout(**PLOT_LAYOUT, height=250, coloraxis_showscale=False)
            fig_prob.update_xaxes(showgrid=False, tickformat=".0%", color="#3a6278")
            fig_prob.update_yaxes(gridcolor="#0f1f30", color="#7db8d4")
            st.plotly_chart(fig_prob, use_container_width=True)

    st.markdown('<div class="section-header">Feature Importance — Random Forest</div>', unsafe_allow_html=True)
    feat_imp = pd.DataFrame({
        "Feature": ["District","Day of Week","Month","Hour","Severity"],
        "Importance": rf_model.feature_importances_
    }).sort_values("Importance", ascending=False)
    fig_fi = px.bar(feat_imp, x="Importance", y="Feature", orientation="h",
                    template="plotly_dark", color="Importance",
                    color_continuous_scale=["#003d5c","#00c8ff"])
    fig_fi.update_layout(**PLOT_LAYOUT, height=250, coloraxis_showscale=False)
    fig_fi.update_xaxes(showgrid=False, color="#3a6278")
    fig_fi.update_yaxes(color="#7db8d4")
    st.plotly_chart(fig_fi, use_container_width=True)

    st.markdown('<div class="section-header">Model Validation — Sample Confusion Matrix</div>', unsafe_allow_html=True)
    df_val = df.copy()
    df_val["Crime_enc"]    = le_crime.transform(df_val["Crime_Type"])
    df_val["District_enc"] = le_district.transform(df_val["District"])
    df_val["Day_enc"]      = le_day.transform(df_val["Day_of_Week"])
    df_val["Month_enc"]    = le_month.transform(df_val["Month"])
    X_v = df_val[FEATURES]
    y_v = df_val["Crime_enc"]
    _, X_test, _, y_test = train_test_split(X_v, y_v, test_size=0.2, random_state=42)
    y_pred_v = rf_model.predict(X_test)
    top6_classes = np.argsort(np.bincount(y_test))[-6:]
    mask = np.isin(y_test, top6_classes)
    cm = confusion_matrix(y_test[mask], y_pred_v[mask], labels=top6_classes)
    labels_cm = le_crime.classes_[top6_classes]
    fig_cm = px.imshow(cm, x=labels_cm, y=labels_cm, text_auto=True,
                       color_continuous_scale=["#04060f","#003d5c","#00c8ff"],
                       template="plotly_dark",
                       labels=dict(x="Predicted", y="Actual", color="Count"))
    fig_cm.update_layout(**PLOT_LAYOUT, height=330)
    st.plotly_chart(fig_cm, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
#  PAGE 5 – STATISTICS
# ════════════════════════════════════════════════════════════════════════════
elif page == "📈  Statistics":
    st.markdown('<div class="page-title">Advanced Statistics</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">▸ Comprehensive breakdown with clustering analysis</div>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["📋  District Summary", "🕑  Time Analysis", "🔬  Clustering"])

    with tab1:
        st.markdown('<div class="section-header">Full District Statistics</div>', unsafe_allow_html=True)
        district_stats = fdf.groupby("City_Clean").agg(
            Total_Incidents   = ("Crime_Type","count"),
            Avg_Severity      = ("Severity","mean"),
            Max_Severity      = ("Severity","max"),
            Critical_Events   = ("Severity", lambda x: (x>=4).sum()),
            Most_Common_Crime = ("Crime_Type", lambda x: x.value_counts().idxmax()),
            Most_Common_Day   = ("Day_of_Week", lambda x: x.value_counts().idxmax()),
            Peak_Hour         = ("Hour", lambda x: x.value_counts().idxmax()),
        ).round(2).sort_values("Total_Incidents", ascending=False).reset_index()
        district_stats.columns = ["District","Total","Avg Sev","Max Sev","Critical","Top Crime","Peak Day","Peak Hour"]
        st.dataframe(district_stats, use_container_width=True, height=420)

        st.markdown('<div class="section-header">Crime Type Statistics</div>', unsafe_allow_html=True)
        crime_stats = fdf.groupby("Crime_Type").agg(
            Count       = ("Severity","count"),
            Avg_Sev     = ("Severity","mean"),
            High_Risk   = ("Severity", lambda x: (x>=4).sum()),
            Peak_Time   = ("Time_Period", lambda x: x.value_counts().idxmax()),
            Peak_Day    = ("Day_of_Week", lambda x: x.value_counts().idxmax()),
        ).round(2).sort_values("Count", ascending=False).reset_index()
        crime_stats["High_Risk_%"] = (crime_stats["High_Risk"] / crime_stats["Count"] * 100).round(1)
        st.dataframe(crime_stats, use_container_width=True, height=360)

    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<div class="section-header">Crimes by Hour of Day</div>', unsafe_allow_html=True)
            hourly = fdf.groupby("Hour").size().reset_index(name="Count")
            fig_hr = px.bar(hourly, x="Hour", y="Count", template="plotly_dark",
                            color="Count", color_continuous_scale=["#003d5c","#ff3a4a"])
            fig_hr.update_layout(**PLOT_LAYOUT, height=290, coloraxis_showscale=False)
            fig_hr.update_xaxes(showgrid=False, dtick=2, color="#3a6278")
            fig_hr.update_yaxes(gridcolor="#0f1f30", color="#3a6278")
            st.plotly_chart(fig_hr, use_container_width=True)

        with col2:
            st.markdown('<div class="section-header">Crimes by Day of Week</div>', unsafe_allow_html=True)
            day_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
            day_counts = fdf["Day_of_Week"].value_counts().reindex(day_order).reset_index()
            day_counts.columns = ["Day","Count"]
            fig_day = px.bar(day_counts, x="Day", y="Count", template="plotly_dark",
                              color="Count", color_continuous_scale=["#003d5c","#00c8ff"])
            fig_day.update_layout(**PLOT_LAYOUT, height=290, coloraxis_showscale=False)
            fig_day.update_xaxes(showgrid=False, tickangle=-30, color="#3a6278")
            fig_day.update_yaxes(gridcolor="#0f1f30", color="#3a6278")
            st.plotly_chart(fig_day, use_container_width=True)

        st.markdown('<div class="section-header">Monthly Crime Heatmap by Type</div>', unsafe_allow_html=True)
        month_order = ["January","February","March","April","May","June",
                       "July","August","September","October","November","December"]
        monthly_crime = fdf.groupby(["Month","Crime_Type"]).size().reset_index(name="Count")
        monthly_pivot = monthly_crime.pivot(index="Crime_Type", columns="Month", values="Count").fillna(0)
        existing_months = [m for m in month_order if m in monthly_pivot.columns]
        monthly_pivot = monthly_pivot[existing_months]
        fig_mh = px.imshow(monthly_pivot,
                           color_continuous_scale=["#04060f","#003d5c","#00c8ff","#ffaa00","#ff3a4a"],
                           template="plotly_dark", aspect="auto", labels=dict(color="Crimes"))
        fig_mh.update_layout(**PLOT_LAYOUT, height=350)
        st.plotly_chart(fig_mh, use_container_width=True)

    with tab3:
        st.markdown('<div class="section-header">KMeans Crime Cluster Analysis</div>', unsafe_allow_html=True)
        n_k = st.slider("Number of Clusters", 3, 20, 10)
        cluster_input = fdf[["Latitude","Longitude","Severity","Hour"]].dropna()
        scaler = StandardScaler()
        scaled = scaler.fit_transform(cluster_input)
        km2 = KMeans(n_clusters=n_k, random_state=42, n_init=10)
        fdf_c = fdf.dropna(subset=["Latitude","Longitude"]).copy()
        fdf_c["Cluster"] = km2.fit_predict(scaled)

        fig_clust = px.scatter(fdf_c, x="Longitude", y="Latitude",
                               color=fdf_c["Cluster"].astype(str),
                               size="Severity", hover_data=["Crime_Type","District","Severity"],
                               template="plotly_dark", opacity=0.7,
                               title="Geographic Crime Clusters")
        fig_clust.update_layout(**PLOT_LAYOUT, height=420, title_font=dict(family="Rajdhani, sans-serif", color="#e8f4ff", size=14))
        fig_clust.update_layout(margin=dict(l=0,r=0,t=36,b=0))
        st.plotly_chart(fig_clust, use_container_width=True)

        st.markdown('<div class="section-header">Elbow Method — Optimal Clusters</div>', unsafe_allow_html=True)
        inertias = []
        k_range = range(2, 16)
        for k in k_range:
            km_e = KMeans(n_clusters=k, random_state=42, n_init=5)
            km_e.fit(scaled[:500])
            inertias.append(km_e.inertia_)
        fig_elbow = px.line(x=list(k_range), y=inertias, markers=True, template="plotly_dark",
                            labels=dict(x="K (clusters)", y="Inertia"))
        fig_elbow.update_layout(**PLOT_LAYOUT, height=270)
        fig_elbow.update_traces(line_color="#00c8ff", marker_color="#ffaa00", marker_size=7)
        fig_elbow.update_xaxes(showgrid=False, color="#3a6278")
        fig_elbow.update_yaxes(gridcolor="#0f1f30", color="#3a6278")
        st.plotly_chart(fig_elbow, use_container_width=True)

        cluster_summary = fdf_c.groupby("Cluster").agg(
            Incidents   = ("Crime_Type","count"),
            Avg_Sev     = ("Severity","mean"),
            Top_Crime   = ("Crime_Type", lambda x: x.value_counts().idxmax()),
            Top_District= ("City_Clean", lambda x: x.value_counts().idxmax()),
            Lat_Center  = ("Latitude","mean"),
            Lon_Center  = ("Longitude","mean"),
        ).round(3).reset_index()
        cluster_summary.columns = ["Cluster","Incidents","Avg Severity","Top Crime","Top District","Center Lat","Center Lon"]
        st.dataframe(cluster_summary, use_container_width=True, height=320)
