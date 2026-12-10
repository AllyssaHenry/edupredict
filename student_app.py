"""
student_app.py
--------------
Student Exam Performance Predictor — Streamlit dashboard.
Audiences: Lecturers (batch class analysis) and Students (personal check).

Run:
    streamlit run student_app.py
"""

import pathlib

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="EduPredict · Student Exam Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT       = pathlib.Path(__file__).parent
MODEL_PATH = ROOT / "models" / "student_rf.joblib"
DATA_PATH  = ROOT / "data"   / "student_exam.csv"

FEATURES = [
    "study_hours_per_week",
    "attendance_pct",
    "prev_test_avg",
    "assignment_completion_rate",
    "class_participation_score",
]
FEATURE_LABELS = {
    "study_hours_per_week":        "Study Hours / Week",
    "attendance_pct":              "Attendance (%)",
    "prev_test_avg":               "Prev. Test Average",
    "assignment_completion_rate":  "Assignment Completion (%)",
    "class_participation_score":   "Class Participation (1–10)",
}

# ── Startup check ────────────────────────────────────────────────────────────
# The dataset and model are pre-built and committed to the repo so the app
# works on Streamlit Community Cloud without any write-at-runtime steps.
if not MODEL_PATH.exists() or not DATA_PATH.exists():
    st.error(
        "⚠️ Required files not found.\n\n"
        "Run these two scripts locally first, then commit their output:\n\n"
        "```\npython src/student_data_gen.py\npython src/student_model_train.py\n```"
    )
    st.stop()

# ── Cached loaders ────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_stats() -> dict:
    df = pd.read_csv(DATA_PATH)
    rf = load_model().named_steps["clf"]
    importances = dict(zip(FEATURES, rf.feature_importances_))
    return {
        "total":       len(df),
        "pass_rate":   df["pass"].mean() * 100,
        "means":       df[FEATURES].mean().round(1).to_dict(),
        "importances": importances,
    }

model = load_model()
stats = load_stats()

# ── Global CSS + animations ───────────────────────────────────────────────────
st.markdown("""
<style>
/* ═══ Keyframe animations ═══ */
@keyframes fadeSlideIn {
    from { opacity: 0; transform: translateY(-14px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes shimmer {
    0%   { background-position: -400px 0; }
    100% { background-position: 400px 0; }
}
@keyframes fadeIn {
    from { opacity: 0; }
    to   { opacity: 1; }
}
@keyframes pulseGlow {
    0%, 100% { box-shadow: 0 0 0 0 rgba(124,58,237,0); }
    50%       { box-shadow: 0 0 18px 4px rgba(124,58,237,0.18); }
}

/* ═══ Root palette ═══ */
:root {
    --navy:         #0f172a;
    --navy-mid:     #1e293b;
    --navy-light:   #334155;
    --accent:       #6366f1;
    --accent-light: #818cf8;
    --accent-pale:  #eef2ff;
    --teal:         #0ea5e9;
    --text-main:    #0f172a;
    --text-body:    #1e293b;
    --text-muted:   #64748b;
    --white:        #ffffff;
    --surface:      #f8fafc;
    --border:       #e2e8f0;
    --pass-green:   #16a34a;
    --fail-red:     #dc2626;
}

/* ═══ App background ═══ */
.stApp { background: var(--surface); }

/* ═══ Top toolbar ═══ */
header[data-testid="stHeader"] {
    background: var(--navy) !important;
    border-bottom: 2px solid var(--accent);
}

/* ═══ Sidebar ═══ */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e293b 55%, #0f3460 100%) !important;
}
section[data-testid="stSidebar"] *         { color: #cbd5e1 !important; }
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3        { color: #f1f5f9 !important; border-bottom: 1px solid rgba(255,255,255,0.1) !important; padding-bottom: 0.35rem; }
section[data-testid="stSidebar"] .stRadio label { color: #94a3b8 !important; font-size: 0.95rem !important; }
section[data-testid="stSidebar"] hr        { border-color: rgba(255,255,255,0.1) !important; }
section[data-testid="stSidebar"] small,
section[data-testid="stSidebar"] .stCaption p { color: #64748b !important; }
/* sidebar metric cards */
section[data-testid="stSidebar"] div[data-testid="stMetric"] {
    background: rgba(255,255,255,0.06) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 10px !important;
}
section[data-testid="stSidebar"] div[data-testid="stMetricValue"] { color: #f1f5f9 !important; font-size: 1.5rem !important; }
section[data-testid="stSidebar"] div[data-testid="stMetricLabel"] p { color: #94a3b8 !important; font-size: 0.72rem !important; text-transform: uppercase; letter-spacing: 0.06em; }

/* ═══ Main metric cards ═══ */
div[data-testid="stMetric"] {
    background: var(--white) !important;
    border: 1.5px solid var(--border) !important;
    border-radius: 14px !important;
    padding: 1rem 1.2rem !important;
    box-shadow: 0 1px 6px rgba(15,23,42,0.06) !important;
    animation: fadeIn 0.5s ease both;
}
div[data-testid="stMetricLabel"] p  { color: var(--accent) !important; font-weight: 700 !important; font-size: 0.75rem !important; text-transform: uppercase; letter-spacing: 0.06em; }
div[data-testid="stMetricValue"]    { color: var(--text-main) !important; font-size: 1.75rem !important; font-weight: 800 !important; }

/* ═══ Tabs ═══ */
div[data-testid="stTabs"] button[role="tab"] {
    font-weight: 600 !important; font-size: 0.95rem !important;
    color: var(--text-muted) !important; border-radius: 8px 8px 0 0 !important;
    transition: color 0.2s !important;
}
div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    color: var(--accent) !important;
    border-bottom: 3px solid var(--accent) !important;
    background: var(--white) !important;
}

/* ═══ Sliders ═══ */
div[data-testid="stSlider"] span[role="slider"] {
    background: var(--white) !important;
    border: 3px solid var(--accent) !important;
    box-shadow: 0 0 0 4px rgba(99,102,241,0.2) !important;
    width: 20px !important; height: 20px !important; border-radius: 50% !important;
}
div[data-testid="stSlider"] > div > div[data-baseweb="slider"] > div > div:first-child {
    background: var(--border) !important; height: 5px !important; border-radius: 999px !important;
}
div[data-testid="stSlider"] > div > div[data-baseweb="slider"] > div > div:nth-child(2) {
    background: linear-gradient(90deg, var(--accent), var(--teal)) !important;
    height: 5px !important; border-radius: 999px !important;
}

/* ═══ Buttons ═══ */
div[data-testid="stButton"] > button {
    background: linear-gradient(135deg, var(--navy-mid), var(--accent)) !important;
    color: var(--white) !important; border: none !important;
    border-radius: 10px !important; font-weight: 700 !important;
    padding: 0.55rem 1.4rem !important;
    box-shadow: 0 2px 10px rgba(99,102,241,0.3) !important;
    transition: opacity 0.15s, transform 0.12s !important;
}
div[data-testid="stButton"] > button:hover { opacity: 0.9 !important; transform: translateY(-1px) !important; }

/* ═══ DataFrames — force black readable text on all cells ═══ */
div[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }
div[data-testid="stDataFrame"] th,
div[data-testid="stDataFrame"] td { color: #0f172a !important; }
div[data-testid="stDataFrame"] th {
    background: #eef2ff !important;
    color: #1e3a8a !important;
    font-weight: 700 !important;
    font-size: 0.82rem !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}
div[data-testid="stDataFrame"] tr { background: var(--white) !important; }
div[data-testid="stDataFrame"] tr:nth-child(even) { background: #f8fafc !important; }
/* override any inherited colour from Streamlit's dark iframe */
div[data-testid="stDataFrame"] [data-testid="glideDataEditor"] *,
div[data-testid="stDataFrame"] canvas { color: #0f172a !important; }

/* ═══ data_editor table ═══ */
div[data-testid="stDataFrameResizable"] th { background: #eef2ff !important; color: #1e3a8a !important; font-weight: 700 !important; }
div[data-testid="stDataFrameResizable"] td { color: #0f172a !important; }

/* ═══ Expanders ═══ */
details { border: 1.5px solid var(--border) !important; border-radius: 10px !important; background: var(--white) !important; }
details summary { color: var(--accent) !important; font-weight: 600 !important; }

/* ═══ Alert boxes ═══ */
div[data-testid="stAlert"] { border-radius: 12px !important; }

/* ═══ Number inputs ═══ */
div[data-testid="stNumberInput"] input { color: var(--text-main) !important; background: var(--white) !important; }

/* ═══ Text inputs ═══ */
div[data-testid="stTextInput"] input { color: var(--text-main) !important; background: var(--white) !important; }

/* ═══ Scrollbar ═══ */
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: var(--surface); }
::-webkit-scrollbar-thumb { background: var(--accent-light); border-radius: 4px; }

/* ═══ Dividers ═══ */
hr { border-color: var(--border) !important; }

/* ═══ Animated hero banner ═══ */
.hero-banner {
    animation: fadeSlideIn 0.65s cubic-bezier(0.22,1,0.36,1) both;
}
.hero-shimmer {
    display: inline-block;
    background: linear-gradient(90deg, #94a3b8 25%, #e2e8f0 50%, #94a3b8 75%);
    background-size: 400px 100%;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: shimmer 2.4s infinite linear;
}

/* ═══ Animated section headers ═══ */
.section-header { animation: fadeIn 0.4s ease both; }

/* ═══ Result card pulse ═══ */
.result-pass { animation: pulseGlow 2.5s ease-in-out infinite; border-radius: 14px; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────
def _section(icon: str, label: str):
    st.markdown(
        f'<div class="section-header" style="display:flex;align-items:center;gap:0.6rem;margin:1.6rem 0 0.8rem;">'
        f'<div style="width:4px;height:1.5rem;background:var(--accent, #6366f1);border-radius:3px;"></div>'
        f'<span style="font-size:1.08rem;font-weight:800;color:#0f172a;">{icon} {label}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

def predict_one(row: dict) -> tuple[float, float, int]:
    df = pd.DataFrame([row])[FEATURES]
    proba = model.predict_proba(df)[0]
    pred  = int(model.predict(df)[0])
    return float(proba[1]) * 100, float(proba[0]) * 100, pred

def risk_band(pass_prob: float) -> tuple[str, str, str, str]:
    if pass_prob >= 75:
        return "✅ Low Risk",      "#f0fdf4", "#166534", "#86efac"
    elif pass_prob >= 50:
        return "⚠️ Moderate Risk", "#fffbeb", "#92400e", "#fcd34d"
    else:
        return "🚨 High Risk",     "#fff1f2", "#9f1239", "#fda4af"

def _results_table(rdf: pd.DataFrame):
    """Render results as a styled HTML table so text colour is always black."""
    rows_html = ""
    for _, r in rdf.iterrows():
        pred_colour = "#166534" if "PASS" in str(r["Prediction"]) else "#9f1239"
        pred_bg     = "#f0fdf4" if "PASS" in str(r["Prediction"]) else "#fff1f2"
        risk_colour = "#166534" if "Low" in str(r["Risk Level"]) else ("#92400e" if "Moderate" in str(r["Risk Level"]) else "#9f1239")
        prob        = r["Pass Prob (%)"]
        bar_colour  = "#16a34a" if prob >= 75 else ("#f59e0b" if prob >= 50 else "#dc2626")
        bar_w       = int(prob)
        rows_html += f"""
        <tr>
          <td style="padding:0.65rem 1rem;color:#0f172a;font-weight:600;border-bottom:1px solid #e2e8f0;">{r['Student']}</td>
          <td style="padding:0.65rem 1rem;border-bottom:1px solid #e2e8f0;">
            <div style="display:flex;align-items:center;gap:8px;">
              <div style="flex:1;background:#e2e8f0;border-radius:999px;height:8px;overflow:hidden;">
                <div style="width:{bar_w}%;height:100%;background:{bar_colour};border-radius:999px;"></div>
              </div>
              <span style="color:#0f172a;font-weight:700;font-size:0.9rem;min-width:40px;">{prob:.1f}%</span>
            </div>
          </td>
          <td style="padding:0.65rem 1rem;border-bottom:1px solid #e2e8f0;">
            <span style="background:{pred_bg};color:{pred_colour};font-weight:700;padding:3px 10px;border-radius:999px;font-size:0.85rem;">{r['Prediction']}</span>
          </td>
          <td style="padding:0.65rem 1rem;color:{risk_colour};font-weight:700;border-bottom:1px solid #e2e8f0;">{r['Risk Level']}</td>
        </tr>"""

    st.markdown(f"""
    <div style="background:#fff;border:1.5px solid #e2e8f0;border-radius:12px;overflow:hidden;margin-top:0.5rem;">
      <table style="width:100%;border-collapse:collapse;">
        <thead>
          <tr style="background:#eef2ff;">
            <th style="padding:0.7rem 1rem;color:#1e3a8a;font-size:0.78rem;text-transform:uppercase;letter-spacing:0.05em;text-align:left;">Student</th>
            <th style="padding:0.7rem 1rem;color:#1e3a8a;font-size:0.78rem;text-transform:uppercase;letter-spacing:0.05em;text-align:left;">Pass Probability</th>
            <th style="padding:0.7rem 1rem;color:#1e3a8a;font-size:0.78rem;text-transform:uppercase;letter-spacing:0.05em;text-align:left;">Prediction</th>
            <th style="padding:0.7rem 1rem;color:#1e3a8a;font-size:0.78rem;text-transform:uppercase;letter-spacing:0.05em;text-align:left;">Risk Level</th>
          </tr>
        </thead>
        <tbody>{rows_html}</tbody>
      </table>
    </div>
    """, unsafe_allow_html=True)


# ── Charts ────────────────────────────────────────────────────────────────────
def gauge_chart(pass_prob: float) -> go.Figure:
    colour = "#16a34a" if pass_prob >= 75 else "#f59e0b" if pass_prob >= 50 else "#dc2626"
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=pass_prob,
        number={"suffix": "%", "font": {"size": 38, "color": "#0f172a", "family": "system-ui"}},
        delta={"reference": 50, "increasing": {"color": "#16a34a"}, "decreasing": {"color": "#dc2626"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#64748b",
                     "tickvals": [0, 25, 50, 75, 100],
                     "ticktext": ["0%", "25%", "50%", "75%", "100%"],
                     "tickfont": {"color": "#0f172a", "size": 11}},
            "bar":  {"color": colour, "thickness": 0.28},
            "bgcolor": "#f8fafc",
            "borderwidth": 0,
            "steps": [
                {"range": [0,  50], "color": "#fee2e2"},
                {"range": [50, 75], "color": "#fef9c3"},
                {"range": [75, 100], "color": "#dcfce7"},
            ],
            "threshold": {"line": {"color": colour, "width": 4}, "thickness": 0.85, "value": pass_prob},
        },
        title={"text": "Pass Probability", "font": {"size": 13, "color": "#64748b", "family": "system-ui"}},
    ))
    fig.update_layout(height=240, margin=dict(l=20, r=20, t=30, b=0),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font={"family": "system-ui, sans-serif"})
    return fig

def radar_chart(values: dict, means: dict) -> go.Figure:
    labels = [FEATURE_LABELS[f] for f in FEATURES]
    maxes  = [40, 100, 100, 100, 10]
    student_norm = [values[f] / m for f, m in zip(FEATURES, maxes)]
    avg_norm     = [means[f]  / m for f, m in zip(FEATURES, maxes)]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=avg_norm + [avg_norm[0]], theta=labels + [labels[0]],
        fill="toself", fillcolor="rgba(99,102,241,0.08)",
        line=dict(color="#818cf8", width=1.5, dash="dash"), name="Class Average"))
    fig.add_trace(go.Scatterpolar(
        r=student_norm + [student_norm[0]], theta=labels + [labels[0]],
        fill="toself", fillcolor="rgba(99,102,241,0.22)",
        line=dict(color="#4338ca", width=2.5), name="This Student"))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1], showticklabels=False, gridcolor="#e2e8f0"),
                   angularaxis=dict(tickfont=dict(size=11, color="#0f172a")), bgcolor="rgba(0,0,0,0)"),
        legend=dict(orientation="h", y=-0.12, x=0.5, xanchor="center", font=dict(size=11, color="#0f172a")),
        margin=dict(l=40, r=40, t=20, b=30), height=300,
        paper_bgcolor="rgba(0,0,0,0)", font={"family": "system-ui, sans-serif"})
    return fig

def importance_chart() -> go.Figure:
    imp  = stats["importances"]
    feat_sorted = sorted(imp, key=imp.get)
    vals_sorted = [imp[f] * 100 for f in feat_sorted]
    labels      = [FEATURE_LABELS[f] for f in feat_sorted]
    colours     = ["#4f46e5", "#0ea5e9", "#d97706", "#16a34a", "#dc2626"]
    colour_map  = dict(zip(FEATURES, colours))
    bar_colours = [colour_map[f] for f in feat_sorted]
    fig = go.Figure(go.Bar(
        x=vals_sorted, y=labels, orientation="h",
        marker=dict(color=bar_colours, line=dict(width=0)),
        text=[f"{v:.1f}%" for v in vals_sorted], textposition="outside",
        textfont=dict(size=11, color="#0f172a")))
    fig.update_layout(
        xaxis=dict(title="Importance (%)", ticksuffix="%", showgrid=True, gridcolor="#e2e8f0",
                   range=[0, max(vals_sorted) * 1.28], tickfont=dict(color="#0f172a")),
        yaxis=dict(tickfont=dict(size=11, color="#0f172a")),
        margin=dict(l=10, r=70, t=10, b=30), height=220,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#f8fafc",
        font={"family": "system-ui, sans-serif"})
    return fig

def batch_pass_bar(results_df: pd.DataFrame) -> go.Figure:
    counts = results_df["Prediction"].value_counts()
    vals   = [counts.get("PASS ✅", 0), counts.get("FAIL ❌", 0)]
    fig = go.Figure(go.Bar(
        x=["Pass", "Fail"], y=vals,
        marker_color=["#16a34a", "#dc2626"],
        text=vals, textposition="outside",
        textfont=dict(size=14, color="#0f172a"), width=0.4))
    fig.update_layout(
        yaxis=dict(title="Students", showgrid=True, gridcolor="#e2e8f0", tickfont=dict(color="#0f172a")),
        xaxis=dict(tickfont=dict(size=13, color="#0f172a")),
        margin=dict(l=20, r=20, t=10, b=20), height=220,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#f8fafc",
        font={"family": "system-ui, sans-serif"})
    return fig

def risk_donut(results_df: pd.DataFrame) -> go.Figure:
    low  = (results_df["Pass Prob (%)"] >= 75).sum()
    mod  = ((results_df["Pass Prob (%)"] >= 50) & (results_df["Pass Prob (%)"] < 75)).sum()
    high = (results_df["Pass Prob (%)"] < 50).sum()
    fig = go.Figure(go.Pie(
        labels=["Low Risk", "Moderate Risk", "High Risk"], values=[low, mod, high],
        hole=0.55, marker=dict(colors=["#16a34a", "#f59e0b", "#dc2626"], line=dict(color="#fff", width=2)),
        textinfo="label+percent", textfont=dict(size=11, color="#0f172a")))
    fig.update_layout(showlegend=False, margin=dict(l=10, r=10, t=10, b=10), height=220,
                      paper_bgcolor="rgba(0,0,0,0)", font={"family": "system-ui, sans-serif"})
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:1.2rem 0 0.5rem;">
        <div style="font-size:2.6rem;animation:fadeSlideIn 0.5s ease both;">🎓</div>
        <div style="font-size:1.3rem;font-weight:800;color:#f1f5f9;letter-spacing:-0.02em;margin-top:4px;">EduPredict</div>
        <div style="font-size:0.76rem;color:#64748b;margin-top:3px;">Academic Performance Predictor</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()
    st.markdown("### 👤 Select Your Role")
    view = st.radio("role", ["🧑‍🏫 Lecturer", "🧑‍🎓 Student"], label_visibility="collapsed")

    st.divider()
    st.markdown("### 📊 Dataset Stats")
    st.metric("Training Samples",    f"{stats['total']:,}")
    st.metric("Historical Pass Rate", f"{stats['pass_rate']:.1f}%")

    st.divider()
    with st.expander("ℹ️ About this model"):
        st.markdown("""
**Algorithm:** Random Forest (300 trees)

**Predicts:** Pass or Fail

**Input factors:**
- 📚 Study hours / week
- 🏫 Attendance %
- 📝 Previous test average
- ✅ Assignment completion %
- 🙋 Class participation score

*Use predictions alongside your own professional judgement.*
        """)
    st.caption("EduPredict v2.0 · scikit-learn")


# ═══════════════════════════════════════════════════════════════════════════════
# HERO BANNER (animated)
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown(f"""
<div class="hero-banner" style="
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 40%, #0f3460 75%, #1d4ed8 100%);
    border-radius: 18px;
    padding: 2rem 2.4rem 1.9rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 8px 32px rgba(15,23,42,0.35);
    border: 1px solid rgba(99,102,241,0.3);
">
    <div style="font-size:0.72rem;font-weight:700;color:#818cf8;text-transform:uppercase;letter-spacing:0.12em;margin-bottom:0.4rem;">
        Academic Intelligence Platform
    </div>
    <h1 style="margin:0;font-size:1.9rem;font-weight:900;color:#f1f5f9;line-height:1.2;">
        Student Exam Performance Predictor
    </h1>
    <p class="hero-shimmer" style="margin:0.5rem 0 0;font-size:0.95rem;line-height:1.6;max-width:600px;">
        AI-powered early-warning system · Identify at-risk students · Enable timely academic support
    </p>
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# LECTURER VIEW
# ═══════════════════════════════════════════════════════════════════════════════
if "🧑‍🏫 Lecturer" in view:

    tab1, tab2, tab3 = st.tabs(["📋 Enter Students", "📂 Upload CSV", "📊 Model Insights"])

    # ── Tab 1: Manual Entry (data_editor) ────────────────────────────────────
    with tab1:
        _section("📋", "Class Student Profiles")

        # Friendly how-to card
        st.markdown("""
        <div style="background:#eef2ff;border-left:4px solid #6366f1;border-radius:0 10px 10px 0;
                    padding:0.85rem 1.1rem;margin-bottom:1.2rem;">
          <strong style="color:#1e3a8a;">How to use:</strong>
          <ol style="margin:0.4rem 0 0 1.2rem;padding:0;color:#1e3a8a;font-size:0.9rem;line-height:1.8;">
            <li>Edit the table below — click any cell to change values.</li>
            <li>Add a new row using the <strong>+</strong> button at the bottom of the table.</li>
            <li>Click <strong>🔮 Predict for All Students</strong> when ready.</li>
          </ol>
        </div>
        """, unsafe_allow_html=True)

        # Column descriptions
        with st.expander("📖 What do the columns mean?"):
            st.markdown("""
| Column | Description | Range |
|--------|-------------|-------|
| **Student Name** | Student's name or ID | Any text |
| **Study Hrs/Wk** | Average study hours per week | 0 – 40 |
| **Attendance %** | Percentage of classes attended | 0 – 100 |
| **Prev Test Avg** | Average score on previous tests | 0 – 100 |
| **Assignment %** | Percentage of assignments submitted | 0 – 100 |
| **Participation** | Instructor-rated participation score | 1 – 10 |
            """)

        # Default data
        if "editor_df" not in st.session_state:
            st.session_state.editor_df = pd.DataFrame([
                {"Student Name": "Student 1", "Study Hrs/Wk": 15.0, "Attendance %": 75.0,
                 "Prev Test Avg": 65.0, "Assignment %": 75.0, "Participation": 5.5},
                {"Student Name": "Student 2", "Study Hrs/Wk": 8.0,  "Attendance %": 55.0,
                 "Prev Test Avg": 48.0, "Assignment %": 60.0, "Participation": 3.0},
                {"Student Name": "Student 3", "Study Hrs/Wk": 22.0, "Attendance %": 90.0,
                 "Prev Test Avg": 78.0, "Assignment %": 95.0, "Participation": 8.0},
            ])

        edited = st.data_editor(
            st.session_state.editor_df,
            use_container_width=True,
            num_rows="dynamic",
            column_config={
                "Student Name":  st.column_config.TextColumn("Student Name", width="medium"),
                "Study Hrs/Wk":  st.column_config.NumberColumn("Study Hrs/Wk",  min_value=0, max_value=40,  step=0.5, format="%.1f"),
                "Attendance %":  st.column_config.NumberColumn("Attendance %",   min_value=0, max_value=100, step=1,   format="%.0f%%"),
                "Prev Test Avg": st.column_config.NumberColumn("Prev Test Avg",  min_value=0, max_value=100, step=1,   format="%.0f"),
                "Assignment %":  st.column_config.NumberColumn("Assignment %",   min_value=0, max_value=100, step=1,   format="%.0f%%"),
                "Participation": st.column_config.NumberColumn("Participation",  min_value=1, max_value=10,  step=0.5, format="%.1f ★"),
            },
            key="student_editor",
        )
        st.session_state.editor_df = edited

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🔮 Predict for All Students", use_container_width=False):
            if edited.empty:
                st.warning("Please add at least one student row first.")
            else:
                results = []
                for _, row in edited.iterrows():
                    inp = {
                        "study_hours_per_week":        row["Study Hrs/Wk"],
                        "attendance_pct":              row["Attendance %"],
                        "prev_test_avg":               row["Prev Test Avg"],
                        "assignment_completion_rate":  row["Assignment %"],
                        "class_participation_score":   row["Participation"],
                    }
                    pp, fp, pred = predict_one(inp)
                    risk, *_ = risk_band(pp)
                    results.append({
                        "Student":       str(row["Student Name"]),
                        "Pass Prob (%)": round(pp, 1),
                        "Prediction":    "PASS ✅" if pred == 1 else "FAIL ❌",
                        "Risk Level":    risk,
                    })
                st.session_state["manual_results"] = pd.DataFrame(results)

        if "manual_results" in st.session_state:
            rdf = st.session_state["manual_results"]
            st.markdown("<br>", unsafe_allow_html=True)
            _section("📊", "Class Prediction Results")

            rc1, rc2, rc3, rc4 = st.columns(4)
            rc1.metric("Total Students",     len(rdf))
            rc2.metric("Predicted to Pass",  int((rdf["Prediction"] == "PASS ✅").sum()))
            rc3.metric("Predicted to Fail",  int((rdf["Prediction"] == "FAIL ❌").sum()))
            rc4.metric("High Risk Students", int((rdf["Risk Level"] == "🚨 High Risk").sum()))

            st.markdown("<br>", unsafe_allow_html=True)
            ch1, ch2 = st.columns(2)
            with ch1:
                st.markdown('<p style="font-weight:700;color:#0f172a;margin-bottom:4px;">Pass vs Fail Breakdown</p>', unsafe_allow_html=True)
                st.plotly_chart(batch_pass_bar(rdf), use_container_width=True, config={"displayModeBar": False})
            with ch2:
                st.markdown('<p style="font-weight:700;color:#0f172a;margin-bottom:4px;">Risk Distribution</p>', unsafe_allow_html=True)
                st.plotly_chart(risk_donut(rdf), use_container_width=True, config={"displayModeBar": False})

            _section("📄", "Full Results")
            _results_table(rdf)
            st.markdown("<br>", unsafe_allow_html=True)
            st.download_button(
                "⬇️ Download Results as CSV",
                rdf.to_csv(index=False).encode(),
                "class_predictions.csv", "text/csv",
            )

    # ── Tab 2: CSV Upload ─────────────────────────────────────────────────────
    with tab2:
        _section("📂", "Upload a Class List")

        st.markdown("""
        <div style="background:#eef2ff;border-left:4px solid #6366f1;border-radius:0 10px 10px 0;
                    padding:0.85rem 1.1rem;margin-bottom:1.2rem;">
          <strong style="color:#1e3a8a;">How to use:</strong>
          <ol style="margin:0.4rem 0 0 1.2rem;padding:0;color:#1e3a8a;font-size:0.9rem;line-height:1.8;">
            <li>Download the <strong>sample CSV</strong> below as a template.</li>
            <li>Fill in your students' data (one row per student).</li>
            <li>Upload the file — results appear instantly.</li>
          </ol>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("**Required columns** (names are case-sensitive):")
        st.code("name, study_hours_per_week, attendance_pct, prev_test_avg, assignment_completion_rate, class_participation_score", language="text")

        sample = pd.DataFrame([
            {"name": "Alice",   "study_hours_per_week": 18, "attendance_pct": 85, "prev_test_avg": 72, "assignment_completion_rate": 90, "class_participation_score": 7.0},
            {"name": "Bob",     "study_hours_per_week": 8,  "attendance_pct": 55, "prev_test_avg": 48, "assignment_completion_rate": 60, "class_participation_score": 3.5},
            {"name": "Charlie", "study_hours_per_week": 20, "attendance_pct": 92, "prev_test_avg": 80, "assignment_completion_rate": 95, "class_participation_score": 8.0},
        ])
        st.download_button("⬇️ Download Sample CSV Template", sample.to_csv(index=False).encode(), "sample_class.csv", "text/csv")

        uploaded = st.file_uploader("Upload your class CSV", type=["csv"])
        if uploaded:
            try:
                udf = pd.read_csv(uploaded)
                missing = [c for c in FEATURES if c not in udf.columns]
                if missing:
                    st.error(f"❌ Missing required columns: `{'`, `'.join(missing)}`")
                else:
                    name_col = "name" if "name" in udf.columns else None
                    results = []
                    for idx, row in udf.iterrows():
                        pp, fp, pred = predict_one(row.to_dict())
                        risk, *_ = risk_band(pp)
                        results.append({
                            "Student":       str(row[name_col]) if name_col else f"Row {idx+1}",
                            "Pass Prob (%)": round(pp, 1),
                            "Prediction":    "PASS ✅" if pred == 1 else "FAIL ❌",
                            "Risk Level":    risk,
                        })
                    rdf = pd.DataFrame(results)

                    st.success(f"✅ Processed {len(rdf)} students successfully.")
                    _section("📊", "Upload Results")
                    uc1, uc2, uc3, uc4 = st.columns(4)
                    uc1.metric("Total Students",     len(rdf))
                    uc2.metric("Predicted to Pass",  int((rdf["Prediction"] == "PASS ✅").sum()))
                    uc3.metric("Predicted to Fail",  int((rdf["Prediction"] == "FAIL ❌").sum()))
                    uc4.metric("High Risk",          int((rdf["Risk Level"] == "🚨 High Risk").sum()))

                    uch1, uch2 = st.columns(2)
                    with uch1:
                        st.markdown('<p style="font-weight:700;color:#0f172a;margin-bottom:4px;">Pass vs Fail</p>', unsafe_allow_html=True)
                        st.plotly_chart(batch_pass_bar(rdf), use_container_width=True, config={"displayModeBar": False})
                    with uch2:
                        st.markdown('<p style="font-weight:700;color:#0f172a;margin-bottom:4px;">Risk Distribution</p>', unsafe_allow_html=True)
                        st.plotly_chart(risk_donut(rdf), use_container_width=True, config={"displayModeBar": False})

                    _section("📄", "Full Results")
                    _results_table(rdf)
                    st.markdown("<br>", unsafe_allow_html=True)
                    st.download_button("⬇️ Download Results", rdf.to_csv(index=False).encode(), "predictions.csv", "text/csv")
            except Exception as e:
                st.error(f"Could not read file: {e}")

    # ── Tab 3: Model Insights ─────────────────────────────────────────────────
    with tab3:
        _section("📊", "What Drives Exam Performance?")
        st.markdown(
            '<p style="color:#1e293b;">The chart below shows how much each academic factor '
            'influences the AI prediction. A higher bar = stronger impact on the outcome.</p>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(importance_chart(), use_container_width=True, config={"displayModeBar": False})

        st.divider()
        _section("📐", "Class Benchmark Averages")
        st.markdown('<p style="color:#1e293b;margin-bottom:0.8rem;">These are the average values across all students in the training dataset — use as a reference when reviewing individual profiles.</p>', unsafe_allow_html=True)
        means = stats["means"]
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Study Hrs / Wk",   f"{means['study_hours_per_week']}")
        m2.metric("Attendance",        f"{means['attendance_pct']}%")
        m3.metric("Prev Test Avg",     f"{means['prev_test_avg']}")
        m4.metric("Assignment Comp.",  f"{means['assignment_completion_rate']}%")
        m5.metric("Participation",     f"{means['class_participation_score']} / 10")


# ═══════════════════════════════════════════════════════════════════════════════
# STUDENT VIEW
# ═══════════════════════════════════════════════════════════════════════════════
else:
    _section("📋", "My Academic Profile")
    st.markdown('<p style="color:#1e293b;">Move the sliders to match your current profile — your result updates instantly.</p>', unsafe_allow_html=True)

    left, right = st.columns([1.1, 0.9], gap="large")

    with left:
        study_hours = st.slider("📚 Study Hours per Week",    0.0, 40.0, 15.0, 0.5)
        attendance  = st.slider("🏫 Attendance (%)",           0,   100,  75)
        prev_avg    = st.slider("📝 Previous Test Average",    0,   100,  65)
        assign_rate = st.slider("✅ Assignment Completion (%)", 0,   100,  75)
        particip    = st.slider("🙋 Class Participation Score", 1.0, 10.0, 5.5, 0.5)

    student_input = {
        "study_hours_per_week":        study_hours,
        "attendance_pct":              float(attendance),
        "prev_test_avg":               float(prev_avg),
        "assignment_completion_rate":  float(assign_rate),
        "class_participation_score":   particip,
    }
    pass_prob, fail_prob, pred = predict_one(student_input)
    risk_label, risk_bg, risk_fg, risk_border = risk_band(pass_prob)

    with right:
        st.plotly_chart(gauge_chart(pass_prob), use_container_width=True, config={"displayModeBar": False})
        if pred == 1:
            st.success("### ✅ Likely to PASS")
        else:
            st.error("### ❌ At Risk of FAILING")
        st.markdown(
            f'<div style="background:{risk_bg};border:1.5px solid {risk_border};border-radius:12px;'
            f'padding:0.75rem 1rem;margin-top:0.5rem;">'
            f'<span style="font-weight:800;color:{risk_fg};font-size:1rem;">{risk_label}</span>'
            f'</div>', unsafe_allow_html=True)
        pm1, pm2 = st.columns(2)
        pm1.metric("Pass Probability", f"{pass_prob:.1f}%")
        pm2.metric("Fail Probability",  f"{fail_prob:.1f}%")

    st.divider()
    radar_col, insight_col = st.columns([1, 1], gap="large")

    with radar_col:
        _section("🕸️", "Profile Radar vs Class Average")
        st.plotly_chart(radar_chart(student_input, stats["means"]),
                        use_container_width=True, config={"displayModeBar": False})

    with insight_col:
        _section("💡", "Personalised Recommendations")
        recs = []
        if study_hours < 10:
            recs.append(("📚", "Study more", "Aim for at least <strong>10–15 hours</strong> per week to build solid subject mastery."))
        if attendance < 70:
            recs.append(("🏫", "Improve attendance", "Missing classes is a strong predictor of failure. Try to attend <strong>at least 80%</strong> of sessions."))
        if prev_avg < 55:
            recs.append(("📝", "Review past material", "A low previous average suggests knowledge gaps — revisit older topics and seek tutoring."))
        if assign_rate < 70:
            recs.append(("✅", "Complete assignments", "Submission rate strongly correlates with exam success. Aim for <strong>90%+</strong>."))
        if particip < 4:
            recs.append(("🙋", "Participate in class", "Active engagement aids understanding and retention — ask questions and contribute."))
        if recs:
            for icon, title, detail in recs:
                st.markdown(
                    f'<div style="background:#fff;border-left:4px solid #6366f1;border-radius:0 10px 10px 0;'
                    f'padding:0.75rem 1rem;margin-bottom:0.6rem;box-shadow:0 1px 4px rgba(15,23,42,0.07);">'
                    f'<span style="font-weight:700;color:#0f172a;">{icon} {title}</span>'
                    f'<p style="margin:0.3rem 0 0;font-size:0.88rem;color:#334155;">{detail}</p>'
                    f'</div>', unsafe_allow_html=True)
        else:
            st.markdown(
                '<div style="background:#f0fdf4;border:1.5px solid #86efac;border-radius:12px;padding:1rem 1.2rem;">'
                '<span style="font-weight:700;color:#166534;">✨ Your profile looks strong!</span>'
                '<p style="margin:0.3rem 0 0;font-size:0.88rem;color:#166534;">Keep up your current habits — you are on track to pass.</p>'
                '</div>', unsafe_allow_html=True)

    with st.expander("🔍 What factors matter most? (Model Insights)"):
        st.plotly_chart(importance_chart(), use_container_width=True, config={"displayModeBar": False})

    with st.expander("📋 My Input vs Class Average"):
        bench_data = {
            "Factor":        list(FEATURE_LABELS.values()),
            "My Profile":    [study_hours, attendance, prev_avg, assign_rate, particip],
            "Class Average": [stats["means"][f] for f in FEATURES],
        }
        # Render as HTML table so text is always black
        rows_html = ""
        for factor, mine, avg in zip(bench_data["Factor"], bench_data["My Profile"], bench_data["Class Average"]):
            diff = mine - avg
            diff_colour = "#16a34a" if diff >= 0 else "#dc2626"
            diff_str    = f"+{diff:.1f}" if diff > 0 else f"{diff:.1f}"
            rows_html += (
                f'<tr>'
                f'<td style="padding:0.6rem 1rem;color:#0f172a;font-weight:600;border-bottom:1px solid #e2e8f0;">{factor}</td>'
                f'<td style="padding:0.6rem 1rem;color:#0f172a;text-align:center;border-bottom:1px solid #e2e8f0;font-weight:700;">{mine}</td>'
                f'<td style="padding:0.6rem 1rem;color:#64748b;text-align:center;border-bottom:1px solid #e2e8f0;">{avg}</td>'
                f'<td style="padding:0.6rem 1rem;color:{diff_colour};text-align:center;font-weight:700;border-bottom:1px solid #e2e8f0;">{diff_str}</td>'
                f'</tr>'
            )
        st.markdown(f"""
        <table style="width:100%;border-collapse:collapse;background:#fff;border-radius:10px;overflow:hidden;">
          <thead>
            <tr style="background:#eef2ff;">
              <th style="padding:0.65rem 1rem;color:#1e3a8a;text-align:left;font-size:0.78rem;text-transform:uppercase;letter-spacing:0.04em;">Factor</th>
              <th style="padding:0.65rem 1rem;color:#1e3a8a;text-align:center;font-size:0.78rem;text-transform:uppercase;letter-spacing:0.04em;">My Profile</th>
              <th style="padding:0.65rem 1rem;color:#1e3a8a;text-align:center;font-size:0.78rem;text-transform:uppercase;letter-spacing:0.04em;">Class Average</th>
              <th style="padding:0.65rem 1rem;color:#1e3a8a;text-align:center;font-size:0.78rem;text-transform:uppercase;letter-spacing:0.04em;">Difference</th>
            </tr>
          </thead>
          <tbody>{rows_html}</tbody>
        </table>""", unsafe_allow_html=True)
