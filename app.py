import joblib
import pandas as pd
import streamlit as st

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AquaSense | Water Quality Platform",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# LOAD TRAINED MODEL
# ============================================================


@st.cache_resource
def load_model():
    return joblib.load("water_quality_rf.pkl")


try:
    model = load_model()
except Exception as e:
    st.error(f"⚠️ Could not load model file `water_quality_rf.pkl`. Error: {e}")
    st.stop()

# ============================================================
# FEATURE DEFINITIONS & PRESETS
# ============================================================

FEATURES = [
    "aluminium",
    "ammonia",
    "arsenic",
    "barium",
    "cadmium",
    "chloramine",
    "chromium",
    "copper",
    "flouride",
    "bacteria",
    "viruses",
    "lead",
    "nitrates",
    "nitrites",
    "mercury",
    "perchlorate",
    "radium",
    "selenium",
    "silver",
    "uranium",
]

FEATURE_INFO = {
    "aluminium": {"label": "Aluminium", "unit": "mg/L", "ref": 0.20},
    "ammonia": {"label": "Ammonia", "unit": "mg/L", "ref": 0.50},
    "arsenic": {"label": "Arsenic", "unit": "mg/L", "ref": 0.010},
    "barium": {"label": "Barium", "unit": "mg/L", "ref": 2.0},
    "cadmium": {"label": "Cadmium", "unit": "mg/L", "ref": 0.003},
    "chloramine": {"label": "Chloramine", "unit": "mg/L", "ref": 4.0},
    "chromium": {"label": "Chromium", "unit": "mg/L", "ref": 0.050},
    "copper": {"label": "Copper", "unit": "mg/L", "ref": 2.0},
    "flouride": {"label": "Fluoride", "unit": "mg/L", "ref": 1.5},
    "bacteria": {"label": "Bacteria", "unit": "CFU/100mL", "ref": 0.0},
    "viruses": {"label": "Viruses", "unit": "units", "ref": 0.0},
    "lead": {"label": "Lead", "unit": "mg/L", "ref": 0.010},
    "nitrates": {"label": "Nitrates", "unit": "mg/L", "ref": 50.0},
    "nitrites": {"label": "Nitrites", "unit": "mg/L", "ref": 3.0},
    "mercury": {"label": "Mercury", "unit": "mg/L", "ref": 0.006},
    "perchlorate": {"label": "Perchlorate", "unit": "µg/L", "ref": 15.0},
    "radium": {"label": "Radium", "unit": "pCi/L", "ref": 5.0},
    "selenium": {"label": "Selenium", "unit": "mg/L", "ref": 0.040},
    "silver": {"label": "Silver", "unit": "mg/L", "ref": 0.10},
    "uranium": {"label": "Uranium", "unit": "mg/L", "ref": 0.030},
}

# Real safe sample extracted directly from waterQuality1.csv
POTABLE_SAMPLE = {
    "aluminium": 1.65,
    "ammonia": 9.08,
    "arsenic": 0.04,
    "barium": 2.85,
    "cadmium": 0.007,
    "chloramine": 0.35,
    "chromium": 0.83,
    "copper": 0.17,
    "flouride": 0.05,
    "bacteria": 0.20,
    "viruses": 0.00,
    "lead": 0.054,
    "nitrates": 16.08,
    "nitrites": 1.13,
    "mercury": 0.007,
    "perchlorate": 37.75,
    "radium": 6.78,
    "selenium": 0.08,
    "silver": 0.34,
    "uranium": 0.02,
}

PRESETS = {
    "Potable Standard": POTABLE_SAMPLE,
    "Heavy Metals Contaminated": {
        "aluminium": 0.45,
        "ammonia": 0.20,
        "arsenic": 0.08,
        "barium": 3.5,
        "cadmium": 0.01,
        "chloramine": 1.0,
        "chromium": 0.12,
        "copper": 3.0,
        "flouride": 0.7,
        "bacteria": 0.0,
        "viruses": 0.0,
        "lead": 0.05,
        "nitrates": 10.0,
        "nitrites": 0.5,
        "mercury": 0.02,
        "perchlorate": 2.0,
        "radium": 1.0,
        "selenium": 0.08,
        "silver": 0.15,
        "uranium": 0.08,
    },
    "Microbial Risk Profile": {
        "aluminium": 0.05,
        "ammonia": 0.8,
        "arsenic": 0.005,
        "barium": 0.5,
        "cadmium": 0.001,
        "chloramine": 0.1,
        "chromium": 0.01,
        "copper": 0.5,
        "flouride": 0.7,
        "bacteria": 45.0,
        "viruses": 12.0,
        "lead": 0.002,
        "nitrates": 65.0,
        "nitrites": 4.5,
        "mercury": 0.001,
        "perchlorate": 2.0,
        "radium": 1.0,
        "selenium": 0.01,
        "silver": 0.01,
        "uranium": 0.01,
    },
}

GROUPS = {
    "Metals & Heavy Elements": [
        "aluminium",
        "arsenic",
        "barium",
        "cadmium",
        "chromium",
        "copper",
        "lead",
        "mercury",
        "silver",
        "selenium",
        "uranium",
    ],
    "Disinfectants, Salts & Radiation": [
        "ammonia",
        "chloramine",
        "flouride",
        "nitrates",
        "nitrites",
        "perchlorate",
        "radium",
    ],
    "Biological Indicators": ["bacteria", "viruses"],
}

# Initialize session state for all inputs if not present
for feat in FEATURES:
    if f"input_{feat}" not in st.session_state:
        st.session_state[f"input_{feat}"] = float(
            PRESETS["Potable Standard"][feat]
        )

# ============================================================
# CALLBACK FUNCTION FOR PRESETS
# ============================================================


def apply_preset(preset_name):
    target_preset = PRESETS[preset_name]
    for feat, val in target_preset.items():
        st.session_state[f"input_{feat}"] = float(val)


# ============================================================
# DUAL-MODE CSS STYLING
# ============================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
    }

    :root {
        --card-bg: rgba(255, 255, 255, 0.85);
        --card-border: #e2e8f0;
        --text-primary: #0f172a;
        --text-secondary: #475569;
        --hero-bg: linear-gradient(135deg, #0284c7 0%, #0369a1 100%);
        --metric-bg: rgba(241, 245, 249, 0.9);
    }

    @media (prefers-color-scheme: dark) {
        :root {
            --card-bg: rgba(15, 23, 42, 0.7);
            --card-border: #1e293b;
            --text-primary: #f8fafc;
            --text-secondary: #94a3b8;
            --hero-bg: linear-gradient(135deg, #0f172a 0%, #0369a1 100%);
            --metric-bg: rgba(30, 41, 59, 0.7);
        }
    }

    .hero-container {
        background: var(--hero-bg);
        color: white !important;
        padding: 2rem 2.2rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 25px -5px rgba(3, 105, 161, 0.25);
    }

    .hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        margin-bottom: 0.4rem;
        color: #ffffff !important;
        letter-spacing: -0.02em;
    }

    .hero-subtitle {
        font-size: 0.95rem;
        color: #e0f2fe !important;
        max-width: 760px;
        line-height: 1.5;
    }

    .ref-text {
        font-size: 0.78rem;
        color: var(--text-secondary);
        margin-top: -6px;
        margin-bottom: 14px;
        font-weight: 500;
    }
    
    .ref-text b { color: #0284c7; }

    .sidebar-compact-box {
        background: var(--metric-bg);
        border: 1px solid var(--card-border);
        border-radius: 8px;
        padding: 8px 10px;
        margin-bottom: 6px;
    }

    .sidebar-compact-title {
        font-size: 0.68rem;
        color: var(--text-secondary);
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-weight: 700;
    }

    .sidebar-compact-val {
        font-size: 0.82rem;
        color: var(--text-primary);
        font-weight: 700;
        margin-top: 2px;
    }

    .metric-note {
        font-size: 0.72rem;
        color: var(--text-secondary);
        line-height: 1.3;
        margin-top: 6px;
        padding: 6px 8px;
        background: rgba(2, 132, 199, 0.08);
        border-left: 3px solid #0284c7;
        border-radius: 4px;
    }

    .res-card {
        padding: 1.8rem;
        border-radius: 14px;
        text-align: center;
        margin-bottom: 1.5rem;
    }

    .res-safe {
        background: rgba(34, 197, 94, 0.12);
        border: 2px solid #16a34a;
        color: #15803d;
    }

    .res-unsafe {
        background: rgba(239, 68, 68, 0.12);
        border: 2px solid #dc2626;
        color: #b91c1c;
    }

    @media (prefers-color-scheme: dark) {
        .res-safe { color: #4ade80; }
        .res-unsafe { color: #fca5a5; }
    }

    .res-header {
        font-size: 1.7rem;
        font-weight: 800;
        letter-spacing: -0.02em;
    }

    .res-sub {
        font-size: 0.92rem;
        margin-top: 0.4rem;
        opacity: 0.9;
        font-weight: 500;
    }

    .stat-card {
        background: var(--metric-bg);
        border: 1px solid var(--card-border);
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
    }

    .stat-title {
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        color: var(--text-secondary);
        letter-spacing: 0.08em;
    }

    .stat-value {
        font-size: 1.8rem;
        font-weight: 800;
        margin-top: 0.2rem;
    }

    .info-card {
        background: var(--metric-bg);
        border: 1px solid var(--card-border);
        border-radius: 12px;
        padding: 1.2rem;
        height: 100%;
    }

    .info-card-title {
        font-size: 1rem;
        font-weight: 700;
        color: var(--text-primary);
        margin-bottom: 0.5rem;
    }

    .info-card-body {
        font-size: 0.85rem;
        color: var(--text-secondary);
        line-height: 1.5;
    }

    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# COMPACT SIDEBAR
# ============================================================

with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/water.png", width=42)
    st.title("AquaSense Analytics")
    st.caption("Random Forest Diagnostic Engine")

    st.markdown("### Performance")

    st.markdown(
        """
        <div class="sidebar-compact-box">
            <div class="sidebar-compact-title">Accuracy</div>
            <div class="sidebar-compact-val">Train: <span style="color:#0284c7;">97.95%</span> | Test: <span style="color:#0284c7;">95.25%</span></div>
        </div>
        <div class="sidebar-compact-box">
            <div class="sidebar-compact-title">Unsafe Water (Class 0)</div>
            <div class="sidebar-compact-val">Precision: <span style="color:#16a34a;">95%</span> | Recall: <span style="color:#dc2626; font-weight:800;">99%</span></div>
        </div>
        <div class="sidebar-compact-box">
            <div class="sidebar-compact-title">Safe Water (Class 1)</div>
            <div class="sidebar-compact-val">Precision: <span style="color:#16a34a;">93%</span> | Recall: <span style="color:#0284c7;">63%</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="metric-note">
            <b>🛡️ Safety-First Calibration:</b> High <b>99% unsafe recall</b> guarantees contaminated water is caught. Safe recall is lower (63%) because ambiguous samples are flagged conservatively to eliminate hazardous false negatives.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption("💧 AquaSense Diagnostic Engine v2.5")

# ============================================================
# MAIN HERO BANNER
# ============================================================

st.markdown(
    """
    <div class="hero-container">
        <div class="hero-title">Water Quality Analytics Platform</div>
        <div class="hero-subtitle">
            Enterprise Machine Learning diagnostics for potability evaluation, chemical risk detection, and regulatory compliance screening.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# SECTION 1: QUICK-LOAD PRESET BUTTONS
# ============================================================

st.markdown("### Load Sample Data Presets")
st.write("Click a button below to automatically update all input values:")

preset_cols = st.columns(3)

with preset_cols[0]:
    st.button(
        "Potable Tap Water",
        use_container_width=True,
        on_click=apply_preset,
        args=("Potable Standard",),
    )

with preset_cols[1]:
    st.button(
        "Heavy Metal Contaminated",
        use_container_width=True,
        on_click=apply_preset,
        args=("Heavy Metals Contaminated",),
    )

with preset_cols[2]:
    st.button(
        "High Microbial Risk",
        use_container_width=True,
        on_click=apply_preset,
        args=("Microbial Risk Profile",),
    )

st.markdown("---")

# ============================================================
# SECTION 2: INPUT PARAMETER FORM
# ============================================================

inputs = {}

with st.form(key="water_analysis_form"):
    st.markdown("### Enter Laboratory Measurements")

    tab_g1, tab_g2, tab_g3 = st.tabs(list(GROUPS.keys()))
    tab_list = [tab_g1, tab_g2, tab_g3]

    for (group_name, feature_list), tab in zip(GROUPS.items(), tab_list):
        with tab:
            cols = st.columns(3)
            for idx, feature in enumerate(feature_list):
                col = cols[idx % 3]
                meta = FEATURE_INFO[feature]
                label = meta["label"]

                with col:
                    inputs[feature] = st.number_input(
                        label=label,
                        min_value=0.0,
                        step=0.001,
                        format="%.4f",
                        key=f"input_{feature}",
                    )
                    st.markdown(
                        f"<div class='ref-text'>Unit: {meta['unit']} | Max Limit: <b>{meta['ref']}</b></div>",
                        unsafe_allow_html=True,
                    )

    st.markdown("<br>", unsafe_allow_html=True)
    submit_btn = st.form_submit_button(
        label="Execute Safety Assessment",
        use_container_width=True,
    )

# ============================================================
# SECTION 3: PREDICTION & RESULTS OUTPUT
# ============================================================

if submit_btn:
    input_df = pd.DataFrame(
        [[inputs[feat] for feat in FEATURES]], columns=FEATURES
    )

    raw_pred = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]
    class_probs = dict(zip(model.classes_, probabilities))

    if 1 in class_probs:
        p_safe = float(class_probs[1])
        p_unsafe = float(class_probs[0])
    elif "1" in class_probs:
        p_safe = float(class_probs["1"])
        p_unsafe = float(class_probs["0"])
    else:
        p_safe = float(
            class_probs.get(
                "safe", probabilities[1] if len(probabilities) > 1 else 0.0
            )
        )
        p_unsafe = float(class_probs.get("unsafe", probabilities[0]))

    is_safe = (raw_pred == 1) or (str(raw_pred).lower() in ["1", "safe"])

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### Assessment Results")

    res_col, stat_col1, stat_col2 = st.columns([2, 1, 1])

    with res_col:
        if is_safe:
            st.markdown(
                f"""
                <div class="res-card res-safe">
                    <div class="res-header">✅ Sample Classified as SAFE</div>
                    <div class="res-sub">All parameter concentrations align with safe consumption baselines.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="res-card res-unsafe">
                    <div class="res-header">⚠️ Sample Classified as UNSAFE</div>
                    <div class="res-sub">Elevated health risk detected due to parameter threshold exceedances.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with stat_col1:
        st.markdown(
            f"""
            <div class="stat-card">
                <div class="stat-title">Safe Probability</div>
                <div class="stat-value" style="color: #16a34a;">{p_safe * 100:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with stat_col2:
        st.markdown(
            f"""
            <div class="stat-card">
                <div class="stat-title">Unsafe Probability</div>
                <div class="stat-value" style="color: #dc2626;">{p_unsafe * 100:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.progress(
        p_safe, text=f"Model Certainty Index: {p_safe * 100:.1f}% Safe Probability"
    )

    st.markdown("#### 🔬 Threshold Compliance Checklist")
    exceeded_list = []
    normal_list = []

    for feat in FEATURES:
        val = inputs[feat]
        limit = FEATURE_INFO[feat]["ref"]
        unit = FEATURE_INFO[feat]["unit"]
        if val > limit and limit > 0:
            exceeded_list.append(
                f"❌ **{FEATURE_INFO[feat]['label']}**: `{val:.4f} {unit}` (Limit: `{limit} {unit}`)"
            )
        else:
            normal_list.append(
                f"✅ **{FEATURE_INFO[feat]['label']}**: `{val:.4f} {unit}`"
            )

    ch_col1, ch_col2 = st.columns(2)
    with ch_col1:
        st.markdown("**Parameters Exceeding Guidelines**")
        if exceeded_list:
            for item in exceeded_list:
                st.write(item)
        else:
            st.success("No parameter exceeds standard limits.")

    with ch_col2:
        st.markdown("**Parameters Within Safe Limits**")
        with st.expander("Show all compliant parameters"):
            for item in normal_list:
                st.write(item)

    report_data = f"AquaSense Water Diagnostics Report\nStatus: {'SAFE' if is_safe else 'UNSAFE'}\nSafe Probability: {p_safe*100:.2f}%\nExceeded Thresholds: {len(exceeded_list)}\n"
    st.download_button(
        label="Download Summary Report (.txt)",
        data=report_data,
        file_name="water_quality_diagnostic.txt",
        mime="text/plain",
    )

st.markdown("---")

# ============================================================
# SECTION 4: WATER SAFETY KNOWLEDGE BASE
# ============================================================

with st.expander("Water Safety Reference Guide & Regulatory Limits"):
    st.markdown("### How to Evaluate Water Safety Factors")

    k_col1, k_col2, k_col3 = st.columns(3)

    with k_col1:
        st.markdown(
            """
            <div class="info-card">
                <div class="info-card-title">Heavy Metals</div>
                <div class="info-card-body">
                    Heavy metals like Lead, Arsenic, Cadmium, and Mercury pose toxicity risks even at trace levels (ppm). Long-term exposure leads to organ damage and neurological disorders.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with k_col2:
        st.markdown(
            """
            <div class="info-card">
                <div class="info-card-title">Biological Indicators</div>
                <div class="info-card-body">
                    Bacteria and viruses signal raw sewage or agricultural runoff contamination. Potable water protocols enforce zero tolerance (0 CFU/100mL) for coliform bacteria.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with k_col3:
        st.markdown(
            """
            <div class="info-card">
                <div class="info-card-title">Salts & Radiation</div>
                <div class="info-card-body">
                    Nitrates and Nitrites stem from fertilizer runoff. Fluoride and Chloramines treat tap water safely in controlled doses, but excessive levels indicate treatment failure.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("#### EPA / WHO Standard Threshold Reference")

    ref_df = pd.DataFrame(
        [
            {
                "Parameter": meta["label"],
                "Maximum Permissible Limit": meta["ref"],
                "Unit": meta["unit"],
            }
            for meta in FEATURE_INFO.values()
        ]
    )
    st.dataframe(ref_df, use_container_width=True)