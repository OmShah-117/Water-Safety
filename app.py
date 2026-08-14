import joblib
import pandas as pd
import streamlit as st

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AquaSense | Water Quality Predictor",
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
    st.error(
        f"⚠️ Could not load model file `water_quality_rf.pkl`. Error: {e}"
    )
    st.stop()


# ============================================================
# FEATURE DEFINITIONS & CATEGORIES
# ============================================================

# Internal dataset feature names (Order-sensitive!)
FEATURES = [
    "aluminium",
    "ammonia",
    "arsenic",
    "barium",
    "cadmium",
    "chloramine",
    "chromium",
    "copper",
    "flouride",  # Retained exact dataset spelling internally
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

# Clean display names + reference units
FEATURE_INFO = {
    "aluminium": {"label": "Aluminium", "unit": "mg/L", "ref": "0 – 0.20"},
    "ammonia": {"label": "Ammonia", "unit": "mg/L", "ref": "0 – 0.50"},
    "arsenic": {"label": "Arsenic", "unit": "mg/L", "ref": "0 – 0.010"},
    "barium": {"label": "Barium", "unit": "mg/L", "ref": "0 – 2.0"},
    "cadmium": {"label": "Cadmium", "unit": "mg/L", "ref": "0 – 0.003"},
    "chloramine": {"label": "Chloramine", "unit": "mg/L", "ref": "0 – 4.0"},
    "chromium": {"label": "Chromium", "unit": "mg/L", "ref": "0 – 0.050"},
    "copper": {"label": "Copper", "unit": "mg/L", "ref": "0 – 2.0"},
    "flouride": {"label": "Fluoride", "unit": "mg/L", "ref": "0 – 1.5"},
    "bacteria": {"label": "Bacteria", "unit": "CFU/100mL", "ref": "0"},
    "viruses": {"label": "Viruses", "unit": "units", "ref": "0"},
    "lead": {"label": "Lead", "unit": "mg/L", "ref": "0 – 0.010"},
    "nitrates": {"label": "Nitrates", "unit": "mg/L", "ref": "0 – 50"},
    "nitrites": {"label": "Nitrites", "unit": "mg/L", "ref": "0 – 3"},
    "mercury": {"label": "Mercury", "unit": "mg/L", "ref": "0 – 0.006"},
    "perchlorate": {"label": "Perchlorate", "unit": "µg/L", "ref": "Lab limit"},
    "radium": {"label": "Radium", "unit": "pCi/L", "ref": "Lab limit"},
    "selenium": {"label": "Selenium", "unit": "mg/L", "ref": "0 – 0.040"},
    "silver": {"label": "Silver", "unit": "mg/L", "ref": "0 – 0.10"},
    "uranium": {"label": "Uranium", "unit": "mg/L", "ref": "0 – 0.030"},
}

# Defaults
DEFAULT_VALUES = {
    "aluminium": 0.05,
    "ammonia": 0.05,
    "arsenic": 0.005,
    "barium": 0.5,
    "cadmium": 0.001,
    "chloramine": 1.0,
    "chromium": 0.01,
    "copper": 0.5,
    "flouride": 0.7,
    "bacteria": 0.0,
    "viruses": 0.0,
    "lead": 0.002,
    "nitrates": 10.0,
    "nitrites": 0.5,
    "mercury": 0.001,
    "perchlorate": 2.0,
    "radium": 1.0,
    "selenium": 0.01,
    "silver": 0.01,
    "uranium": 0.01,
}

# Grouping for clean UI
GROUPS = {
    "🧪 Metals & Heavy Elements": [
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
    "🧼 Disinfectants, Salts & Radiation": [
        "ammonia",
        "chloramine",
        "flouride",
        "nitrates",
        "nitrites",
        "perchlorate",
        "radium",
    ],
    "🧫 Biological Indicators": ["bacteria", "viruses"],
}


# ============================================================
# STYLING
# ============================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    div[data-testid="stWidgetLabel"] label {
        color: #f1f5f9 !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
    }
    
    div[data-baseweb="input"] {
        border-radius: 8px !important;
    }

    .hero-container {
        background: linear-gradient(135deg, #0f172a 0%, #0369a1 100%);
        color: white;
        padding: 2.2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 25px -5px rgba(3, 105, 161, 0.25);
    }

    .hero-title {
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.4rem;
        letter-spacing: -0.02em;
    }

    .hero-subtitle {
        font-size: 0.95rem;
        color: #bae6fd;
        max-width: 650px;
    }

    .metric-card {
        background: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.05);
    }
    
    .metric-title {
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        color: #94a3b8;
        letter-spacing: 0.05em;
    }

    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #f8fafc;
        margin-top: 0.2rem;
    }

    .ref-text {
        font-size: 0.78rem;
        color: #94a3b8;
        margin-top: -6px;
        margin-bottom: 14px;
    }

    .res-card {
        padding: 2rem;
        border-radius: 14px;
        text-align: center;
        margin-bottom: 1.5rem;
    }

    .res-safe {
        background-color: #052e16;
        border: 2px solid #16a34a;
        color: #4ade80;
    }

    .res-unsafe {
        background-color: #450a0a;
        border: 2px solid #dc2626;
        color: #fca5a5;
    }

    .res-header {
        font-size: 1.8rem;
        font-weight: 700;
    }

    .res-sub {
        font-size: 0.95rem;
        margin-top: 0.5rem;
    }

    div.stButton > button, div.stFormSubmitButton > button {
        background: linear-gradient(135deg, #0284c7 0%, #0369a1 100%);
        color: white !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
        border-radius: 10px !important;
        border: none !important;
        height: 3.2rem !important;
        transition: all 0.2s ease-in-out;
    }

    div.stButton > button:hover, div.stFormSubmitButton > button:hover {
        box-shadow: 0 4px 12px rgba(3, 105, 161, 0.35);
        transform: translateY(-1px);
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SIDEBAR / APP HEADER
# ============================================================

with st.sidebar:
    st.image(
        "https://img.icons8.com/fluency/96/water.png",
        width=64,
    )
    st.title("AquaSense Analytics")
    st.markdown(
        "Real-time water safety prediction engine powered by Random Forest Machine Learning."
    )

    st.divider()

    st.subheader("⚙️ System Specs")
    st.markdown("**Model Engine:** Random Forest Classifier")
    st.markdown("**Estimators:** 100 Decision Trees")
    st.markdown("**Evaluation Target:** `is_safe` (Binary)")
    st.markdown("**Features Monitored:** 20 Parameters")

    st.divider()
    st.caption("💧 AquaSense v2.5 · Water Diagnostics")


# HERO BANNER
st.markdown(
    """
    <div class="hero-container">
        <div class="hero-title">Water Sample Safety Assessor</div>
        <div class="hero-subtitle">
            Enter chemical, radiological, and biological laboratory metrics below to generate an immediate predictive safety evaluation.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# INPUT FORM WITH CATEGORIZED TABS
# ============================================================

inputs = {}

with st.form(key="water_analysis_form"):
    st.subheader("📋 Enter Water Sample Measurements")

    tab1, tab2, tab3 = st.tabs(list(GROUPS.keys()))
    tab_list = [tab1, tab2, tab3]

    for (group_name, feature_list), tab in zip(GROUPS.items(), tab_list):
        with tab:
            cols = st.columns(3)
            for idx, feature in enumerate(feature_list):
                col = cols[idx % 3]
                meta = FEATURE_INFO[feature]

                # SINGLE CLEAN NAME (NO CODE TAGS)
                label = meta["label"]

                with col:
                    inputs[feature] = st.number_input(
                        label=label,
                        min_value=0.0,
                        value=float(DEFAULT_VALUES.get(feature, 0.0)),
                        step=0.001,
                        format="%.4f",
                        key=f"input_{feature}",
                    )
                    st.markdown(
                        f"<div class='ref-text'>Unit: {meta['unit']} | Guideline: <b>{meta['ref']}</b></div>",
                        unsafe_allow_html=True,
                    )

    st.markdown("---")
    submit_btn = st.form_submit_button(
        label="⚡ Execute Safety Assessment", use_container_width=True
    )


# ============================================================
# PREDICTION & RESULTS SECTION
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

    st.subheader("📊 Assessment Output")

    res_col, stat_col1, stat_col2 = st.columns([2, 1, 1])

    with res_col:
        if is_safe:
            st.markdown(
                f"""
                <div class="res-card res-safe">
                    <div class="res-header">✅ Sample Classified as SAFE</div>
                    <div class="res-sub">Water parameter profile falls within predicted potable quality limits.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="res-card res-unsafe">
                    <div class="res-header">⚠️ Sample Classified as UNSAFE</div>
                    <div class="res-sub">Water parameter profile poses potential health or compliance hazards.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with stat_col1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Safe Confidence</div>
                <div class="metric-value" style="color: #4ade80;">{p_safe * 100:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with stat_col2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Unsafe Probability</div>
                <div class="metric-value" style="color: #fca5a5;">{p_unsafe * 100:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Confidence Breakdown")
    st.progress(
        p_safe,
        text=f"Model Certainty Index: {p_safe * 100:.1f}% Safe Probability",
    )

    st.info(
        "💡 **Notice:** Predictions are synthesized by an AI model trained on historical chemical profiles. Laboratory confirmation via standard methods (EPA / WHO) is strongly advised for regulatory decisions."
    )