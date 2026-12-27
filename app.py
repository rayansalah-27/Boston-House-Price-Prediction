import streamlit as st
import pandas as pd
import numpy as np
import joblib

from pathlib import Path


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Boston | House Price Predictor",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. CUSTOM CSS - ADVANCED INTERFACE
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --navy: #0F2740;
    --navy-light: #1A3A57;
    --navy-deep: #0A1B2E;
    --teal: #2A9D8F;
    --teal-bright: #35B8A7;
    --teal-dark: #217D73;
    --pale-blue: #E8F2F5;
    --background: #F5F7FA;
    --white: #FFFFFF;
    --text: #1E2F42;
    --muted: #6B7C92;
    --border: #E2E9EF;
}

@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(24px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes fadeIn {
    from { opacity: 0; }
    to { opacity: 1; }
}

@keyframes gradientShift {
    0%, 100% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
}

@keyframes floatOrb {
    0%, 100% { transform: translate(0, 0) scale(1); }
    50% { transform: translate(30px, -30px) scale(1.1); }
}

@keyframes shimmer {
    0% { background-position: -200% 0; }
    100% { background-position: 200% 0; }
}

@keyframes slideIn {
    from { opacity: 0; transform: translateX(-12px); }
    to { opacity: 1; transform: translateX(0); }
}

.stApp {
    background: var(--background);
    font-family: 'DM Sans', sans-serif;
    color: var(--text);
}

.block-container {
    max-width: 1450px;
    padding: 2rem 3rem 3rem;
    animation: fadeIn 0.6s ease-out;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0F2740 0%, #16324D 50%, #0F2740 100%);
    border-right: 1px solid #29465D;
    box-shadow: 4px 0 24px rgba(15, 39, 64, 0.1);
}

section[data-testid="stSidebar"] * {
    color: #EEF4F8;
}

section[data-testid="stSidebar"] p {
    color: #CBD8E2;
}

section[data-testid="stSidebar"] hr {
    border-color: #38536A;
}

h1, h2, h3 {
    font-family: 'Manrope', sans-serif !important;
    color: var(--navy) !important;
}

h3 {
    font-size: 17px !important;
    font-weight: 700 !important;
}

p {
    color: #586B7F;
    line-height: 1.65;
}

.hero {
    position: relative;
    background: linear-gradient(115deg, #0F2740 0%, #1A3A57 45%, #1F5F62 100%);
    background-size: 220% 220%;
    animation: gradientShift 14s ease infinite;
    padding: 44px 48px;
    border-radius: 24px;
    margin-bottom: 34px;
    border: 1px solid #35566D;
    overflow: hidden;
    box-shadow: 0 14px 44px rgba(15, 39, 64, 0.20);
}

.hero-orb {
    position: absolute;
    border-radius: 50%;
    filter: blur(45px);
    opacity: 0.5;
    pointer-events: none;
}

.hero-orb-1 {
    width: 280px;
    height: 280px;
    background: #2A9D8F;
    top: -90px;
    right: -40px;
    animation: floatOrb 10s ease-in-out infinite;
}

.hero-orb-2 {
    width: 220px;
    height: 220px;
    background: #35B8A7;
    bottom: -70px;
    left: -40px;
    animation: floatOrb 13s ease-in-out infinite reverse;
}

.hero-content {
    position: relative;
    z-index: 2;
}

.hero-label {
    color: #87D4C7;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2.5px;
    text-transform: uppercase;
}

.hero-title {
    color: #FFFFFF !important;
    font-family: 'Manrope', sans-serif;
    font-size: 38px;
    font-weight: 800;
    letter-spacing: -1.2px;
    margin: 14px 0;
    line-height: 1.15;
}

.hero-description {
    color: #D9E5EC !important;
    font-size: 14.5px;
    max-width: 680px;
    line-height: 1.85;
}

.hero-tag {
    display: inline-block;
    padding: 8px 14px;
    margin: 14px 7px 0 0;
    border: 1px solid #607D8D;
    border-radius: 20px;
    background: #FFFFFF12;
    backdrop-filter: blur(8px);
    -webkit-backdrop-filter: blur(8px);
    color: #F0F5F8;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: .7px;
    transition: all 0.3s ease;
}

.hero-tag:hover {
    background: #FFFFFF22;
    border-color: #87D4C7;
    transform: translateY(-3px);
}

.section-header {
    color: var(--navy);
    font-family: 'Manrope', sans-serif;
    font-weight: 800;
    font-size: 20px;
    margin-top: 22px;
    margin-bottom: 5px;
    display: flex;
    align-items: center;
    gap: 12px;
    animation: slideIn 0.4s ease-out;
}

.section-header::before {
    content: '';
    width: 4px;
    height: 22px;
    background: linear-gradient(180deg, var(--teal), var(--teal-bright));
    border-radius: 4px;
}

.section-description {
    color: var(--muted);
    font-size: 13px;
    margin-bottom: 20px;
    padding-left: 16px;
}

div[data-testid="stMetric"] {
    position: relative;
    background: linear-gradient(135deg, #FFFFFF 0%, #F9FCFD 100%);
    border: 1px solid var(--border);
    border-top: 3px solid var(--teal);
    padding: 22px;
    border-radius: 16px;
    box-shadow: 0 4px 16px rgba(23, 50, 77, 0.06);
    transition: all 0.35s cubic-bezier(0.4, 0, 0.2, 1);
    overflow: hidden;
    animation: fadeInUp 0.6s ease-out;
}

div[data-testid="stMetric"]::before {
    content: '';
    position: absolute;
    top: 0;
    left: 0;
    width: 100%;
    height: 3px;
    background: linear-gradient(90deg, var(--teal), var(--teal-bright), #87D4C7, var(--teal));
    background-size: 200% 100%;
    animation: shimmer 3.5s linear infinite;
}

div[data-testid="stMetric"]:hover {
    transform: translateY(-5px);
    box-shadow: 0 14px 32px rgba(23, 50, 77, 0.14);
    border-color: #C7D9E4;
}

div[data-testid="stMetricLabel"] {
    color: var(--muted);
    font-weight: 700;
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 0.7px;
}

div[data-testid="stMetricValue"] {
    color: var(--navy);
    font-family: 'Manrope', sans-serif;
    font-weight: 800;
    font-size: 30px;
    letter-spacing: -0.5px;
}

div[data-testid="stNumberInput"],
div[data-testid="stSelectbox"] {
    margin-bottom: 14px;
}

.stNumberInput label,
.stSelectbox label {
    color: #52667A !important;
    font-size: 12px !important;
    font-weight: 700 !important;
    letter-spacing: 0.35px;
}

.stNumberInput input {
    background: #FFFFFF !important;
    border: 1px solid #DDE6ED !important;
    border-radius: 10px !important;
    color: var(--navy) !important;
    transition: all 0.2s ease;
}

div[data-baseweb="select"] > div {
    background: #FFFFFF !important;
    border-color: #DDE6ED !important;
    border-radius: 10px !important;
    color: var(--navy) !important;
    transition: all 0.2s ease;
}

.stNumberInput input:focus,
div[data-baseweb="select"]:focus-within {
    border-color: var(--teal) !important;
    box-shadow: 0 0 0 3px rgba(42, 157, 143, 0.14) !important;
}

.stButton > button[kind="primary"] {
    position: relative;
    background: linear-gradient(135deg, var(--teal) 0%, var(--teal-bright) 100%);
    color: #FFFFFF;
    border: none;
    border-radius: 12px;
    min-height: 56px;
    font-weight: 700;
    font-size: 14.5px;
    letter-spacing: 0.6px;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    box-shadow: 0 6px 20px rgba(42, 157, 143, 0.30);
    overflow: hidden;
}

.stButton > button[kind="primary"]::before {
    content: '';
    position: absolute;
    top: 0;
    left: -100%;
    width: 100%;
    height: 100%;
    background: linear-gradient(90deg, transparent, rgba(255,255,255,0.35), transparent);
    transition: left 0.7s ease;
}

.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, var(--teal-dark) 0%, var(--teal) 100%);
    color: #FFFFFF;
    border: none;
    transform: translateY(-3px);
    box-shadow: 0 12px 30px rgba(42, 157, 143, 0.42);
}

.stButton > button[kind="primary"]:hover::before {
    left: 100%;
}

.stButton > button[kind="primary"]:active {
    transform: translateY(-1px);
}

.result-panel {
    position: relative;
    background: linear-gradient(120deg, #0F2740 0%, #1A3A57 50%, #1F5F62 100%);
    background-size: 220% 220%;
    animation: gradientShift 9s ease infinite;
    border: 1px solid #365B70;
    border-radius: 20px;
    padding: 34px 38px;
    color: #FFFFFF;
    margin: 24px 0;
    overflow: hidden;
    box-shadow: 0 16px 44px rgba(15, 39, 64, 0.28);
}

.result-panel::before {
    content: '';
    position: absolute;
    width: 320px;
    height: 320px;
    background: radial-gradient(circle, rgba(42, 157, 143, 0.35) 0%, transparent 70%);
    top: -110px;
    right: -80px;
    pointer-events: none;
}

.result-panel::after {
    content: '';
    position: absolute;
    width: 220px;
    height: 220px;
    background: radial-gradient(circle, rgba(53, 184, 167, 0.25) 0%, transparent 70%);
    bottom: -90px;
    left: -60px;
    pointer-events: none;
}

.result-label {
    position: relative;
    z-index: 2;
    color: #A5DDD2;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
}

.result-value {
    position: relative;
    z-index: 2;
    color: #FFFFFF;
    font-family: 'Manrope', sans-serif;
    font-size: 44px;
    font-weight: 800;
    margin: 14px 0;
    letter-spacing: -1.2px;
    animation: fadeInUp 0.6s ease-out;
}

.result-note {
    position: relative;
    z-index: 2;
    color: #D6E4EA;
    font-size: 12.5px;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
    animation: fadeInUp 0.4s ease-out;
}

div[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 13px;
    box-shadow: 0 2px 10px rgba(23, 50, 77, 0.04);
    transition: all 0.25s ease;
}

div[data-testid="stExpander"]:hover {
    box-shadow: 0 8px 22px rgba(23, 50, 77, 0.10);
}

div[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid var(--border);
}

hr {
    border: none;
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--border), transparent);
    margin: 30px 0;
}

.footer {
    padding: 26px 0 8px;
    text-align: center;
    color: #8291A1;
    font-size: 12px;
    line-height: 1.9;
}

.footer strong {
    color: var(--navy);
    letter-spacing: 1.5px;
    font-size: 12px;
}

.brand-header {
    padding: 18px 8px 24px 8px;
    border-bottom: 1px solid #38536A;
    margin-bottom: 22px;
}

.brand-title {
    font-family: 'Manrope', sans-serif;
    font-size: 28px;
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: -1px;
}

.brand-subtitle {
    font-size: 10px;
    color: #A7C5CF;
    letter-spacing: 2.5px;
    font-weight: 700;
    margin-top: 6px;
}

.brand-accent {
    width: 38px;
    height: 3px;
    background: linear-gradient(90deg, var(--teal), var(--teal-bright));
    border-radius: 5px;
    margin-top: 15px;
}

.sidebar-card {
    background: #25465F;
    border: 1px solid #45647A;
    border-radius: 12px;
    padding: 14px;
    color: #D5E2EC;
    font-size: 12px;
    line-height: 1.7;
    transition: all 0.3s ease;
}

.sidebar-card:hover {
    border-color: var(--teal);
    background: #2A4D68;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. LOAD TRAINED MODEL
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "outputs"
    / "models"
    / "boston_house_price_model.joblib"
)


@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    bundle = joblib.load(MODEL_PATH)

    model = bundle["model"]

    feature_columns = bundle["feature_columns"]

    return model, feature_columns


try:

    model, FEATURE_COLUMNS = load_model()

except Exception as error:

    st.error(f"Model loading error: {error}")

    st.stop()


# =====================================================
# 4. SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("""<div class="brand-header"><div class="brand-title">🏡 Boston</div><div class="brand-subtitle">HOUSE INTELLIGENCE</div><div class="brand-accent"></div></div>""", unsafe_allow_html=True)

    st.markdown("### PROJECT OVERVIEW")

    st.markdown("""
    **Project**

    Boston House Price Prediction

    **Algorithm**

    Multiple Linear Regression

    **Learning Type**

    Supervised Learning

    **Task**

    Regression

    **Input Features**

    12 Variables

    **Target**

    PRICE
    """)

    st.markdown("---")

    st.markdown("### MODEL PERFORMANCE")

    st.markdown("""
    **R² Score:** 0.6894

    **MAE:** 3.1114

    **RMSE:** 4.7726
    """)

    st.markdown("---")

    st.markdown("""<div class="sidebar-card">An educational Machine Learning project using historical Boston Housing data.</div>""", unsafe_allow_html=True)


# =====================================================
# 5. HERO SECTION
# =====================================================

st.markdown("""<div class="hero"><div class="hero-orb hero-orb-1"></div><div class="hero-orb hero-orb-2"></div><div class="hero-content"><div class="hero-label">BOSTON HOUSING ANALYTICS</div><div class="hero-title">House Price Prediction</div><div class="hero-description">An intelligent prediction interface powered by Machine Learning. Explore housing characteristics and generate historical property value estimates.</div><div><span class="hero-tag">MULTIPLE LINEAR REGRESSION</span><span class="hero-tag">12 INPUT FEATURES</span><span class="hero-tag">PYTHON · SCIKIT-LEARN</span></div></div></div>""", unsafe_allow_html=True)


# =====================================================
# 6. MODEL OVERVIEW
# =====================================================

st.markdown(
    '<div class="section-header">Model Overview</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Performance information from model evaluation.'
    '</div>',
    unsafe_allow_html=True
)


overview1, overview2, overview3 = st.columns(3)


with overview1:

    st.metric(
        label="R² Score",
        value="68.94%",
        help="Variance explained on the held-out test split."
    )


with overview2:

    st.metric(
        label="Mean Absolute Error",
        value="3.1114",
        help="Average absolute prediction error in dataset units."
    )


with overview3:

    st.metric(
        label="RMSE",
        value="4.7726",
        help="Root mean squared prediction error."
    )


st.divider()


# =====================================================
# 7. PROPERTY INFORMATION
# =====================================================

st.markdown(
    '<div class="section-header">Property Information</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Enter the required property and neighborhood '
    'characteristics to generate a prediction.'
    '</div>',
    unsafe_allow_html=True
)


col1, col2, col3 = st.columns(3, gap="large")


# =====================================================
# COLUMN 1: LOCATION & ENVIRONMENT
# =====================================================

with col1:

    st.markdown("### 📍 Location & Environment")

    crim = st.number_input(
        "Crime Rate (CRIM)",
        min_value=0.0,
        value=0.00632,
        format="%.5f"
    )

    zn = st.number_input(
        "Residential Land (ZN)",
        min_value=0.0,
        max_value=100.0,
        value=18.0
    )

    indus = st.number_input(
        "Industrial Land (INDUS)",
        min_value=0.0,
        value=2.31
    )

    chas = st.selectbox(
        "Charles River (CHAS)",
        options=[0, 1],
        format_func=lambda x:
            "Yes (1)" if x == 1 else "No (0)"
    )


# =====================================================
# COLUMN 2: PROPERTY FEATURES
# =====================================================

with col2:

    st.markdown("### 🏠 Property Features")

    nox = st.number_input(
        "Nitric Oxide (NOX)",
        min_value=0.0,
        max_value=1.0,
        value=0.538,
        format="%.3f"
    )

    rm = st.number_input(
        "Average Rooms (RM)",
        min_value=0.0,
        value=6.575,
        format="%.3f"
    )

    age = st.number_input(
        "Building Age (AGE)",
        min_value=0.0,
        max_value=100.0,
        value=65.2
    )

    dis = st.number_input(
        "Distance to Employment Centres (DIS)",
        min_value=0.0,
        value=4.0900,
        format="%.4f"
    )


# =====================================================
# COLUMN 3: ECONOMIC FEATURES
# =====================================================

with col3:

    st.markdown("### 📊 Economic Features")

    rad = st.selectbox(
        "Highway Accessibility (RAD)",
        options=[1, 2, 3, 4, 5, 6, 7, 8, 24],
        index=0
    )

    tax = st.number_input(
        "Property Tax (TAX)",
        min_value=0.0,
        value=296.0
    )

    ptratio = st.number_input(
        "Pupil-Teacher Ratio (PTRATIO)",
        min_value=0.0,
        value=15.3
    )

    lstat = st.number_input(
        "LSTAT",
        min_value=0.0,
        max_value=100.0,
        value=4.98
    )


# =====================================================
# 8. PREDICTION BUTTON
# =====================================================

st.markdown("<br>", unsafe_allow_html=True)


button_col1, button_col2, button_col3 = st.columns(
    [1, 2, 1]
)


with button_col2:

    predict_clicked = st.button(
        "✦  GENERATE HOUSE PRICE PREDICTION",
        type="primary",
        use_container_width=True
    )


# =====================================================
# 9. GENERATE PREDICTION
# =====================================================

if predict_clicked:

    input_data = {

        "CRIM": crim,
        "ZN": zn,
        "INDUS": indus,
        "CHAS": chas,
        "NOX": nox,
        "RM": rm,
        "AGE": age,
        "DIS": dis,
        "RAD": rad,
        "TAX": tax,
        "PTRATIO": ptratio,
        "LSTAT": lstat

    }

    try:

        input_df = pd.DataFrame(
            [input_data],
            columns=FEATURE_COLUMNS
        )

        if not np.isfinite(
            input_df.to_numpy(dtype=float)
        ).all():

            st.error(
                "Please provide valid numerical inputs."
            )

            st.stop()

        prediction = float(
            model.predict(input_df)[0]
        )

        st.session_state["prediction_result"] = {
            "prediction": prediction,
            "input": input_data
        }

    except Exception as error:

        st.error(
            f"Prediction failed: {error}"
        )


# =====================================================
# 10. DISPLAY PREDICTION RESULTS
# =====================================================

if "prediction_result" in st.session_state:

    result = st.session_state["prediction_result"]

    prediction = result["prediction"]

    submitted_data = result["input"]

    st.divider()

    st.markdown(
        '<div class="section-header">Prediction Results</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">'
        'Your model-generated historical house value estimate.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="result-panel"><div class="result-label">ESTIMATED HISTORICAL HOUSE VALUE</div><div class="result-value">${prediction * 1000:,.2f}</div><div class="result-note">Model output: {prediction:.4f} thousand dollars</div></div>',
        unsafe_allow_html=True
    )

    result1, result2 = st.columns(2)

    with result1:

        st.metric(
            "Model Prediction",
            f"{prediction:.4f}"
        )

    with result2:

        st.metric(
            "Estimated Value",
            f"${prediction * 1000:,.2f}"
        )

    if prediction < 0:

        st.error(
            "Negative prediction detected. "
            "This is a limitation of ordinary Linear Regression."
        )

    elif prediction >= 50:

        st.warning(
            "The prediction reaches or exceeds "
            "the historical dataset's upper target cap."
        )

    else:

        st.success(
            "Prediction generated successfully."
        )

    with st.expander("View Submitted Property Information"):

        result_df = pd.DataFrame(
            [submitted_data],
            columns=FEATURE_COLUMNS
        )

        st.dataframe(
            result_df.T.rename(
                columns={0: "Input Value"}
            ),
            use_container_width=True
        )


# =====================================================
# 11. ABOUT THIS MODEL
# =====================================================

st.divider()

st.markdown(
    '<div class="section-header">About This Model</div>',
    unsafe_allow_html=True
)


about_col1, about_col2 = st.columns(2)


with about_col1:

    st.write(
        """
        This application uses a trained Multiple
        Linear Regression model to estimate historical
        Boston housing values from 12 input features.
        """
    )


with about_col2:

    st.write(
        """
        The model was developed using Python, Pandas,
        NumPy and Scikit-learn, with Streamlit providing
        the interactive application interface.
        """
    )


# =====================================================
# 12. FOOTER
# =====================================================

st.markdown("---")

st.markdown(
    """<div class="footer"><strong>BOSTON HOUSE INTELLIGENCE</strong><br>Machine Learning Project · Multiple Linear Regression<br><br>Educational use only. The Boston Housing dataset is historical and its PRICE target was capped at 50. Predictions are not current property valuations or professional appraisals.</div>""",
    unsafe_allow_html=True
)