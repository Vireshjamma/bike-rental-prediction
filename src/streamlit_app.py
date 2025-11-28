# ============================================================
# PREMIUM STREAMLIT DASHBOARD — BIKE RENTAL PREDICTION
# Clean UI • Sidebar Navigation • Professional Layout
# ============================================================

import streamlit as st
import pandas as pd
import os
from main import load_model, predict

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Bike Rental Dashboard",
    page_icon="🚴",
    layout="wide"
)

# ============================================================
# GLOBAL STYLING (PREMIUM LOOK)
# ============================================================

st.markdown("""
<style>

html, body, [class*="css"] {
    font-family: 'Segoe UI', sans-serif;
}

/* Section Titles */
.section-title {
    font-size: 1.8rem;
    font-weight: 700;
    color: #1A3C57;
    margin-top: 20px;
    margin-bottom: 5px;
}

.sub-text {
    font-size: 0.95rem;
    color: #4A4A4A;
    margin-bottom: 15px;
}

/* Best Model Card */
.best-model-card {
    background: #F0F7FF;
    padding: 22px;
    border-radius: 10px;
    border-left: 6px solid #1E90FF;
    margin-top: 12px;
}

/* Prediction Card */
.predict-card {
    background: #F8FBFF;
    padding: 20px;
    border: 1px solid #E0ECF8;
    border-radius: 10px;
    margin-top: 12px;
}

</style>
""", unsafe_allow_html=True)



# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EVAL_FILE = os.path.join(BASE_DIR, "evaluation_results", "evaluation_results.csv")
MODEL_DIR = os.path.join(BASE_DIR, "saved_models")

if not os.path.exists(EVAL_FILE):
    st.error("❌ evaluation_results.csv missing. Run evaluation.py.")
    st.stop()

df_eval = pd.read_csv(EVAL_FILE)

# Best model
best_row = df_eval.loc[df_eval["R²"].idxmax()]
best_model = best_row["Model"]
model = load_model(best_model + ".joblib")

# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("📂 Dashboard Menu")
page = st.sidebar.radio(
    "Navigate",
    ["🏠 Home", "📄 Model Summary", "🏆 Best Model", "📊 Comparison Charts", "🔮 Prediction Tool"]
)

st.sidebar.markdown("---")
st.sidebar.caption("Developed by **Viresh Jamma**")

# ============================================================
# PAGE: HOME
# ============================================================

if page == "🏠 Home":
    st.markdown("<h1 class='section-title'>🚴 Bike Rental Prediction System</h1>", unsafe_allow_html=True)
    st.markdown("""
    <div class='sub-text'>
    A complete machine learning solution built using **NumPy-only models** (no sklearn).
    This dashboard provides insights, model comparisons, and real-time predictions
    based on 12 carefully selected features from the Bike Sharing Dataset.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    ### 📘 Key Highlights
    - End-to-end custom ML pipeline  
    - Models: Linear Regression, Decision Tree, Random Forest, Gradient Boosting  
    - 12 important features (weather + time + registered users)  
    - Evaluation metrics: R², RMSE, MSE  
    - Dashboard selects the **best-performing model automatically**  
    """)

    st.markdown("### 📊 Dataset Info")
    st.info("The dataset contains hourly bike rentals for years **2011–2012**.")


# ============================================================
# PAGE: MODEL SUMMARY
# ============================================================

elif page == "📄 Model Summary":
    st.markdown("<h1 class='section-title'>📄 Model Performance Summary</h1>", unsafe_allow_html=True)
    st.markdown("<div class='sub-text'>All evaluation metrics for trained models.</div>", unsafe_allow_html=True)

    st.dataframe(df_eval, use_container_width=True)


# ============================================================
# PAGE: BEST MODEL
# ============================================================

elif page == "🏆 Best Model":
    st.markdown("<h1 class='section-title'>🏆 Best Performing Model</h1>", unsafe_allow_html=True)
    st.markdown("<div class='sub-text'>Model selected based on highest R² score.</div>", unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class='best-model-card'>
            <h3>{best_model}</h3>
            <p><strong>R² Score:</strong> {best_row['R²']:.4f}</p>
            <p><strong>RMSE:</strong> {best_row['RMSE']:.4f}</p>
            <p><strong>MSE:</strong> {best_row['MSE']:.4f}</p>
            <p>This model provides the most accurate prediction performance.</p>
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# PAGE: COMPARISON CHARTS
# ============================================================

elif page == "📊 Comparison Charts":
    st.markdown("<h1 class='section-title'>📊 Model Comparison</h1>", unsafe_allow_html=True)
    st.markdown("<div class='sub-text'>Visual comparison of R², RMSE, and MSE.</div>", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    with c1:
        st.write("### ⭐ R² Score")
        st.bar_chart(df_eval.set_index("Model")["R²"])

    with c2:
        st.write("### 📉 RMSE")
        st.bar_chart(df_eval.set_index("Model")["RMSE"])

    with c3:
        st.write("### 🧮 MSE")
        st.bar_chart(df_eval.set_index("Model")["MSE"])


# ============================================================
# PAGE: PREDICTION TOOL
# ============================================================

elif page == "🔮 Prediction Tool":

    st.markdown("<h1 class='section-title'>🔮 Prediction Tool</h1>", unsafe_allow_html=True)
    st.info(f"Using Best Model: **{best_model}**")

    st.markdown("<div class='sub-text'>Enter 12 input features to predict hourly rentals.</div>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        season = st.selectbox("Season (1–4)", [1,2,3,4])
        yr = st.selectbox("Year (0=2011,1=2012)", [0,1])
        mnth = st.slider("Month", 1, 12, 6)
        hr = st.slider("Hour", 0, 23, 12)

    with col2:
        weekday = st.slider("Weekday (0=Mon,6=Sun)", 0, 6, 2)
        workingday = st.selectbox("Working Day", [0,1])
        holiday = st.selectbox("Holiday", [0,1])
        weathersit = st.selectbox("Weather Situation", [1,2,3,4])

    with col3:
        temp = st.slider("Temperature (0–1)", 0.0, 1.0, 0.5)
        atemp = st.slider("Feels-like Temp (0–1)", 0.0, 1.0, 0.5)
        hum = st.slider("Humidity (0–1)", 0.0, 1.0, 0.5)
        windspeed = st.slider("Windspeed (0–1)", 0.0, 1.0, 0.2)

    registered = st.number_input("Registered Users", min_value=0, value=500)

    input_data = {
        "season": season, "yr": yr, "mnth": mnth, "hr": hr,
        "weekday": weekday, "workingday": workingday, "holiday": holiday,
        "weathersit": weathersit, "temp": temp, "atemp": atemp,
        "hum": hum, "windspeed": windspeed, "registered": registered
    }

    if st.button("🚀 Predict Now"):
        result = predict(model, input_data)
        st.success(f"### 🎯 Predicted Bike Rentals: **{int(round(result))}**")


# ============================================================
# FOOTER
# ============================================================

st.write("---")
st.caption("Premium Dashboard • Developed by **Viresh Jamma** • NumPy Scratch ML Models")
