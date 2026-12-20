from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# -----------------------------
# Page configuration
# -----------------------------
st.set_page_config(
    page_title="Group 1 | House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "group1_best_model.joblib"

# -----------------------------
# Load the saved model once
# -----------------------------
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "The model file 'group1_best_model.joblib' was not found. "
            "Place it in the same folder as app.py."
        )
    return joblib.load(MODEL_PATH)


# -----------------------------
# Styling
# -----------------------------
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #f7f9fc 0%, #eef3f9 100%);
    }
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1150px;
    }
    .hero {
        padding: 1.7rem 1.9rem;
        border-radius: 18px;
        color: white;
        background: linear-gradient(115deg, #102a43 0%, #176b87 100%);
        margin-bottom: 1.3rem;
    }
    .hero h1 {
        color: white;
        font-size: 2.2rem;
        margin-bottom: .35rem;
    }
    .hero p {
        color: #e3f2f7;
        margin-bottom: 0;
        font-size: 1rem;
    }
    .result-card {
        padding: 1.4rem 1.5rem;
        background: white;
        border: 1px solid #dce5ee;
        border-radius: 16px;
        box-shadow: 0 5px 18px rgba(16, 42, 67, .07);
    }
    .result-label {
        color: #526777;
        font-size: .9rem;
        margin-bottom: .35rem;
    }
    .result-value {
        color: #102a43;
        font-size: 2rem;
        font-weight: 750;
    }
    div.stButton > button {
        background: #176b87;
        color: white;
        border: 0;
        border-radius: 10px;
        min-height: 3rem;
        font-weight: 650;
        width: 100%;
    }
    div.stButton > button:hover {
        background: #12566d;
        color: white;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------
# Header
# -----------------------------
st.markdown(
    """
    <div class="hero">
        <h1>🏠 House Price Prediction</h1>
        <p>GENML801 · Group 1 Machine Learning Project · Linear Regression</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write(
    "Enter the floor area of a house below. The application will use the "
    "trained Group 1 machine-learning model to estimate its selling price."
)

# -----------------------------
# Model status
# -----------------------------
try:
    model = load_model()
except Exception as exc:
    st.error(f"Unable to load the trained model: {exc}")
    st.stop()

# This project artifact is the Simple Linear Regression model trained on Area.
expected_features = list(getattr(model, "feature_names_in_", ["Area"]))
if expected_features != ["Area"]:
    st.error(
        "The supplied model does not match this app's expected input. "
        f"Expected ['Area']; model expects {expected_features}."
    )
    st.stop()

with st.sidebar:
    st.header("About this application")
    st.success("Trained model loaded successfully")
    st.markdown("**Algorithm:** Simple Linear Regression")
    st.markdown("**Input feature:** Area (square feet)")
    st.markdown("**Prediction target:** Price (USD)")
    st.divider()
    st.caption(
        "This app uses the saved model from the Group 1 Jupyter Notebook. "
        "It does not retrain the model when the app starts."
    )

# -----------------------------
# Input and prediction
# -----------------------------
left, right = st.columns([1.05, 0.95], gap="large")

with left:
    st.subheader("Property information")
    with st.form("prediction_form"):
        area = st.number_input(
            "House area (square feet)",
            min_value=100.0,
            max_value=20000.0,
            value=2500.0,
            step=50.0,
            help="Enter the total floor area in square feet.",
        )
        submitted = st.form_submit_button("Predict house price")

with right:
    st.subheader("Your prediction")
    if submitted:
        try:
            input_data = pd.DataFrame({"Area": [float(area)]})
            prediction = float(model.predict(input_data)[0])

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">Estimated house price</div>
                    <div class="result-value">${prediction:,.2f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.metric("Area entered", f"{area:,.0f} sq ft")
            st.caption(
                "This is a model estimate, not a property valuation or guaranteed sale price."
            )
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
    else:
        st.info("Your estimated house price will appear here after you submit the area.")

st.divider()

# -----------------------------
# Important model transparency
# -----------------------------
st.subheader("Important model information")
st.warning(
    "The saved best model has a negative Area coefficient. This means its "
    "learned equation predicts a slightly lower price as area increases. "
    "That relationship may be unexpected for house prices. The app preserves "
    "your submitted trained model exactly; review the training data and model "
    "evaluation before treating predictions as reliable."
)

coefficient = float(model.coef_[0])
intercept = float(model.intercept_)
st.code(
    f"Predicted Price = {intercept:,.4f} + ({coefficient:.8f} × Area)",
    language="text",
)

st.caption(
    "Project: GENML801 – Group 1 | House Price Prediction using Linear Regression"
)
