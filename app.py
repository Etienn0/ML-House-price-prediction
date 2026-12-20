from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


MODEL_PATH = Path(__file__).resolve().parent / "group1_best_model.joblib"


@st.cache_resource
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


st.set_page_config(page_title="House Price Prediction", page_icon="🏠")
st.title("House Price Prediction")
st.write(
    "Estimate a house price using the project's best-performing model. "
    "This model uses the house area as its input."
)

try:
    model = load_model()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

area = st.number_input(
    "House area (square feet)",
    min_value=1,
    value=2000,
    step=100,
)

if st.button("Predict price", type="primary"):
    features = pd.DataFrame({"Area": [area]})
    predicted_price = float(model.predict(features)[0])
    st.metric("Estimated house price", f"${predicted_price:,.2f}")
