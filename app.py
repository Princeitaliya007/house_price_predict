import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Flat Price Estimator", page_icon="🏠", layout="centered")

MODEL_PATH = Path(__file__).with_name("https://github.com/Princeitaliya007/house_price_predict/blob/main/dt_regressor_pipeline.pkl")


@st.cache_resource
def load_model(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


st.title("Flat Price Estimator")
st.caption("Powered by the saved Decision Tree Regressor pipeline")

if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH.name}")
    st.stop()

model = load_model(MODEL_PATH)

with st.form("predict_form"):
    area_sqft = st.number_input("Area (sq ft)", min_value=100.0, max_value=20000.0, value=1450.0, step=50.0)
    bedrooms = st.number_input("Bedrooms", min_value=1, max_value=15, value=3, step=1)
    age_yrs = st.number_input("Age (years)", min_value=0.0, max_value=150.0, value=4.0, step=1.0)
    locality = st.selectbox("Locality", options=["Prime", "Central", "East", "West"], index=0)

    submitted = st.form_submit_button("Predict Price", type="primary")

if submitted:
    row = pd.DataFrame(
        [
            {
                "area_sqft": float(area_sqft),
                "bedrooms": int(bedrooms),
                "age_yrs": float(age_yrs),
                "locality": locality,
            }
        ]
    )

    prediction = float(model.predict(row)[0])
    st.metric(label="Estimated Price", value=f"₹{prediction:.2f} Lakhs")
