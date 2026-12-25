import streamlit as st
import pandas as pd
import pickle
from pathlib import Path

MODEL_PATH = Path(__file__).parent / "dt_regressor_pipeline.pkl"

@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

if not MODEL_PATH.is_file():
    st.error("Model file not found!")
    st.stop()

model = load_model()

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
