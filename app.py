# ---------------------------------------------------------
# 1. Import Libraries
# ---------------------------------------------------------
import pickle
from pathlib import Path

import pandas as pd
import streamlit as st


# ---------------------------------------------------------
# 2. Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="centered"
)


# ---------------------------------------------------------
# 3. Model Configuration
# ---------------------------------------------------------
MODEL_PATH = Path(__file__).parent / "dt_regressor_pipeline.pkl"


# ---------------------------------------------------------
# 4. Load Trained Model
# ---------------------------------------------------------
@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as file:
        return pickle.load(file)


# ---------------------------------------------------------
# 5. Validate and Initialize Model
# ---------------------------------------------------------
if not MODEL_PATH.is_file():
    st.error("Model file not found!")
    st.stop()

try:
    model = load_model()
except Exception:
    st.error("Failed to load the model. Check your model and package versions.")
    st.stop()


# ---------------------------------------------------------
# 6. Application Header
# ---------------------------------------------------------
st.title("🏠 House Price Predictor")

st.write(
    "Enter your property details to estimate its market price "
    "using machine learning."
)

st.divider()


# ---------------------------------------------------------
# 7. User Input Form
# ---------------------------------------------------------
with st.form("predict_form"):

    st.subheader("Property Details")

    col1, col2 = st.columns(2)

    with col1:
        area_sqft = st.number_input(
            "Area (sq ft)",
            min_value=100.0,
            max_value=20000.0,
            value=1450.0,
            step=50.0
        )

        age_yrs = st.number_input(
            "Property Age (years)",
            min_value=0.0,
            max_value=150.0,
            value=4.0,
            step=1.0
        )

    with col2:
        bedrooms = st.number_input(
            "Bedrooms",
            min_value=1,
            max_value=15,
            value=3,
            step=1
        )

        locality = st.selectbox(
            "Locality",
            options=["Prime", "Central", "East", "West"],
            index=0
        )

    st.write("")

    submitted = st.form_submit_button(
        "Predict Price",
        type="primary",
        use_container_width=True
    )


# ---------------------------------------------------------
# 8. Prepare Input Data and Predict
# ---------------------------------------------------------
if submitted:

    input_data = pd.DataFrame([
        {
            "area_sqft": float(area_sqft),
            "bedrooms": int(bedrooms),
            "age_yrs": float(age_yrs),
            "locality": locality
        }
    ])

    try:
        with st.spinner("Predicting house price..."):
            prediction = float(model.predict(input_data)[0])

        # -------------------------------------------------
        # 9. Display Prediction Result
        # -------------------------------------------------
        st.divider()

        st.success("Prediction completed successfully!")

        st.metric(
            label="Estimated House Price",
            value=f"₹{prediction:,.2f} Lakhs"
        )

        st.caption("This is a machine learning-based price estimate.")

    except Exception:
        st.error("Prediction failed. Please check the input and model.")


# ---------------------------------------------------------
# 10. Footer
# ---------------------------------------------------------
st.divider()

st.caption("🏠 House Price Predictor | Powered by Machine Learning")
