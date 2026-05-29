import streamlit as st
import numpy as np
import joblib

# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="Car Price Predictor",
    page_icon="🚗",
    layout="wide"
)

# =========================
# LOAD MODEL & ENCODERS
# =========================

model = joblib.load(
    "models/random_forest_model.pkl"
)

encoders = joblib.load(
    "models/label_encoders.pkl"
)

# =========================
# CUSTOM CSS
# =========================

st.markdown("""
<style>

body {
    background-color: #0f172a;
}

.banner {

    background: linear-gradient(
        135deg,
        #2563eb,
        #1e3a8a
    );

    padding: 30px;

    border-radius: 18px;

    text-align: center;

    margin-bottom: 30px;

    box-shadow: 0px 4px 15px rgba(0,0,0,0.3);
}

.title {

    color: white;

    font-size: 45px;

    font-weight: bold;
}

.subtitle {

    color: #e2e8f0;

    font-size: 18px;

    margin-top: 10px;
}

.result-box {

    background-color: #dbeafe;

    padding: 25px;

    border-radius: 15px;

    text-align: center;

    font-size: 28px;

    font-weight: bold;

    color: black;

    margin-top: 30px;

    box-shadow: 0px 4px 12px rgba(0,0,0,0.2);
}

.stButton > button {

    width: 100%;

    height: 55px;

    border-radius: 12px;

    background-color: #2563eb;

    color: white;

    font-size: 20px;

    font-weight: bold;

    border: none;
}

.stButton > button:hover {

    background-color: #1d4ed8;

    transform: scale(1.02);

    transition: 0.3s;
}

</style>
""", unsafe_allow_html=True)

# =========================
# HEADER
# =========================

st.markdown(
    """
    <div class="banner">

    <div class="title">
            🚗 Car Price Prediction
    </div>

    <div class="subtitle">
            Predict resale car prices using Random Forest Regressor
    </div>

    </div>
    """,
    unsafe_allow_html=True
)

# =========================
# INPUTS
# =========================

col1, col2 = st.columns(2)

with col1:

    year = st.slider(
        "Manufacturing Year",
        2000,
        2025,
        2018
    )

    km_driven = st.number_input(
        "Kilometers Driven",
        min_value=0,
        value=50000
    )

    fuel = st.selectbox(
        "Fuel Type",
        encoders["fuel"].classes_
    )

with col2:

    seller_type = st.selectbox(
        "Seller Type",
        encoders["seller_type"].classes_
    )

    transmission = st.selectbox(
        "Transmission",
        encoders["transmission"].classes_
    )

    owner = st.selectbox(
        "Owner Type",
        encoders["owner"].classes_
    )

# =========================
# PREDICTION
# =========================

if st.button("Predict Price"):

    current_year = 2025

    car_age = current_year - year

    fuel_encoded = encoders["fuel"].transform(
        [fuel]
    )[0]

    seller_encoded = encoders["seller_type"].transform(
        [seller_type]
    )[0]

    transmission_encoded = encoders["transmission"].transform(
        [transmission]
    )[0]

    owner_encoded = encoders["owner"].transform(
        [owner]
    )[0]

    # IMPORTANT:
    # Feature order must match training.py

    sample = np.array([[
        km_driven,
        fuel_encoded,
        seller_encoded,
        transmission_encoded,
        owner_encoded,
        car_age
    ]])

    prediction = model.predict(sample)[0]


    st.markdown(
        f"""
        <div class="result-box">
            Estimated Car Price <br><br>
            ₹ {prediction:,.0f}
        </div>
        """,
        unsafe_allow_html=True
    )