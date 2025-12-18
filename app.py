import streamlit as st
import pandas as pd
import joblib
import os
import json
import hashlib
import re
import time
from PIL import Image, UnidentifiedImageError

st.set_page_config(
    page_title="AI Car Price Prediction",
    page_icon="🚗",
    layout="wide"
)

MODEL_FILE = "car_price_model.pkl"
USERS_FILE = "users.json"
ASSETS = "assets"

def show_image_safe(path, width=None, caption=None):
    try:
        if os.path.exists(path):
            img = Image.open(path)
            st.image(img, width=width, caption=caption)
    except (UnidentifiedImageError, OSError):
        pass

def hash_pw(pw):
    return hashlib.sha256(pw.encode()).hexdigest()

def valid_email(email):
    return re.match(r"^[\w\.-]+@[\w\.-]+\.\w+$", email)

def load_users():
    if not os.path.exists(USERS_FILE):
        return {}
    with open(USERS_FILE, "r") as f:
        data = f.read().strip()
        return json.loads(data) if data else {}

def save_users(users):
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=2)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE) if os.path.exists(MODEL_FILE) else None

model = load_model()

if "page" not in st.session_state:
    st.session_state.page = "login"
if "user" not in st.session_state:
    st.session_state.user = None

def login_page():
    st.markdown("<h1 style='text-align:center'>🚗 Car Price Prediction</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align:center;color:gray'>AI-Powered Car Valuation</p>", unsafe_allow_html=True)

    _, col, _ = st.columns([1, 2, 1])
    with col:
        email = st.text_input("Email")
        pw = st.text_input("Password", type="password")

        if st.button("Login"):
            users = load_users()
            if email.lower() not in users:
                st.error("Account not found")
            elif users[email.lower()]["password"] != hash_pw(pw):
                st.error("Wrong password")
            else:
                st.session_state.user = email
                st.session_state.page = "app"
                st.success("Login successful")
                time.sleep(0.3)
                st.rerun()

        st.divider()
        if st.button("Create new account"):
            st.session_state.page = "signup"
            st.rerun()


def signup_page():
    st.markdown("<h1 style='text-align:center'>Create Account</h1>", unsafe_allow_html=True)

    _, col, _ = st.columns([1, 2, 1])
    with col:
        email = st.text_input("Email")
        pw1 = st.text_input("Password", type="password")
        pw2 = st.text_input("Confirm Password", type="password")

        if st.button("Sign up"):
            if not valid_email(email):
                st.error("Invalid email")
            elif pw1 != pw2:
                st.error("Passwords do not match")
            else:
                users = load_users()
                users[email.lower()] = {"password": hash_pw(pw1)}
                save_users(users)
                st.success("Account created")
                st.session_state.page = "login"
                time.sleep(0.3)
                st.rerun()

        if st.button("Back to login"):
            st.session_state.page = "login"
            st.rerun()

def app_page():
    show_image_safe(f"{ASSETS}/banner.jpg", width=1600)

    st.markdown("<h2 style='text-align:center'>AI Car Price Prediction</h2>", unsafe_allow_html=True)
    st.markdown("<p style='text-align:center;color:gray'>Dealership-grade ML Demo</p>", unsafe_allow_html=True)

    left, right = st.columns([2, 1])

    with left:
        st.subheader("Vehicle Details")

        with st.form("prediction_form"):
            price = st.slider("Present Price (₹ lakhs)", 0.0, 40.0, 5.0, 0.1)
            kms = st.number_input("Driven Kilometers", 0, 2_000_000, 20000, 500)
            owners = st.selectbox("Previous Owners", [0, 1, 2, 3])
            age = st.slider("Car Age (years)", 0, 30, 4)

            fuel = st.selectbox("Fuel Type", ["Petrol", "Diesel", "CNG"])
            sell = st.selectbox("Selling Type", ["Dealer", "Individual"])
            trans = st.selectbox("Transmission", ["Manual", "Automatic"])

            submitted = st.form_submit_button("Predict Price")

        if submitted:
            if model is None:
                st.error("Model not found")
            else:
                input_df = pd.DataFrame([{
                    "Present_Price": price,
                    "Driven_kms": kms,
                    "Owner": owners,
                    "Car_Age": age,
                    "Fuel_Type_Diesel": 1 if fuel == "Diesel" else 0,
                    "Fuel_Type_Petrol": 1 if fuel == "Petrol" else 0,
                    "Selling_type_Individual": 1 if sell == "Individual" else 0,
                    "Transmission_Manual": 1 if trans == "Manual" else 0
                }])

                with st.spinner("Predicting resale value..."):
                    time.sleep(0.6)
                    prediction = model.predict(input_df)[0]

                st.success(f"Estimated Selling Price: ₹ {prediction:.2f} lakhs")

   
    with right:
        show_image_safe(f"{ASSETS}/hero.jpg", width=720)

        st.markdown("### Featured Cars")
        c1, c2 = st.columns(2)
        with c1:
            show_image_safe(f"{ASSETS}/car1.jpg", width=350)
            show_image_safe(f"{ASSETS}/car3.jpg", width=350)
        with c2:
            show_image_safe(f"{ASSETS}/car2.jpg", width=350)
            show_image_safe(f"{ASSETS}/car4.jpg", width=350)

        st.divider()
        st.write("🔍 Model: RandomForestRegressor")
        st.write("📊 MAE ≈ 0.64 | R² ≈ 0.958")

        if st.button("Logout"):
            st.session_state.user = None
            st.session_state.page = "login"
            st.rerun()

if st.session_state.page == "login":
    login_page()
elif st.session_state.page == "signup":
    signup_page()
elif st.session_state.page == "app":
    if st.session_state.user:
        app_page()
    else:
        st.session_state.page = "login"
        st.rerun()
