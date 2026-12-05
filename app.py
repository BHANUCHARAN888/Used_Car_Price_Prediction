import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Used Car Price Predictor",
    page_icon="🚗",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load("models/best_model.joblib")

model = load_model()

st.title("🚗 Used Car Price Predictor")
st.write("Enter your car details to estimate its selling price.")

st.divider()

st.subheader("Car Details")

col1, col2, col3 = st.columns(3)

with col1:
    year = st.number_input("Manufacturing Year", 1983, 2026, 2018)
    km_driven = st.number_input("Kilometers Driven", 0, 3000000, 50000)
    fuel = st.selectbox("Fuel Type", ["Diesel", "Petrol", "CNG", "LPG", "Electric"])

with col2:
    seller_type = st.selectbox(
        "Seller Type",
        ["Individual", "Dealer", "Trustmark Dealer"]
    )
    transmission = st.selectbox(
        "Transmission",
        ["Manual", "Automatic"]
    )
    owner = st.selectbox(
        "Owner",
        [
            "First Owner",
            "Second Owner",
            "Third Owner",
            "Fourth & Above Owner",
            "Test Drive Car"
        ]
    )

with col3:
    mileage = st.number_input("Mileage", 0.0, 100.0, 20.0)
    engine = st.number_input("Engine (CC)", 500, 10000, 1200)
    max_power = st.number_input("Max Power (bhp)", 0.0, 2000.0, 80.0)
    seats = st.selectbox("Seats", [2, 4, 5, 6, 7, 8, 9, 10, 14])

brand = st.selectbox(
    "Car Brand",
    [
        "Maruti", "Hyundai", "Mahindra", "Tata", "Honda",
        "Ford", "Toyota", "Chevrolet", "Renault", "Volkswagen",
        "Nissan", "Skoda", "Datsun", "BMW", "Mercedes-Benz",
        "Audi", "Fiat", "Jeep", "Kia", "MG", "Volvo",
        "Jaguar", "Land", "Mitsubishi", "Isuzu", "Ambassador",
        "Ashok", "Daewoo", "Force", "Opel", "Peugeot", "Others"
    ]
)

mileage_unit = st.selectbox(
    "Mileage Unit",
    ["kmpl", "km/kg"]
)

st.divider()

if st.button("Predict Selling Price", type="primary"):

    input_data = pd.DataFrame([{
        "year": year,
        "km_driven": km_driven,
        "fuel": fuel,
        "seller_type": seller_type,
        "transmission": transmission,
        "owner": owner,
        "mileage": mileage,
        "engine": engine,
        "max_power": max_power,
        "seats": seats,
        "mileage_unit": mileage_unit,
        "brand": brand
    }])

    prediction = model.predict(input_data)[0]

    st.success(f"Estimated Selling Price: ₹{prediction:,.0f}")
