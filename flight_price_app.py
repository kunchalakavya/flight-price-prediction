import streamlit as st
import pandas as pd
import joblib

# Load model
rf_model = joblib.load("RandomForest_model.pkl")

st.title("✈️ Flight Price Predictor")

# ------------------ Inputs ------------------

airline = st.number_input("Airline (Encoded Number)", min_value=0)
source = st.number_input("Source (Encoded Number)", min_value=0)
destination = st.number_input("Destination (Encoded Number)", min_value=0)

total_stops = st.number_input("Total Stops", min_value=0, max_value=5, value=1)

date_of_journey = st.date_input("Date of Journey")
dep_time = st.time_input("Departure Time")
arrival_time = st.time_input("Arrival Time")

duration_hour = st.number_input("Duration Hour", 0, 24, 2)
duration_min = st.number_input("Duration Minute", 0, 59, 15)

route_1 = st.number_input("Route 1 (Encoded)", min_value=0)
route_2 = st.number_input("Route 2 (Encoded)", min_value=0)
route_3 = st.number_input("Route 3 (Encoded)", min_value=0)
route_4 = st.number_input("Route 4 (Encoded)", min_value=0)
route_5 = st.number_input("Route 5 (Encoded)", min_value=0)

# ------------------ Create DataFrame ------------------

input_dict = {
    'Airline': [airline],
    'Source': [source],
    'Destination': [destination],
    'Total_Stops': [total_stops],
    'Day': [date_of_journey.day],
    'Dep_hour': [dep_time.hour],
    'Dep_min': [dep_time.minute],
    'Arrival_hour': [arrival_time.hour],
    'Arrival_min': [arrival_time.minute],
    'Duration_hour': [duration_hour],
    'Duration_min': [duration_min],
    'Route_1': [route_1],
    'Route_2': [route_2],
    'Route_3': [route_3],
    'Route_4': [route_4],
    'Route_5': [route_5]
}

input_df = pd.DataFrame(input_dict)

# Ensure correct column order
input_df = input_df[rf_model.feature_names_in_]

# ------------------ Prediction ------------------

if st.button("Predict Price"):
    prediction = rf_model.predict(input_df)
    st.success(f"💰 Predicted Flight Price: ₹{prediction[0]:.2f}")