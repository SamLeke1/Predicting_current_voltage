import streamlit as st
import pandas as pd
import joblib

# Load saved model
sam_model = joblib.load("vcurr_relationship.pkl")

# App title
st.title("Current Prediction App")

st.write("Enter a voltage value and the model will predict the current.")

# User input
voltage = st.number_input("Enter voltage:", min_value=0.0, value=5.0)

# Prediction
if st.button("Predict Current"):
    input_data = pd.DataFrame({
        "voltage": [voltage]
    })

    predicted_current = sam_model.predict(input_data)

    st.success(f"Predicted Current: {predicted_current[0]:.2f} A")
