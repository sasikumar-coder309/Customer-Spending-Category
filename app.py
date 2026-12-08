#app.py
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load('customer_knn_model.pkl')

# Application title
st.title("Customer Spending Category Prediction")

st.write(
    "Enter customer details to predict their spending category."
)

# Get user inputs
annual_income = st.number_input(
    "Annual Income (in lakhs)",
    min_value=1.0,
    max_value=200.0,
    value=30.0,
    step=1.0
)

spending_score = st.number_input(
    "Spending Score",
    min_value=0.0,
    max_value=100.0,
    value=30.0,
    step=1.0
)

# Prediction button
if st.button("Predict Spending Category"):

    # Create input DataFrame
    input_data = pd.DataFrame({
        'Annual_Income': [annual_income],
        'Spending_Score': [spending_score]
    })

    # Make prediction
    prediction = model.predict(input_data)

    # Display result
    st.success(
        f"Predicted Spending Category: {prediction[0]}"
    )
