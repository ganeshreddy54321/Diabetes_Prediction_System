import streamlit as st
import pandas as pd
import joblib

# Load the model trained on 4 features
model = joblib.load("rf_model.pkl")

st.title("Diabetes Prediction Dashboard")
st.write("Enter the details to predict diabetes.")

# Input fields
age = st.number_input("Age", min_value=10, max_value=100, value=30)
bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0)
glucose = st.number_input("Fasting Glucose Level", min_value=50, max_value=300, value=120)
sbp = st.number_input("Systolic Blood Pressure", min_value=80, max_value=200, value=120)

# Create input dataframe with EXACT feature names
input_data = pd.DataFrame({
    "Age": [age],
    "bmi": [bmi],
    "glucose_fasting": [glucose],
    "systolic_bp": [sbp]
})

# Prediction
if st.button("Predict"):
    prediction = model.predict(input_data)[0]

    if prediction == 1:
        st.error("⚠ High chance of Diabetes")
    else:
        st.success("✅ Low chance of Diabetes")
