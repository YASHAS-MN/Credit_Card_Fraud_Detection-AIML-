import streamlit as st
import numpy as np
import joblib

# Load model
model = joblib.load('models/logistic_model.joblib')

# Title
st.title("💳 Credit Card Fraud Detector")

# Sidebar info
st.sidebar.header("🔧 Input Transaction Data")

# Define input fields
def get_user_input():
    amount = st.sidebar.number_input("Transaction Amount", min_value=0.0, value=50.0)

    # 28 PCA features + Time — let's keep it simple with dummy sliders for now
    features = []
    for i in range(1, 29):
        val = st.sidebar.slider(f"V{i}", -10.0, 10.0, 0.0)
        features.append(val)

    time = st.sidebar.slider("Time", 0.0, 200000.0, 50000.0)
    features = [time] + features + [amount]
    return np.array(features).reshape(1, -1)

# Run prediction
input_data = get_user_input()

# Create DataFrame with proper feature names to avoid warnings
import pandas as pd
input_df = pd.DataFrame(input_data, columns=[
    "Time", *[f"V{i}" for i in range(1, 29)], "Amount"
])

prediction = model.predict(input_df)[0]
probability = model.predict_proba(input_df)[0][1]

# Show result
st.subheader("🧾 Prediction Result")
if prediction == 1:
    st.error(f"⚠️ Transaction is FRAUDULENT (Probability: {probability:.2f})")
else:
    st.success(f"✅ Transaction is LEGITIMATE (Probability: {probability:.2f})")
